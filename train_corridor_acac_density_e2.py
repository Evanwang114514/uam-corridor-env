"""逐架 ACAC 的事件时钟、信用和归一化矩阵；同一入口可独立运行诊断。"""
from __future__ import annotations

import argparse
import pickle
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import statistics
import time
import traceback

import train_corridor_per_aircraft_e2 as per
import train_corridor_acac_event_per_aircraft_e2 as event_per
import train_corridor_acac_event_e2_v2 as event

base, acac = per.base, per.acac
ANCHOR = "ACAC_FULL_PER_AIRCRAFT"
MAIN = ("M1_EVENT_TIME", "M2_TIMESTAMP_GAE", "M4_POPART")
BATCH = ("M3_CONTROL", "M3_BATCH")


def batch_trace(rows):
    # 沿时间轴均匀分布 24 个双人和 6 个三人批次，最多挪动相邻两名乘客。
    # 原始请求、OD、首尾时刻和人数不变；正式原轨迹不覆盖。
    rows = list(rows)
    if len(rows) != 300 or any(a.time_min >= b.time_min for a, b in zip(rows, rows[1:])):
        raise ValueError("多人批次派生要求 300 条严格有序的原始请求")
    out = rows.copy()
    for k in range(30):
        i = 2 + 10 * k
        size = 3 if k % 5 == 0 else 2
        for j in range(i + 1, i + size):
            out[j] = replace(rows[j], time_min=rows[i].time_min)
    counts = Counter(r.time_min for r in out)
    if Counter(counts.values()) != {1: 234, 2: 24, 3: 6}:
        raise AssertionError("多人批次轨迹的规模或分布不符")
    return tuple(base.validate_requests(out))


class EventLane(event_per.PerAircraftLane):
    def reset(self):
        super().reset()
        self.p_tick = None
        self.p_candidates = ()
        self.prefix = [0, 0, 0]

    def offer(self, role, passenger, mask, obs, pieces):
        item = super().offer(role, passenger, mask, obs, pieces)
        # 只有 M3 读取额外候选集合。它仅包含当前已揭示、待选站的乘客。
        if role == 0 and getattr(self, "batch_context", False):
            if self.p_tick != self.env.now:
                self.p_tick = self.env.now
                self.prefix = [0, 0, 0]
                self.p_candidates = tuple(
                    tuple(float(v) / 50 for v in (*p.req.origin, *p.req.destination))
                    for p in sorted(self.env.passengers.values(), key=lambda p: p.req.id)
                    if p.state == "route")
                if not self.p_candidates:
                    raise AssertionError("合法乘客动作没有候选集合")
            item["candidates"] = self.p_candidates
            item["prefix"] = tuple(x / len(self.p_candidates) for x in self.prefix)
        return item

    def act(self, action):
        passenger = self.pending is not None and self.pending[0] == 0
        dispatch = super().act(action)
        if passenger and getattr(self, "batch_context", False):
            self.prefix[action] += 1
        return dispatch


def advantages(records, tail, tick_min, gamma, lam, by_timestamp):
    # 原子记录允许同 tick。组级 GAE 的 V 锚定该 tick 第一个合法动作的前缀。
    starts = [i for i, r in enumerate(records)
              if not by_timestamp or i == 0 or r["tick"] != records[i-1]["tick"]]
    out = [0.] * len(records)
    carry = 0.
    for k in range(len(starts)-1, -1, -1):
        left = starts[k]
        right = starts[k+1] if k+1 < len(starts) else len(records)
        a = records[left]
        end = records[right] if right < len(records) else tail
        reward = event.discount_rewards(
            (piece for r in records[left+1:right] for piece in r["pieces"]),
            a["tick"], tick_min, gamma)
        reward += event.discount_rewards(end["pieces"], a["tick"], tick_min, gamma)
        discount = gamma ** ((end["tick"] - a["tick"]) * tick_min)
        carry = reward + discount * end["value"] - a["value"] + discount * lam * carry
        out[left:right] = [carry] * (right-left)
    return out


def chunks_of(records, chunk_length):
    # 切段不拆散同一时间戳，确保批次比率在同一个小批次内计算。
    start = 0
    for i in range(1, len(records)):
        if i-start >= chunk_length and records[i]["tick"] != records[i-1]["tick"]:
            yield records[start:i]
            start = i
    if start < len(records):
        yield records[start:]


def activate_batch(torch, actor, opts, args, device):
    # 不改变基准 GRU；用轻量集合编码与已执行前缀给乘客 logits 加条件残差。
    nn = torch.nn
    # 新层初始化不改变匹配对照的 CPU 策略采样 RNG 起点。
    with torch.random.fork_rng(devices=[]):
        actor.set_encoder = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh()).to(device)
        actor.prefix_head = nn.Sequential(nn.Linear(64 + 16 + 4, 32), nn.Tanh(), nn.Linear(32, 3)).to(device)
    nn.init.zeros_(actor.prefix_head[-1].weight)
    nn.init.zeros_(actor.prefix_head[-1].bias)
    opts[0] = torch.optim.Adam(actor.parameters(), lr=args["lr"], eps=args["opti_eps"],
                               weight_decay=args["weight_decay"])


def logits_for(torch, actor, h, records):
    logits = actor.head(h)
    if not hasattr(actor, "set_encoder"):
        return logits
    lengths = [len(r["candidates"]) for r in records]
    to = lambda v: torch.as_tensor(v, dtype=h.dtype, device=h.device)
    encoded = actor.set_encoder(to([x for r in records for x in r["candidates"]]))
    groups = [i for i, n in enumerate(lengths) for _ in range(n)]
    pooled = h.new_zeros((len(records), encoded.shape[-1])).index_add(
        0, torch.as_tensor(groups, device=h.device), encoded) / to(lengths)[:, None]
    prefix = to([(*r["prefix"], min(n, 8)/8) for r, n in zip(records, lengths, strict=True)])
    return logits + actor.prefix_head(torch.cat((h, pooled, prefix), dim=-1))


class Collector:
    def __init__(self, gym, np, torch, cfg, rows, norm, actors, critic, vn, n, batch=False):
        self.gym, self.np, self.torch, self.cfg = gym, np, torch, cfg
        self.norm, self.actors, self.critic, self.vn = norm, actors, critic, vn
        self.device = next(critic.parameters()).device
        self.lanes = [EventLane(gym, np, cfg, rows) for _ in range(n)]
        for lane in self.lanes:
            lane.batch_context = batch
        self.ah = torch.zeros((n, 2, 64), device=self.device)
        self.ch = torch.zeros_like(self.ah)
        self.first_air = [None] * n

    def reset(self, i, update):
        self.lanes[i].reset()
        self.ah[i].zero_()
        self.ch[i].zero_()
        self.first_air[i] = None
        if update:
            self.norm.obs_rms.update(self.lanes[i].view.observation()[None])

    def to(self, x):
        return self.torch.as_tensor(x, device=self.device)

    def probe(self, i):
        with self.torch.no_grad():
            v = self.critic(self.ch[i:i+1, 0], self.ch[i:i+1, 1])[0]
            return float(self.vn.denormalize(v[:, None]).item())

    def decision(self, offers, update, keyed=None):
        torch, np = self.torch, self.np
        ids = [i for i,_ in offers]
        rs = [r for _,r in offers]
        raw = np.stack([r["obs"] for r in rs])
        if update:
            post = []
            for j, (i, r) in enumerate(offers):
                if r["role"] == 1 and self.first_air[i] != r["tick"]:
                    self.first_air[i] = r["tick"]
                    post.append(j)
            if post:
                self.norm.obs_rms.update(raw[post])
        obs = self.norm.normalize_obs(raw)
        clocks = np.asarray([1. + r["tick"]*self.cfg.tick_min for r in rs], np.float32)
        x, clock = self.to(obs), self.to(clocks)
        with torch.no_grad():
            before_a, before_c = self.ah[ids].cpu().numpy(), self.ch[ids].cpu().numpy()
            acts = [None] * len(rs)
            for role in range(2):
                j = [k for k,r in enumerate(rs) if r["role"] == role]
                if not j:
                    continue
                lanes = [ids[k] for k in j]
                valid = torch.ones(len(j), dtype=torch.bool, device=self.device)
                self.ah[lanes,role] = self.actors[role].history.one(
                    x[j], clock[j], valid, self.ah[lanes,role])
                self.ch[lanes,role] = self.critic.history[role].one(
                    x[j], clock[j], valid, self.ch[lanes,role])
                logits = logits_for(torch, self.actors[role], self.ah[lanes,role], [rs[k] for k in j])
                dist = torch.distributions.Categorical(
                    logits=logits.masked_fill(~self.to([rs[k]["mask"] for k in j]), -torch.inf))
                a = dist.sample() if keyed is None else self.to([
                    pick_keyed(np, probs, keyed, self.lanes[ids[k]], rs[k])
                    for k, probs in zip(j, dist.probs.cpu().numpy(), strict=True)])
                for k, action, lp in zip(j, a.cpu().tolist(), dist.log_prob(a).cpu().tolist(), strict=True):
                    acts[k] = (action, lp)
            values = self.critic(self.ch[ids,0], self.ch[ids,1])[0]
            raw_v = self.vn.denormalize(values[:,None]).reshape(-1)
        for j,r in enumerate(rs):
            r.update(obs=obs[j], clock=float(clocks[j]), ah=before_a[j], ch=before_c[j],
                     action=acts[j][0], logp=acts[j][1], vnorm=float(values[j]), value=float(raw_v[j]))

    def collect(self, quota, args, grouped):
        n = len(self.lanes)
        done, records, pieces = [0]*n, [[] for _ in self.lanes], [[] for _ in self.lanes]
        chunks, counts = [], Counter()
        while min(done) < quota:
            offers = []
            for i,lane in enumerate(self.lanes):
                if done[i] == quota:
                    continue
                r = lane.next()
                pieces[i].extend(r["pieces"])
                if r["kind"] == "action":
                    r["pieces"], pieces[i] = pieces[i], []
                    offers.append((i,r))
                    continue
                done[i] += 1
                if r["kind"] == "minute":
                    self.norm.obs_rms.update(lane.view.observation()[None])
                else:
                    lane.env.metrics()
                if r["kind"] == "terminal" or done[i] == quota:
                    finish = r["kind"] == "terminal" and r["complete"]
                    tail = dict(tick=r["tick"], pieces=pieces[i], value=0. if finish else self.probe(i))
                    self.finish_block(records[i], tail, args, grouped, chunks, counts)
                    records[i], pieces[i] = [], []
                    if r["kind"] == "terminal":
                        self.reset(i, True)
            if offers:
                self.decision(offers, True)
                for i,r in offers:
                    self.lanes[i].act(r["action"])
                    records[i].append(r)
        return chunks, counts

    def finish_block(self, records, tail, args, grouped, chunks, counts):
        adv = advantages(records, tail, self.cfg.tick_min, args["gamma"], args["gae_lambda"], grouped)
        groups = Counter((r["tick"],r["role"]) for r in records)
        counts["passenger_multibatch"] += sum(role == 0 and k > 1 for (_,role),k in groups.items())
        counts["aircraft_multibatch"] += sum(role == 1 and k > 1 for (_,role),k in groups.items())
        counts["events"] += len(records)
        counts["clock_groups"] += len({r["tick"] for r in records})
        counts["ties"] += sum(r["tick"] == records[j-1]["tick"] for j,r in enumerate(records) if j)
        for j,r in enumerate(records):
            r["target"] = r["value"] + adv[j]
            r["adv"] = adv[j]
            r["batch_size"] = groups[(r["tick"],r["role"])]
        chunks.extend(chunks_of(records, args["data_chunk_length"]))


def learn(torch, np, actors, critic, opts, vc, vn, chunks, args, joint, audit):
    device = next(critic.parameters()).device
    to = lambda x: torch.as_tensor(x, device=device)
    by_role = [[], []]
    for block in chunks:
        for r in block:
            if sum(r["mask"]) > 1:
                by_role[r["role"]].append(r)
    for entries in by_role:
        if entries:
            a = np.asarray([x["adv"] for x in entries])
            for r,v in zip(entries,(a-a.mean())/(a.std()+1e-5),strict=True):
                r["policy_adv"] = float(v)

    def batches(kind, epochs):
        for _ in range(epochs):
            for ids in np.array_split(np.random.permutation(len(chunks)), args[kind+"_num_mini_batch"]):
                if not len(ids):
                    continue
                blocks = [chunks[i] for i in ids]
                b, t = len(blocks), max(map(len, blocks))
                role = np.full((b,t), -1, np.int8)
                x = np.zeros((b,t,blocks[0][0]["obs"].shape[0]), np.float32)
                clock = np.zeros((b,t), np.float32)
                a_start = np.stack([s[0]["ah"] for s in blocks])
                c_start = np.stack([s[0]["ch"] for s in blocks])
                for i,block in enumerate(blocks):
                    for j,r in enumerate(block):
                        role[i,j], x[i,j], clock[i,j] = r["role"], r["obs"], r["clock"]
                yield blocks, role, to(x), to(clock), a_start, c_start

    def history(net, role, x, clock, h, i):
        present = role == i
        return net.sequence(x, clock, to(present), to(h[:,i]),
                            to(np.argwhere(present)), torch.as_tensor(present.sum(1).clip(1)))

    def distribution(blocks, role, x, clock, a_start, i):
        idx = [(b,t) for b,s in enumerate(blocks) for t,r in enumerate(s)
               if r["role"] == i and sum(r["mask"]) > 1]
        if not idx:
            return None
        bb,tt = zip(*idx, strict=True)
        rs = [blocks[b][t] for b,t in idx]
        h = history(actors[i].history, role, x, clock, a_start, i)[list(bb),list(tt)]
        logits = logits_for(torch, actors[i], h, rs).masked_fill(~to([r["mask"] for r in rs]), -torch.inf)
        return torch.distributions.Categorical(logits=logits), rs, bb

    def ratio_data(d, rs, bb, i):
        lp = d.log_prob(to([r["action"] for r in rs]))
        logratio = lp - to([r["logp"] for r in rs])
        goal = to([r["policy_adv"] for r in rs])
        sizes = [r["batch_size"] for r in rs]
        if joint and i == 0:
            groups, ix, g_adv, sizes = {}, [], [], []
            for b,r in zip(bb,rs,strict=True):
                key = (b,r["tick"])
                if key not in groups:
                    groups[key] = len(groups)
                    g_adv.append(r["policy_adv"])
                    sizes.append(r["batch_size"])
                elif abs(r["policy_adv"] - g_adv[groups[key]]) > 1e-6:
                    raise RuntimeError("同一乘客批次没有共享优势")
                ix.append(groups[key])
            logratio = logratio.new_zeros(len(groups)).index_add(0,to(ix),logratio)
            goal = to(g_adv)
        return logratio, goal, to(sizes)

    if audit:
        worst = 0.
        with torch.no_grad():
            for b,r,x,c,h,_ in batches("actor", 1):
                for i in range(2):
                    d = distribution(b,r,x,c,h,i)
                    if d:
                        dist, rs, _ = d
                        error = (dist.log_prob(to([z["action"] for z in rs]))-to([z["logp"] for z in rs])).abs()
                        if not torch.isfinite(error).all():
                            raise RuntimeError("行为概率重建出现非有限值")
                        worst = max(worst,float(error.max()))
        if not worst <= 3e-4:
            raise RuntimeError(f"行为概率重建失败：{worst}")
    else:
        worst = None
    meters = Counter()
    n = Counter()
    for b,r,x,c,h,_ in batches("actor", args["ppo_epoch"]):
        for i in range(2):
            d = distribution(b,r,x,c,h,i)
            if not d:
                continue
            dist, rs, bb = d
            lp, goal, sizes = ratio_data(dist, rs, bb, i)
            ratio, clip = lp.exp(), args["clip_param"]
            loss = -torch.minimum(ratio*goal, ratio.clamp(1-clip,1+clip)*goal).mean()
            acac.optimize(torch,opts[i],actors[i],loss-args["entropy_coef"]*dist.entropy().mean(),args)
            for name, val in (("loss",loss),("kl",((ratio-1)-lp).mean()),
                              ("clip",((ratio-1).abs()>clip).float().mean())):
                k = f"role{i}_{name}"
                meters[k] += float(val.detach())
                n[k] += 1
            if i == 0:
                for size in (1,2,3):
                    hit = sizes == size
                    if hit.any():
                        for name,val in (("kl",((ratio-1)-lp)[hit]),
                                         ("clip",((ratio-1).abs()>clip)[hit].float())):
                            k = f"passenger_size{size}_{name}"
                            meters[k] += float(val.detach().sum())
                            n[k] += len(val)
    for b,r,x,c,_,h in batches("critic", args["critic_epoch"]):
        value = critic(*[history(critic.history[i],r,x,c,h,i) for i in range(2)])[0][to(r>=0)]
        rs = [item for block in b for item in block]
        loss = vc.cal_value_loss(value[:,None], to([[z["vnorm"]] for z in rs]),
                                 to([[z["target"]] for z in rs]),vn)
        acac.optimize(torch,opts[2],critic,args["value_loss_coef"]*loss,args)
        meters["value_loss"] += float(loss.detach())
        n["value_loss"] += 1
    return dict(first_logp_error=worst, **{k:v/n[k] for k,v in meters.items()})


original_update = per.acac_update


def popart_update(torch, np, args, actors, critic, opts, vc, vn, data, air, audit):
    # 在 rollout 末统一更新统计，再仿射校正价值头；小批次内冻结尺度。
    with torch.no_grad():
        raw = vn.denormalize(data["value"].reshape(-1,1)).reshape(data["value"].shape)
        hit = data["p_valid"] | (np.diff(air["offsets"],axis=0)>0)
        adv, _ = acac.advantages(np,data["reward"],raw,data["done"],data["truncated"],
                                 hit,args["gamma"],args["gae_lambda"],True)
        targets = (raw[:-1]+adv)[hit]
        if not len(targets):
            raise RuntimeError("本 rollout 没有价值校正样本")
        mean, var = vn.running_mean_var()
        s0, m0 = var.sqrt(), mean
        vn.update(targets[:,None])
        m1, var = vn.running_mean_var()
        s1 = var.sqrt()
        head = critic.value
        head.weight.mul_((s0/s1)[:,None])
        head.bias.copy_((s0*head.bias + m0-m1)/s1)
        data["value"] = vn.normalize(raw.reshape(-1,1)).cpu().numpy().reshape(raw.shape)
        error = float(np.max(np.abs(vn.denormalize(data["value"].reshape(-1,1)).reshape(raw.shape)-raw)))
        if not np.isfinite(error) or error > 0.05:
            raise RuntimeError(f"PopArt 尺度转换未保持原始价值：{error}")

    class FrozenScale:
        def update(self, _):
            pass

        def __getattr__(self, name):
            return getattr(vn, name)

    result = original_update(torch,np,args,actors,critic,opts,vc,FrozenScale(),data,air,audit)
    return dict(result, popart_raw_value_max_error=error)


def train_event(folder, cli, method, job, cfg, rows, args, gym, np, torch):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    base.set_seed(job["seed"],np,torch)
    vector = DummyVecEnv([lambda: per.make_lane(gym,np,cfg,rows)])
    norm = vector
    try:
        ptr = folder/"RESUME.json"
        if ptr.exists():
            meta = base.read(ptr)
            step = int(meta["real_steps"])
            model, nf = acac.checked_pointer(folder,meta,step)
            norm = VecNormalize.load(str(nf),vector)
        else:
            step = 0
            norm = VecNormalize(vector,norm_obs=True,norm_reward=False,gamma=args["gamma"])
        if step % base.ROLLOUT or not 0 <= step <= acac.STEPS:
            raise RuntimeError("断点不在冻结 rollout 边界")
        start, began = step, time.monotonic()
        if step == acac.STEPS:
            return
        actors,critic,vn,(vc,opts),_ = per.build_models(torch,args,norm,True,torch.device(cli.device))
        if method == "M3_BATCH":
            activate_batch(torch,actors[0],opts,args,cli.device)
        audit = Counter()
        if step:
            state = torch.load(model,map_location="cpu",weights_only=False)
            if (state["job"],state["real_steps"]) != (job,step):
                raise ValueError("断点不属于当前格")
            per.load_weights(state,actors,critic,(vc,opts),vn,True,optimizers=True)
            base.rng_restore(state["rng"],cli.device,np,torch)
            audit.update(state["audit"])
        coll = Collector(gym,np,torch,cfg,rows,norm,actors,critic,vn,base.LANES,method=="M3_BATCH")
        for i in range(base.LANES):
            coll.reset(i,True)
        while step < acac.STEPS:
            per.guard(cli.output)
            for i,opt in enumerate(opts):
                opt.param_groups[0]["lr"] = args["lr" if i<2 else "critic_lr"]*(1-step/acac.STEPS)
            chunks,counts = coll.collect(base.LENGTH,args,method!="M1_EVENT_TIME")
            if not chunks:
                raise RuntimeError("没有合法决策的数据不能训练")
            if method in BATCH and counts["passenger_multibatch"] == 0:
                raise RuntimeError("本 rollout 缺失多人批次，拒绝把单乘客训练记录为 M3")
            stats = learn(torch,np,actors,critic,opts,vc,vn,chunks,args,method=="M3_BATCH",step==start)
            audit.update(counts)
            step += base.ROLLOUT
            state = dict(job=job,real_steps=step,**per.save_weights(actors,critic,(vc,opts),True),
                         value_statistics={k:getattr(vn,k).detach().cpu() for k in acac.VALUE_KEYS},
                         rng=base.rng_snapshot(np,torch),audit=dict(audit))
            base.save_generation(folder,step,acac.STEPS,acac.MARKS,norm,lambda p:torch.save(state,p),".pt")
            live = dict(real_steps=step,real_fps=(step-start)/max(1,time.monotonic()-began),
                        phase="trained_rollout",**dict(counts))
            base.save(folder/"LIVE.json",live)
            base.save(folder/"updates"/f"{step:09d}.json",dict(live, update=stats))
    finally:
        norm.close()


def pick_keyed(np, probs, seed, lane, item):
    import hashlib
    if item["role"] == 0:
        ident = lane.pending[1] if hasattr(lane,"pending") else lane.view.focal().req.id
    else:
        ident = item.get("aircraft")
    key = f'{seed}/{item["role"]}/{item["tick"]}/{ident}'.encode()
    z = int.from_bytes(hashlib.blake2b(key,digest_size=8).digest(),"little") >> 11
    return min(len(probs)-1, int(np.searchsorted(np.cumsum(probs,dtype=np.float64),z*2**-53,side="right")))


def event_episode(gym,np,torch,cfg,rows,norm,actors,critic,vn,seed,args, diagnostic=False, vintage=False):
    base.set_seed(seed,np,torch)
    coll = Collector(gym,np,torch,cfg,rows,norm,actors,critic,vn,1,hasattr(actors[0],"set_encoder")) if not vintage else None
    lane = coll.lanes[0] if coll else EventLane(gym,np,cfg,rows)
    records, pieces = [], []
    if vintage:
        old = event.seed_models(torch,cfg,gym,np,rows,"FULL","cpu",args,1)[0]
        old.lanes = [lane]
        old.actors, old.critic, old.target, old.norm = actors, critic, critic, norm
        base.set_seed(seed,np,torch)
    while True:
        r = lane.next()
        if diagnostic:
            pieces.extend(r["pieces"])
        if r["kind"] == "terminal":
            break
        if r["kind"] != "action":
            continue
        if vintage:
            # 逐架 mask 条件化旧优先级策略；只做跨接口诊断，不能算原生 83.34 回放。
            role = r["role"]
            x = torch.from_numpy(old.normalize(r["obs"][None]))
            t = torch.tensor([1+r["tick"]*cfg.tick_min],dtype=torch.float32)
            with torch.no_grad():
                old.ah[:,role] = actors[role].history.one(x,t,old.ah[:,role])
                old.ch[:,role] = critic.history[role].one(x,t,old.ch[:,role])
                d = event.distribution(torch,actors[role],old.ah[:,role],torch.tensor(r["mask"])[None])
                current = torch.tensor([lane.critic_context()],dtype=torch.float32)
                v = float(critic.value.raw(critic(old.ch,current)).item())
            r.update(action=pick_keyed(np,d.probs[0].numpy(),seed,lane,r),value=v)
        else:
            coll.decision([(0,r)],False,keyed=seed if diagnostic else None)
        if diagnostic:
            r["pieces"], pieces = pieces,[]
            records.append(r)
        lane.act(r["action"])
    metrics = lane.env.metrics()
    control = dict(lane.view.stat)
    if diagnostic:
        last_v = v if vintage and records else coll.probe(0) if coll else 0.
        tail = dict(tick=r["tick"],pieces=pieces,value=0. if r["complete"] else last_v)
        raw = advantages(records,tail,cfg.tick_min,args["gamma"],args["gae_lambda"],False)
        groups = advantages(records,tail,cfg.tick_min,args["gamma"],args["gae_lambda"],True)
        counter = Counter((a["tick"],a["role"]) for a in records)
        info = dict(
            passenger=sum(z["role"]==0 for z in records),
            aircraft=sum(z["role"]==1 for z in records),
            counts_per_tick=dict(Counter(Counter(z["tick"] for z in records).values())),
            passenger_batch_sizes=dict(Counter(v for (_,role),v in counter.items() if role==0)),
            gaps_ticks=dict(Counter(b["tick"]-a["tick"] for a,b in zip(records,records[1:]))),
            gae=[dict(tick=z["tick"],role=z["role"],atomic=a,timestamp=g)
                 for z,a,g in zip(records,raw,groups,strict=True)])
        return dict(metrics=metrics,control=control,diagnostic=info)
    return dict(metrics=metrics,control=control)


def minute_diagnostic(gym,np,torch,cfg,rows,norm,actors,seed,vintage):
    lane = per.make_lane(gym,np,cfg,rows)
    hidden = [torch.zeros((1,64)) for _ in range(2)]
    ticks = Counter()
    role_counts = Counter()

    def pick(role,ob,mask):
        e = lane.view.env
        t = torch.tensor([1+e.now*cfg.tick_min],dtype=torch.float32)
        x = torch.from_numpy(norm.normalize_obs(ob[None]))
        with torch.no_grad():
            net = actors[role]
            if vintage:
                hidden[role] = net.history.one(x,t,hidden[role])
            else:
                hidden[role] = net.history.one(x,t,torch.ones(1,dtype=torch.bool),hidden[role])
            dist = torch.distributions.Categorical(logits=net.head(hidden[role]).masked_fill(
                ~torch.tensor(mask,dtype=torch.bool)[None],-torch.inf))
        ticks[e.now] += 1
        role_counts[role] += 1
        item = dict(role=role,tick=e.now,aircraft=lane.plane.id if role else None)
        return pick_keyed(np,dist.probs[0].numpy(),seed,lane,item)

    try:
        ob,_ = lane.reset(seed=123)
        while not lane.view.env.done:
            v = lane.view
            pending = sum(p.state=="route" for p in v.env.passengers.values())
            for _ in range(max(0,pending-1)):
                dest = base.STATIONS[pick(0,ob,(True,True,True))]
                v.env._route(v.focal(),dest)
                v.stat["route_"+dest] += 1
                ob = v.observation()
            a = pick(0,ob,(True,True,True)) if pending else 0
            ob,_,_,_,info = lane.step(a)
            while any(info["legal"]):
                ob,_,_,_,info = lane.step(pick(1,ob,info["legal"]))
            ob,_,done,trunc,_ = lane.step(per.FINISH)
            if done or trunc:
                break
        return dict(metrics=lane.view.env.metrics(),control=dict(lane.view.stat),
                    diagnostic=dict(passenger=role_counts[0],aircraft=role_counts[1],
                                    counts_per_tick=dict(Counter(ticks.values()))))
    finally:
        lane.close()


def native_stack(gym,np,torch,cfg,rows,args,norm_file,method=None):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    nv = DummyVecEnv([lambda: per.make_lane(gym,np,cfg,rows)])
    norm = VecNormalize.load(str(norm_file),nv)
    norm.training = norm.norm_reward = False
    actors,crit,vn,(vc,opts),_ = per.build_models(torch,args,norm,True,torch.device("cpu"))
    if method == "M3_BATCH":
        activate_batch(torch,actors[0],opts,args,"cpu")
    return norm,actors,crit,vn,(vc,opts)


def evaluate_events(folder, cli, job, method, bank, cfg, args, gym, np, torch):
    native, pressure = [], []
    for mark in acac.MARKS:
        ptr = base.read(folder/"checkpoints"/f"{mark:09d}.json")
        model,nf = acac.checked_pointer(folder,ptr,mark)
        st = torch.load(model,map_location="cpu",weights_only=False)
        if (st["job"],st["real_steps"]) != (job,mark):
            raise ValueError("回放存档与训练格不匹配")
        norm,actors,crit,vn,extra = native_stack(gym,np,torch,cfg,bank[0][2],args,nf,method)
        try:
            per.load_weights(st,actors,crit,extra,vn,True)
            for name,role,rows in bank:
                if role=="final" and mark!=acac.STEPS:
                    continue
                # 验证回放用原需求；最终库固定五档，批次线额外回放同一变长场景。
                set_of_rates = ((1.,False),) if role=="validation" else tuple(
                    (rate,b) for b in ((False,True) if method in BATCH else (False,)) for rate in acac.RATES)
                for rate,burst in set_of_rates:
                    trace = batch_trace(rows) if burst else rows
                    first = trace[0].time_min
                    dense = base.validate_requests([replace(r,time_min=first+(r.time_min-first)/rate) for r in trace])
                    group = "burst" if burst else "standard"
                    for seed in ((123,124) if role=="validation" else (123,124,125)):
                        per.guard(cli.output)
                        dest = folder/"eval"/f"{mark}_{name}_{group}_{rate:.1f}_{seed}.json"
                        signed = [job["protocol_sha"],ptr["model_sha"],ptr["norm_sha"]]
                        if dest.exists():
                            old = base.read(dest)
                            if old["signature"]!=signed:
                                raise ValueError(f"回放缓存签名不符：{dest}")
                            row = old["row"]
                        else:
                            row = dict(mark=mark,rate=rate,scenario=group,trace=name,role=role,policy_seed=seed,
                                **event_episode(gym,np,torch,cfg,dense,norm,actors,crit,vn,seed,args))
                            base.save(dest,dict(signature=signed,row=row))
                        (native if role=="validation" else pressure).append(row)
        finally:
            norm.close()
        print(f"{folder.name}：回放 checkpoint {mark:,} 完成",flush=True)
    required = len(acac.MARKS)*8
    if len(native)!=required or len(pressure)!=(120 if method in BATCH else 60):
        raise RuntimeError("回放矩阵缺格")
    return dict(rows=native,pressure=pressure)


def reference_contract(root, proto, args, vendor, cfg):
    path = root/"PROTOCOL.json"
    s = base.read(path)
    if (s.get("schema"),s.get("method"),s.get("source_protocol"),s.get("harl_args"),
        s.get("harl_files"),s.get("config"),s.get("seeds"),s.get("real_steps_per_cell"),
        s.get("marks"),s.get("pressure_rates")) != (
            "corridor_e2_per_aircraft_v1",ANCHOR,proto,acac.canonical(args),vendor,acac.canonical(asdict(cfg)),
            list(acac.SEEDS),acac.STEPS,list(acac.MARKS),list(acac.RATES)):
        raise RuntimeError("不是匹配的逐架 ACAC Full 协议；拒绝替换成优先级版")
    for path_ in (per.__file__,acac.__file__,base.__file__):
        p = Path(path_)
        if not acac.same_source(p,s["code"].get(p.name)):
            raise RuntimeError(f"逐架基线源码指纹不符：{p.name}")
    return base.digest(path)


def reference_eval(root):
    refs = {}
    for seed in acac.SEEDS:
        cell = root/"cells"/f"{ANCHOR}__s{seed}"
        status = base.read(cell/"STATUS.json")
        p = cell/"EVALUATION.json"
        if (status["real_steps"],status["evaluated_through_final"],status["evaluation_sha"]) != (
                acac.STEPS,True,base.digest(p)):
            raise RuntimeError(f"逐架基线评估未完成或签名不匹配：{cell}")
        refs[seed] = {tuple(v["key"]):v["per_aircraft"] for e in base.read(p)["pressure"] for v in e["pairs"]}
        if len(refs[seed]) != 60:
            raise RuntimeError("逐架基线最终回放缺格")
    return refs


def pressure_map(result, m4):
    if m4:
        return {("standard",*tuple(p["key"])):p["per_aircraft"]
                for e in result["pressure"] for p in e["pairs"]}
    return {(r["scenario"],r["rate"],r["trace"],r["policy_seed"]):acac.scalar_metrics(r["metrics"])
            for r in result["pressure"]}


def run_summary(out, completed, errors, refs):
    def averages(rs):
        return {k:statistics.mean([x[k] for x in rs]) if rs and all(x[k] is not None for x in rs)
                else None for k in acac.METRICS}

    report = {}
    for method, by_seed in completed.items():
        report[method] = {"completed":len(by_seed),"by_scenario":{}}
        for group in (("standard","burst") if method in BATCH else ("standard",)):
            report[method]["by_scenario"][group] = {}
            for rate in acac.RATES:
                seed_rows = {}
                for seed, value in by_seed.items():
                    scores = [x for k,x in value.items() if k[:2]==(group,rate)]
                    if len(scores) != 12:
                        raise RuntimeError("最终回放少于四轨迹×三个种子")
                    seed_rows[seed] = averages(scores)
                report[method]["by_scenario"][group][str(rate)] = dict(
                    seeds=seed_rows, avg=averages(list(seed_rows.values())) if len(seed_rows)==4 else None)

    paired = []
    if any(m in completed for m in BATCH):
        # 批次线只用完全匹配的同轨迹控制组作为主对照。
        tests = [("M3_BATCH","M3_CONTROL",completed.get("M3_CONTROL",{}))]
    else:
        anchor = {s:{("standard",*k):v for k,v in values.items()} for s,values in refs.items()}
        tests = [(m,ANCHOR,anchor) for m in completed]
        if "M1_EVENT_TIME" in completed:
            tests.append(("M2_TIMESTAMP_GAE","M1_EVENT_TIME",completed["M1_EVENT_TIME"]))
    for m, ref_name, cmp in tests:
        for seed, results in completed.get(m,{}).items():
            if seed not in cmp:
                continue
            if results.keys() != cmp[seed].keys():
                raise RuntimeError("回放条件不一致，拒绝配对")
            for key,new in results.items():
                old = cmp[seed][key]
                paired.append(dict(method=m,ref=ref_name,seed=seed,key=key,
                                   delta={k:new[k]-old[k] if None not in (new[k],old[k]) else None
                                          for k in acac.METRICS}))
    base.save(out/"PAIRED.json",dict(rows=paired))
    base.save(out/"SUMMARY.json",dict(methods=report,failures=errors))


def train_line(cli, cfg, rows, bank, proto, ref_sha, args, vendor, runtime, gym, np, torch):
    methods = MAIN if cli.line=="main" else BATCH
    refs = reference_eval(cli.reference_per)
    source_rows = rows
    if cli.line=="batch":
        rows = batch_trace(rows)
    manifest = acac.canonical(dict(schema="acac_density_per_aircraft_v1",line=cli.line,
        methods=methods,source_protocol=proto,per_aircraft_reference_sha=ref_sha,
        original_train_sha=acac.demand_sha(source_rows),train_sha=acac.demand_sha(rows),
        burst_eval_sha={n:acac.demand_sha(batch_trace(rs)) for n,r,rs in bank if r=="final"}
                       if cli.line=="batch" else {},
        source={Path(f).name:base.digest(Path(f)) for f in (__file__,per.__file__,acac.__file__,base.__file__,
                                                           event.__file__,event_per.__file__)},
        runtime=runtime, device=cli.device, harl_args=args,harl_files=vendor,
        steps_per_cell=acac.STEPS,seeds=acac.SEEDS,marks=acac.MARKS,rates=acac.RATES,
        roles="逐架选站，飞机合法掩码，FIFO 乘客，不训练排序或修改物理",
        event="旧整分钟计量点及终止残段计预算；事件时间积分奖励；决策时只编码已见状态",
        resume="完整 rollout 权重、优化器、归一化和 RNG；恢复后环境从新回合开始",
        event_gae="同一 tick 的原子记录共用组级优势或分别算；真终止 V=0，截断与 rollout 边界 bootstrap",
        batch="同一派生请求轨迹；Control 原策略及逐动作裁剪，Batch 只有乘客头额外集合/前缀与联合裁剪",
        popart="保留逐架分钟采集和原 PPO，每 rollout 更新价值统计、保原单位输出后冻结小批次尺度"))
    path = cli.output/"PROTOCOL.json"
    if path.exists() and base.read(path)!=manifest:
        raise RuntimeError("运行目录已绑定另一训练合同")
    if not path.exists() and (cli.output/"cells").exists():
        raise RuntimeError("已有 cells 缺少合同，不覆盖")
    base.save(path,manifest)
    bank_dump = dict(train=[asdict(r) for r in rows],**{n:[asdict(r) for r in rs] for n,_,rs in bank})
    if cli.line=="batch":
        bank_dump["train_original"] = [asdict(r) for r in source_rows]
        bank_dump.update({n+"_burst":[asdict(r) for r in batch_trace(rs)] for n,r,rs in bank if r=="final"})
    base.save(cli.output/"DEMAND_BANK.json",bank_dump)
    sha = base.digest(path)
    completed,errors = {m:{} for m in methods},{}
    for method in methods:
        for seed in acac.SEEDS:
            cell = cli.output/"cells"/f"{method}__s{seed}"
            job = dict(method=method, seed=seed, steps=acac.STEPS,protocol_sha=sha)
            jp,ep,sp = (cell/f for f in ("JOB.json","EVALUATION.json","STATUS.json"))
            try:
                per.guard(cli.output)
                if jp.exists() and base.read(jp)!=job:
                    raise ValueError("历史 JOB 身份不符")
                base.save(jp,job)
                if not sp.exists():
                    print(f"{cell.name}：开始或继续",flush=True)
                    if method=="M4_POPART":
                        cli.method = "ACAC_FULL"
                        per.acac_update = popart_update
                        try:
                            per.train_cell(cell,cli,job,seed,cfg,rows,args,gym,np,torch)
                        finally:
                            per.acac_update = original_update
                        anchor = {rate:dict(rate=rate, model={}, pairs=[
                                     dict(key=list(k),model=v) for k,v in refs[seed].items() if k[0]==rate])
                                  for rate in acac.RATES}
                        # 复用逐架原五档评估器，将其历史比较列明确绑定同一逐架基线。
                        status = per.eval_cell(cell,cli,job,cfg,bank,anchor,args,gym,np,torch)
                    else:
                        train_event(cell,cli,method,job,cfg,rows,args,gym,np,torch)
                        result = evaluate_events(cell,cli,job,method,bank,cfg,args,gym,np,torch)
                        base.save(ep,result)
                        status = dict(job=job,real_steps=acac.STEPS,evaluated_through_final=True,
                                      evaluation_sha=base.digest(ep))
                    base.save(sp,status)
                st = base.read(sp)
                if (st["job"],st["real_steps"],st["evaluated_through_final"],st["evaluation_sha"]) != (
                        job,acac.STEPS,True,base.digest(ep)):
                    raise RuntimeError("完成标记与本组评估数据不一致")
                scores = pressure_map(base.read(ep),method=="M4_POPART")
                expected = {("standard",*k) for k in refs[seed]}
                if method in BATCH:
                    expected |= {("burst",*k) for k in refs[seed]}
                if scores.keys()!=expected:
                    raise RuntimeError("完整压力矩阵与固定配对条件不符")
                completed[method][seed] = scores
                print(f"{cell.name}：完成",flush=True)
            except (KeyboardInterrupt,InterruptedError):
                run_summary(cli.output,completed,errors,refs)
                return 130
            except Exception:
                errors[cell.name] = traceback.format_exc()
                base.save(cell/"ERROR.json",dict(job=job,error=errors[cell.name]))
                print(errors[cell.name],flush=True)
            run_summary(cli.output,completed,errors,refs)
    if errors:
        return 1
    base.save(cli.output/"RUN_COMPLETE.json",dict(methods=methods,cells=len(methods)*4,
              real_steps=len(methods)*4*acac.STEPS,protocol_sha=sha))
    return 0


def run_diag(cli, cfg, bank, args, gym, np, torch):
    from types import SimpleNamespace

    sources = [(ANCHOR,cli.reference_per,ANCHOR,False)]
    if cli.event_reference is not None:
        sources.append(("EVENT_PER_AIRCRAFT",cli.event_reference,event_per.METHOD,True))
    if cli.priority_event_reference is not None:
        sources.append(("EVENT_PRIORITY_TRANSFER",cli.priority_event_reference,"ACAC_EVENT_FULL",True))
    progress, failures = [], {}
    for label,root,prefix,vintage in sources:
        if not root.is_dir():
            failures[label] = "源目录不存在"
            continue
        for seed in acac.SEEDS:
            cell = root/"cells"/f"{prefix}__s{seed}"
            ptr = cell/"checkpoints"/f"{acac.STEPS:09d}.json"
            if not ptr.exists():
                failures[f"{label}/s{seed}"] = "最终 checkpoint 尚不可用；可单独重跑补齐"
                continue
            norm = None
            try:
                meta = base.read(ptr)
                mf,nf = acac.checked_pointer(cell,meta,acac.STEPS)
                st = torch.load(mf,map_location="cpu",weights_only=False)
                if st["real_steps"] != acac.STEPS or st["job"]["seed"] != seed:
                    raise RuntimeError("诊断 checkpoint 的步数或训练种子不匹配")
                trace = bank[0][2]
                if vintage:
                    shape = base.build_gym(gym,np)(cfg,trace,"MAPPO").observation_space.shape
                    A,C = event.model_classes(torch)
                    actors = [A(shape[0],True) for _ in range(2)]
                    crit = C(shape[0],True,True)
                    for a,w in zip(actors,st["actors"],strict=True):
                        a.load_state_dict(w)
                    crit.load_state_dict(st["critic"])
                    with nf.open("rb") as f:
                        rms = pickle.load(f)
                    def norm_ob(x):
                        return np.clip((x-rms.mean)/np.sqrt(rms.var+1e-8),-10.,10.).astype(np.float32)
                    norm = SimpleNamespace(normalize_obs=norm_ob, mean=rms.mean,var=rms.var,close=lambda:None)
                    vn = None
                else:
                    norm,actors,crit,vn,extra = native_stack(gym,np,torch,cfg,trace,args,nf)
                    per.load_weights(st,actors,crit,extra,vn,True)
                for name,kind,rs in bank:
                    if kind!="final":
                        continue
                    t0 = rs[0].time_min
                    dense = base.validate_requests([replace(r,time_min=t0+(r.time_min-t0)/1.4) for r in rs])
                    for rng in (123,124,125):
                        for clock in ("minute","event"):
                            file = cli.output/"cells"/f"{label}_{seed}_{name}_{rng}_{clock}.json"
                            signature = [meta["model_sha"],meta["norm_sha"],acac.demand_sha(dense),
                                         base.digest(Path(__file__))]
                            prev = base.read(file) if file.exists() else {}
                            if prev.get("signature")==signature:
                                progress.append(dict(seed=seed,source=label,trace=name,rng=rng,clock=clock))
                                continue
                            if clock=="minute":
                                row = minute_diagnostic(gym,np,torch,cfg,dense,norm,actors,rng,vintage)
                            else:
                                row = event_episode(gym,np,torch,cfg,dense,norm,actors,crit,vn,rng,args,
                                                    diagnostic=True,vintage=vintage)
                            case = dict(seed=seed,source=label,trace=name,rng=rng,clock=clock)
                            base.save(file,dict(case,signature=signature,rate=1.4,**row))
                            progress.append(case)
                            print(f"{label} s{seed} {name} RNG={rng} {clock}：完成",flush=True)
            except Exception:
                failures[f"{label}/s{seed}"] = traceback.format_exc()
                print(failures[f"{label}/s{seed}"],flush=True)
            finally:
                if norm is not None:
                    norm.close()
            base.save(cli.output/"PROGRESS.json",dict(completed=len(progress),cases=progress, failures=failures))
    base.save(cli.output/"SUMMARY.json",dict(completed=len(progress),cases=progress,failures=failures,
              scope="冻结策略交叉回放，不归因为训练机制；优先级模型复用逐架掩码不是原生 83.34"))
    if not failures:
        base.save(cli.output/"RUN_COMPLETE.json",dict(completed=len(progress)))
    return 0 if progress else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("config","train-trace","base-output","harl-dir","reference-per","output"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--event-reference",type=Path)
    p.add_argument("--priority-event-reference",type=Path)
    p.add_argument("--line",choices=("main","batch","diag"),required=True)
    cli = p.parse_args()
    cli.device = "cpu" if cli.line=="diag" else "cuda"
    outputs = cli.output.resolve()
    cli.output = outputs/cli.line
    for root in (cli.reference_per,cli.base_output,cli.event_reference,cli.priority_event_reference):
        if root is not None:
            r = root.resolve()
            if r==outputs or r in outputs.parents or outputs in r.parents:
                p.error("新输出同历史输入重叠，不允许覆盖")
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if cli.line!="diag" and (not torch.cuda.is_available() or torch.cuda.device_count()!=1):
        p.error("训练须显式暴露且仅暴露单张 CUDA GPU")
    runtime = dict(torch=str(torch.__version__),numpy=np.__version__,sb3=sb3.__version__,gymnasium=gym.__version__)
    cfg,rows,bank,proto = acac.bank_for(cli,runtime)
    args,_,vendor = base.harl_vendor(cli.harl_dir.resolve(),np,torch)
    ref_sha = reference_contract(cli.reference_per,proto,args,vendor,cfg)
    with base.lock_run(cli.output):
        if cli.line=="diag":
            return run_diag(cli,cfg,bank,args,gym,np,torch)
        return train_line(cli,cfg,rows,bank,proto,ref_sha,args,vendor,runtime,gym,np,torch)


if __name__=="__main__":
    raise SystemExit(main())
