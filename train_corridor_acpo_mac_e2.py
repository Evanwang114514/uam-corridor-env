"""E2 六组信用实验：同一入口用 --line 分两条进程线，保留原 ACAC 物理。"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import math
from pathlib import Path
import shutil
import time
import traceback

import train_corridor_acac_mappo_e2 as old
from corridor_env import validate_requests

base = old.base
LINES = {"acpo": ("acpo_full", "acpo_no_chain", "acpo_no_belief"),
         "mac": ("mac_c2", "mac_naive_iacc_event", "mac_iaicc_event")}


def spec(method):
    return (method.startswith("acpo"), method in {"acpo_full", "acpo_no_chain"},
            {"acpo_full": "chain", "acpo_no_belief": "chain", "acpo_no_chain": "dense",
             "mac_c2": "dense", "mac_naive_iacc_event": "joint", "mac_iaicc_event": "role"}[method])


def models(torch, dim, method):
    nn = torch.nn
    Actor, Critic, width = old.model_types(torch)
    acpo, belief, clock = spec(method)

    class Belief(nn.Module):
        def __init__(self):
            super().__init__()
            self.cell = nn.GRUCell(3, 16)

        def forward(self, probs, mask):
            # 顺序编码合法乘客概率；无效项保持原状态，不以均值代替多个乘客。
            h = probs.new_zeros((*probs.shape[:-2], 16))
            for i in range(probs.shape[-2]):
                x = self.cell(probs[..., i, :].reshape(-1, 3), h.reshape(-1, 16)).reshape_as(h)
                h = torch.where(mask[..., i, None], x, h)
            return h

    class AirActor(Actor):
        def __init__(self):
            super().__init__(dim, True)
            if belief:
                self.belief = Belief()
                self.delta = nn.Linear(width + 16, 3, bias=False)
                nn.init.zeros_(self.delta.weight)

        def logits(self, h, probs, mask):
            z = self.head(h)
            if belief:
                adjustment = self.delta(torch.cat((h, self.belief(probs, mask)), dim=-1))
                z = z + adjustment * mask.any(-1, keepdim=True)
            return z

    class LocalValue(nn.Module):
        def __init__(self, role):
            super().__init__()
            self.history = Actor(dim, True).history
            self.scalar = nn.Linear(width, 1)
            if role == 1 and belief:
                self.belief = Belief()
                self.delta = nn.Linear(width + 16, 1, bias=False)
                nn.init.zeros_(self.delta.weight)

        def forward(self, h, probs, mask):
            y = self.scalar(h)
            if hasattr(self, "belief"):
                y = y + self.delta(torch.cat((h, self.belief(probs, mask)), -1)) * mask.any(-1, keepdim=True)
            return y.squeeze(-1)

    class CentralValue(Critic):
        def __init__(self, two):
            super().__init__(dim, True, True)
            if two:
                self.value = nn.Linear(2 * width, 2)
            self.two = two

        def forward(self, p, a):
            # 原 Attention 融合；C2 只换双输出头，M3 则实例化两套完整网络。
            x = torch.stack((p, a), dim=-2).reshape(-1, 2, width) + self.position
            n = self.ln1(x)
            x = x + self.attn(n, n, n, need_weights=False)[0]
            x = self.lnf(x + self.ff(self.ln2(x)))
            return self.value(x.flatten(1)).reshape(*p.shape[:-1], 2 if self.two else 1)

    if acpo:
        critics = [LocalValue(i) for i in range(2)]
        encoders = [(i, i, critics[i].history) for i in range(2)]
    else:
        critics = [CentralValue(method == "mac_c2") for _ in range(2 if clock == "role" else 1)]
        encoders = [(j, i, n.history[i]) for j, n in enumerate(critics) for i in range(2)]

    def value(h, role, probs, mask):
        if acpo:
            return critics[role](h[role], probs, mask)
        k = role if clock == "role" else 0
        return critics[k](h[2*k], h[2*k+1])[..., role if method == "mac_c2" else 0]

    return [Actor(dim, True), AirActor()], critics, encoders, value, width


def estimates(np, data, method, values, boundary, gamma, lam):
    """奖励只在物理轴上一份；节点排序键是 (分钟, 阶段)。"""
    kind = spec(method)[2]
    reward, done, valid = (data[k] for k in ("reward", "done", "valid"))
    length, lanes = reward.shape
    adv = np.zeros_like(values)
    td = np.zeros_like(values)
    targets = values.copy()
    keep = np.ones_like(valid) if method == "mac_c2" else valid.copy()
    counts = [Counter(), Counter()]
    reward_sums = [0., 0.]
    for lane in range(lanes):
        lo = 0
        for hi in [*(np.flatnonzero(done[:, lane]) + 1), length]:
            if hi <= lo:
                continue
            if done[hi-1, lane]:
                boot = boundary[hi-1, lane] if data["truncated"][hi-1, lane] else (0., 0.)
            else:
                boot = boundary[-1, lane]
            if kind == "dense":
                groups = [[(t, role) for t in range(lo, hi)] for role in range(2)]
            elif kind == "role":
                groups = [[(t, role) for t in range(lo, hi) if valid[t,lane,role]] for role in range(2)]
            else:
                groups = [[(t, role) for t in range(lo, hi) for role in range(2) if valid[t,lane,role]]]
            for group in groups:
                carry = 0.
                right, next_role = hi, 0 if kind in {"joint", "chain"} else group[-1][1] if group else 0
                next_v = boot[next_role]
                for left, role in reversed(group):
                    dt = right - left
                    segment = reward[left:right, lane]
                    if kind == "chain":
                        # 每个角色相位半步；奖励仍只在分钟末到达。缺机会就跳过该节点。
                        discount = gamma ** (dt + (next_role-role)/2.)
                        subtotal = np.dot(gamma ** (np.arange(dt)+(1-role)/2.), segment)
                        trace = lam ** (dt + (next_role-role)/2.)
                    else:
                        discount = gamma ** dt
                        subtotal = np.dot(gamma ** np.arange(dt), segment)
                        trace = lam ** dt
                    d = subtotal + discount*next_v - values[left,lane,role]
                    carry = d + discount*trace*carry
                    td[left,lane,role] = d
                    adv[left,lane,role] = carry
                    targets[left,lane,role] += carry
                    if valid[left,lane,role]:
                        counts[role][int(dt)] += 1
                        reward_sums[role] += float(subtotal)
                    right, next_role, next_v = left, role, values[left,lane,role]
            lo = hi
    return adv, targets, keep, dict(window_gaps=[dict(c) for c in counts], window_reward_sums=reward_sums,
                                    td_mean=[float(td[:,:,r][valid[:,:,r]].mean()) if valid[:,:,r].any() else None
                                             for r in range(2)])


def normal_index(method, role):
    return 0 if method == "mac_naive_iacc_event" else role


def update(torch, np, nets, opts, vnorm, vc, d, method, args, device):
    actors, critics, encoders, value, _ = nets
    t = lambda x: torch.as_tensor(x, device=device)
    actual = d["valid"]
    values, end = d["value"].copy(), d["boundary"].copy()
    for r in range(2):
        vn = vnorm[normal_index(method,r)]
        values[:,:,r] = vn.denormalize(values[:,:,r,None])[...,0]
        end[:,:,r] = vn.denormalize(end[:,:,r,None])[...,0]
    adv, target, keep, report = estimates(np,d,method,values,end,args["gamma"],args["gae_lambda"])
    normalized = np.zeros_like(adv)
    sums, ns = Counter(), Counter()

    def log(k,v):
        sums[k] += float(v)
        ns[k] += 1

    for r in range(2):
        hit = actual[:,:,r]
        if hit.any():
            ar = adv[:,:,r][hit]
            normalized[:,:,r][hit] = (ar-ar.mean())/(ar.std()+1e-5)
            log(f"advantage_{r}", ar.mean())
            e = target[:,:,r][hit] - values[:,:,r][hit]
            log(f"explained_variance_{r}", 1-e.var()/(target[:,:,r][hit].var()+1e-8))
    block = int(args["data_chunk_length"])
    chunks = old.segments(np,d["done"],block)

    def batches(epochs, mini, shuffle=True):
        for _ in range(epochs):
            indices = np.random.permutation(len(chunks)) if shuffle else np.arange(len(chunks))
            for ii in np.array_split(indices, min(mini,len(chunks))):
                lane, start, end = np.asarray([chunks[i] for i in ii]).T
                ti = start[:,None]+np.arange(block)
                yield lane, start, np.minimum(ti,end[:,None]-1), ti<end[:,None]

    def sequence(net, r, lane, start, ti, exists, memory, k):
        hit = actual[ti,lane[:,None],r] & exists
        return net.sequence(t(d["obs"][ti,lane[:,None],r]),t(d["clock"][ti,lane[:,None]]),t(hit),
                            t(d[memory][start,lane,k]),t(np.argwhere(hit)),torch.as_tensor(hit.sum(1).clip(1)))

    def beliefs(i,j):
        return t(d["belief"][i,j,None,:]), t(actual[i,j,0,None])

    def actor_dist(r,lane,start,ti,exists):
        hit = exists & actual[ti,lane[:,None],r]
        if not hit.any():
            return None
        i,j = ti[hit],np.broadcast_to(lane[:,None],ti.shape)[hit]
        h = sequence(actors[r].history,r,lane,start,ti,exists,"ah",r)[t(hit)]
        logits = actors[r].head(h) if r == 0 else actors[r].logits(h,*beliefs(i,j))
        return torch.distributions.Categorical(logits=logits),i,j

    # 正式首个 rollout 原地验收；不另外启动试跑，不修改训练随机序列。
    if d.get("audit"):
        peak = 0.
        with torch.no_grad():
            for batch in batches(1,args["actor_num_mini_batch"],False):
                for r in range(2):
                    z = actor_dist(r,*batch)
                    if z is not None:
                        dist,i,j = z
                        err = float((dist.log_prob(t(d["action"][i,j,r]))-t(d["logp"][i,j,r])).abs().max())
                        if not math.isfinite(err):
                            raise FloatingPointError("行为概率重算产生非有限值")
                        peak = max(peak,err)
        if not math.isfinite(peak) or peak > 3e-4:
            raise RuntimeError(f"采样与 PPO 重算 log-prob 不一致：{peak}")
        report["behavior_logp_max_error"] = peak
        print(f"首 rollout 行为概率核对通过：{peak:.3g}",flush=True)

    for batch in batches(args["ppo_epoch"],args["actor_num_mini_batch"]):
        for r in range(2):
            z = actor_dist(r,*batch)
            if z is None:
                continue
            dist,i,j = z
            delta = dist.log_prob(t(d["action"][i,j,r]))-t(d["logp"][i,j,r])
            ratio = delta.exp()
            clip = args["clip_param"]
            goal = t(normalized[i,j,r])
            loss = -torch.minimum(ratio*goal, ratio.clamp(1-clip,1+clip)*goal).mean()
            old.optimize(torch,opts[r],actors[r],loss-args["entropy_coef"]*dist.entropy().mean(),args)
            log(f"actor_loss_{r}",loss.item())
            log(f"approx_kl_{r}",(ratio-1-delta).mean().item())
            log(f"clip_fraction_{r}",((ratio-1).abs()>clip).float().mean().item())
            if r == 0 and spec(method)[1]:
                # 行为策略概率固定输入下游；KL 仅作旧/新策略漂移诊断，不是额外 loss。
                probs=t(d["belief"][i,j]).clamp_min(1e-12)
                log("belief_policy_drift_kl",(probs*(probs.log()-dist.logits.detach())).sum(-1).mean().item())

    for lane,start,ti,exists in batches(args["critic_epoch"],args["critic_num_mini_batch"]):
        h = [sequence(net,r,lane,start,ti,exists,"ch",k) for k,(_,r,net) in enumerate(encoders)]
        pre = [x if r==0 else torch.cat((t(d["ch"][start,lane,k])[:,None],x[:,:-1]),1)
               for k,((_,r,_),x) in enumerate(zip(encoders,h,strict=True))]
        losses = defaultdict(list)
        for r in range(2):
            hit = exists & keep[ti,lane[:,None],r]
            if not hit.any():
                continue
            i,j = ti[hit],np.broadcast_to(lane[:,None],ti.shape)[hit]
            histories = pre if r==0 or method=="mac_c2" else h
            p, mask = beliefs(i,j)
            prediction = value([x[t(hit)] for x in histories],r,p,mask)
            k = normal_index(method,r)
            loss = vc.cal_value_loss(prediction[:,None], t(d["value"][i,j,r,None]), t(target[i,j,r,None]),vnorm[k])
            losses[0 if len(critics)==1 else r].append(loss)
            log(f"critic_loss_{r}",loss.item())
        for i,terms in losses.items():
            old.optimize(torch,opts[i+2],critics[i],args["value_loss_coef"]*torch.stack(terms).mean(),args)
    return dict(report, **{k:sums[k]/ns[k] for k in sums})


def train(cli, cell, job, method, cfg, rows, env_type, args, torch, np, *, budget=old.STEPS, length=base.LENGTH,
          stop_after=None):
    from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize
    from harl.algorithms.critics.v_critic import VCritic
    from harl.common.valuenorm import ValueNorm

    device = torch.device(cli.device)
    base.set_seed(job["seed"],np,torch)
    mark = old.MARKS if budget==old.STEPS else (budget,)
    lanes = base.LANES
    assert budget % (lanes*length) == 0
    ptr = cell/"RESUME.json"
    meta = base.read(ptr) if ptr.exists() else None
    real = meta["real_steps"] if meta else 0
    if not 0 <= real <= budget or real%(lanes*length):
        raise ValueError("恢复点不在合法 rollout 边界")
    if meta:
        model_path,norm_path = old.checked_pointer(cell,meta,real)
    if real==budget:
        return
    make = [lambda: env_type(cfg,rows,"MAPPO") for _ in range(lanes)]
    vec = SubprocVecEnv(make,start_method="spawn") if budget==old.STEPS else DummyVecEnv(make)
    norm = None
    failed = True
    try:
        norm = VecNormalize.load(str(norm_path),vec) if meta else VecNormalize(vec,norm_obs=True,norm_reward=False,gamma=args["gamma"])
        if not norm.norm_obs or norm.norm_reward:
            raise ValueError("归一化不符合原入口")
        dim = norm.observation_space.shape[0]
        nets = models(torch,dim,method)
        actors, critics, encoders, value, width = nets
        modules = [*actors,*critics]
        for m in modules:
            m.to(device)
        vn = [ValueNorm(1,device=device) for _ in range(1 if method=="mac_naive_iacc_event" else 2)]
        vc = VCritic(args,norm.observation_space,device=device)
        rates = [args["lr"]]*2+[args["critic_lr"]]*len(critics)
        opts = [torch.optim.Adam(m.parameters(),lr=lr,eps=args["opti_eps"],weight_decay=args["weight_decay"])
                for m,lr in zip(modules,rates,strict=True)]
        if meta:
            state = torch.load(model_path,map_location="cpu",weights_only=False)
            if (state["job"],state["real_steps"]) != (job,real):
                raise ValueError("恢复点身份不符")
            for m,o,w,op in zip(modules,opts,state["weights"],state["optimizers"],strict=True):
                m.load_state_dict(w,strict=True)
                o.load_state_dict(op)
            for n,w in zip(vn,state["norm_v"],strict=True):
                n.load_state_dict(w,strict=True)
            base.rng_restore(state["rng"],device,np,torch)
        t = lambda x: torch.as_tensor(x,device=device)
        obs = norm.reset()
        pok = np.array([x["eligible"] for x in vec.reset_infos],bool)
        clock = np.ones(lanes,np.int32)
        ah = [torch.zeros(lanes,width,device=device) for _ in actors]
        ch = [torch.zeros_like(ah[0]) for _ in encoders]
        started, begin = real,time.monotonic()
        shape = (length,lanes)
        while real < budget and (stop_after is None or real < stop_after):
            if (cli.output/"STOP_REQUESTED").exists() or (budget==old.STEPS and shutil.disk_usage(cli.output).free<5*2**30):
                raise InterruptedError("暂停标记或磁盘余量低于 5 GiB")
            for op,lr in zip(opts,rates,strict=True):
                op.param_groups[0]["lr"] = lr*(1-real/budget)
            d = dict(obs=np.empty((*shape,2,dim),np.float32),ah=np.empty((*shape,2,width),np.float32),
                     ch=np.empty((*shape,len(ch),width),np.float32),valid=np.empty((*shape,2),bool),
                     clock=np.empty(shape,np.int32), belief=np.empty((*shape,3),np.float32),
                     value=np.empty((*shape,2),np.float32),boundary=np.zeros((length+1,lanes,2),np.float32),
                     reward=np.empty(shape,np.float32),done=np.empty(shape,bool),truncated=np.empty(shape,bool),
                     action=np.empty((*shape,2),np.int64),logp=np.empty((*shape,2),np.float32),audit=real==started)

            @torch.no_grad()
            def preview(x, c, p_valid, index):
                # 边界只读已取得的 P 阶段状态；不能用下一分钟的真实 A 观测或动作。
                h = [net.one(t(x),t(c),t(p_valid),ch[k][index]) if role==0 else ch[k][index]
                     for k,(_,role,net) in enumerate(encoders)]
                empty=t(np.zeros((len(x),1,3),np.float32))
                mask=t(np.zeros((len(x),1),bool))
                return torch.stack([value(h,r,empty,mask) for r in range(2)],1).cpu().numpy()

            with torch.no_grad():
                for k in range(length):
                    d["obs"][k,:,0],d["clock"][k] = obs,clock
                    d["ah"][k],d["ch"][k] = torch.stack(ah,1).cpu().numpy(),torch.stack(ch,1).cpu().numpy()
                    ah[0]=actors[0].history.one(t(obs),t(clock),t(pok),ah[0])
                    for j,(_,r,net) in enumerate(encoders):
                        if r==0:
                            ch[j]=net.one(t(obs),t(clock),t(pok),ch[j])
                    pd=torch.distributions.Categorical(logits=actors[0].head(ah[0]))
                    probs=pd.probs[:,None,:]*t(pok[:,None,None])
                    mask=t(pok[:,None])
                    d["belief"][k]=probs[:,0].cpu().numpy()
                    p=pd.sample()
                    d["value"][k,:,0]=value(ch,0,probs,mask).cpu().numpy()
                    if method=="mac_c2":
                        d["value"][k,:,1]=value(ch,1,probs,mask).cpu().numpy()
                    mid,r0,d0,in0=norm.step(p.cpu().numpy())
                    if np.any(r0) or np.any(d0) or any(x["physical_increment"]!=0 for x in in0):
                        raise RuntimeError("P→A 不能推进物理时钟或再次计奖励")
                    aok=np.array([x["eligible"] for x in in0],bool)
                    ah[1]=actors[1].history.one(t(mid),t(clock),t(aok),ah[1])
                    for j,(_,r,net) in enumerate(encoders):
                        if r==1:
                            ch[j]=net.one(t(mid),t(clock),t(aok),ch[j])
                    if method!="mac_c2":
                        d["value"][k,:,1]=value(ch,1,probs,mask).cpu().numpy()
                    ad=torch.distributions.Categorical(logits=actors[1].logits(ah[1],probs,mask))
                    a=ad.sample()
                    nxt,reward,done,info=norm.step(a.cpu().numpy())
                    if any(x["physical_increment"]!=1 for x in info):
                        raise RuntimeError("A 阶段必须只推进一个原生步")
                    d["obs"][k,:,1]=mid
                    d["valid"][k]=np.stack((pok,aok),1)
                    d["reward"][k],d["done"][k]=reward,done
                    truncated=np.array([x.get("TimeLimit.truncated",False) for x in info],bool)
                    d["truncated"][k]=truncated
                    d["action"][k]=torch.stack((p,a),1).cpu().numpy()
                    d["logp"][k]=torch.stack((pd.log_prob(p),ad.log_prob(a)),1).cpu().numpy()
                    ix=np.flatnonzero(truncated)
                    if len(ix):
                        term=np.stack([info[i]["terminal_observation"] for i in ix])
                        # 截断状态是物理结束观测，不是 vec 自动重置后的新回合。
                        d["boundary"][k,ix]=preview(term,clock[ix]+1,np.zeros(len(ix),bool),ix)
                    active=t((~done)[:,None])
                    ah=[x*active for x in ah]
                    ch=[x*active for x in ch]
                    clock=np.where(done,1,clock+1)
                    pok=np.array([vec.reset_infos[j]["eligible"] if done[j] else x["eligible"] for j,x in enumerate(info)],bool)
                    obs=nxt
                    if (k+1)%256==0:
                        base.save(cell/"LIVE.json",dict(phase="collect_real",real_steps=real+(k+1)*lanes,
                                   real_fps=(real-started+(k+1)*lanes)/max(1.,time.monotonic()-begin)))
                d["boundary"][-1]=preview(obs,clock,pok,np.arange(lanes))
            stats=update(torch,np,nets,opts,vn,vc,d,method,args,device)
            real += lanes*length
            state=dict(job=job,real_steps=real,weights=[n.state_dict() for n in modules],
                       optimizers=[o.state_dict() for o in opts],norm_v=[n.state_dict() for n in vn],rng=base.rng_snapshot(np,torch))
            base.save_generation(cell,real,budget,mark,norm,lambda p:torch.save(state,p),".pt")
            metric=dict(stats,phase="trained_rollout",real_steps=real, real_fps=(real-started)/max(1.,time.monotonic()-begin),
                        legal_P=int(d["valid"][:,:,0].sum()),legal_A=int(d["valid"][:,:,1].sum()),
                        legal_joint_nodes=int(d["valid"].sum()),zero_minute_PA=int(d["valid"].all(2).sum()),
                        terminal=int((d["done"] & ~d["truncated"]).sum()),truncated=int(d["truncated"].sum()))
            if spec(method)[1] and d["valid"][:,:,0].any():
                q=d["belief"][d["valid"][:,:,0]].clip(1e-12)
                metric["belief_entropy"]=float(-(q*np.log(q)).sum(1).mean())
            base.save(cell/"updates"/f"{real:09d}.json",metric)
            base.save(cell/"LIVE.json",metric)
        failed=False
    finally:
        old.close_vector(norm if norm is not None else vec, failed)


def load_policy(folder, mark, job, method, torch):
    import pickle
    meta = base.read(folder/"checkpoints"/f"{mark:09d}.json")
    model, norm_path = old.checked_pointer(folder,meta,mark)
    state = torch.load(model, map_location="cpu", weights_only=False)
    if (state["job"],state["real_steps"]) != (job,mark):
        raise RuntimeError("评估权重身份与步数不符")
    with norm_path.open("rb") as f:
        norm = pickle.load(f)
    if not norm.norm_obs or norm.norm_reward:
        raise ValueError("回放归一化合同不同")
    norm.training = False
    actors, _, _, _, width = models(torch,norm.observation_space.shape[0],method)
    for a,w in zip(actors,state["weights"][:2],strict=True):
        a.load_state_dict(w,strict=True)
        a.eval()
    return actors,norm,width,meta


def episode(env_type,cfg,rows,seed,bundle,np,torch):
    base.set_seed(seed,np,torch)
    actors,norm,width,_ = bundle
    env = env_type(cfg,rows,"MAPPO")
    hidden = [torch.zeros((1,width)) for _ in actors]

    def distribution(x,role,probs=None,mask=None):
        obs=torch.as_tensor(norm.normalize_obs(x[None]))
        minute=(env.env.now//env.env._ticks(cfg.decision_min))+1
        hidden[role]=actors[role].history.one(obs,torch.tensor([minute]),torch.tensor([env.eligible()]),hidden[role])
        logits=actors[0].head(hidden[0]) if role==0 else actors[1].logits(hidden[1],probs,mask)
        return torch.distributions.Categorical(logits=logits)

    try:
        with torch.no_grad():
            x,_=env.reset(seed=123)
            while not env.env.done:
                pending=sum(p.state=="route" for p in env.env.passengers.values())
                emitted=[]
                for _ in range(max(0,pending-1)):
                    dist=distribution(x,0)
                    emitted.append(dist.probs)
                    station=base.STATIONS[int(dist.sample().item())]
                    env.env._route(env.focal(),station)
                    env.stat["route_"+station] += 1
                    x=env.observation()
                dist=distribution(x,0)
                if pending:
                    emitted.append(dist.probs)
                x,r,d,tr,info=env.step(int(dist.sample().item()))
                if r or d or tr or info["physical_increment"]:
                    raise RuntimeError("评估乘客阶段错误推进")
                probs=torch.stack(emitted,1) if emitted else torch.zeros((1,1,3))
                mask=torch.full(probs.shape[:-1],bool(emitted),dtype=torch.bool)
                x,_,_,_,info=env.step(int(distribution(x,1,probs,mask).sample().item()))
                if info["physical_increment"]!=1:
                    raise RuntimeError("评估动作没有推进一分钟")
        return dict(metrics=env.env.metrics(),control=dict(env.stat))
    finally:
        env.close()


def evaluate(cli,cell,job,method,cfg,bank,env_type,reference,np,torch):
    validation, pressure = [], []
    for mark in old.MARKS:
        bundle = load_policy(cell,mark,job,method,torch)
        sig = {k:bundle[3][k] for k in ("model_sha","norm_sha")}

        def record(rows,role,name,rate,seed):
            if (cli.output/"STOP_REQUESTED").exists():
                raise InterruptedError("按暂停标记退出评估")
            path=cell/role/f"{mark:09d}_{rate:.1f}_{name}_{seed}.json"
            meta=dict(signature=sig,step=mark,trace=name,rate=rate,policy_seed=seed,role=role)
            if path.exists():
                out=base.read(path)
                if any(out[k]!=v for k,v in meta.items()):
                    raise ValueError("回放缓存合同不符")
                return out
            out=dict(meta,**episode(env_type,cfg,rows,seed,bundle,np,torch))
            base.save(path,out)
            return out

        for name,role,rows in bank:
            if role=="validation":
                validation.extend(record(rows,role,name,1.,s) for s in (123,124))
        if mark!=old.STEPS:
            continue
        by_rate={r["rate"]:r for r in reference["pressure"]}
        for rate in old.RATES:
            raw=[]
            for name,role,rows in bank:
                if role!="final":
                    continue
                start=min(r.time_min for r in rows)
                scaled=validate_requests([replace(r,time_min=start+(r.time_min-start)/rate) for r in rows])
                raw.extend(record(scaled,"pressure",name,rate,s) for s in (123,124,125))
            ref={tuple(x["key"]):x["model"] for x in by_rate[rate]["pairs"]}
            if len(raw)!=12 or len(ref)!=12 or {x["metrics"]["planned"] for x in raw}!={300}:
                raise RuntimeError("最终评估矩阵未对齐已有 12×300 合同")
            pairs=[]
            for row in raw:
                key=(rate,row["trace"],row["policy_seed"])
                m,r=old.scalar_metrics(row["metrics"]),ref[key]
                diff={k:m[k]-r[k] if None not in (m[k],r[k]) else None for k in old.METRICS}
                pairs.append(dict(key=key,model=m,full=r,delta=diff))
            pressure.append(dict(rate=rate,model=old.summarize(raw),full=by_rate[rate]["model"],
                                 historical_mappo=by_rate[rate]["mappo"],pairs=pairs))
            print(f"{cell.name}：{rate:.1f}× 压力评估完成",flush=True)
    if len(validation)!=len(old.MARKS)*8 or len(pressure)!=5:
        raise RuntimeError("评估合同未完成")
    out=cell/"EVALUATION.json"
    base.save(out,dict(validation=validation,pressure=pressure))
    return dict(job=job,real_steps=old.STEPS,evaluated_through_final=True,evaluation_sha=base.digest(out),
                rates=[{k:v for k,v in z.items() if k!="pairs"} for z in pressure])


def self_test(cli,cfg,rows,env_type,args,np,torch):
    from tempfile import mkdtemp
    from types import SimpleNamespace

    # 两分钟含 P→A 零时间边，验证只记录一次奖励及截断 flush。
    d=dict(reward=np.array([[2.],[4.]]),valid=np.ones((2,1,2),bool),
           done=np.array([[False],[True]]),truncated=np.zeros((2,1),bool))
    v=np.zeros((2,1,2)); boot=np.full((3,1,2),10.)
    expect=np.array([[[6.,6.]],[[4.,4.]]])
    for method in sum(LINES.values(),()):
        np.testing.assert_allclose(estimates(np,d,method,v,boot,1.,1.)[0],expect)
    _,_,_,audit=estimates(np,d,"mac_naive_iacc_event",v,boot,.99,.95)
    assert audit["window_gaps"][0]=={0:2} and audit["window_reward_sums"]==[0.,6.]
    _,_,_,audit=estimates(np,d,"mac_iaicc_event",v,boot,1.,1.)
    assert audit["window_reward_sums"]==[6.,6.]
    d["truncated"][-1,0]=True
    np.testing.assert_allclose(estimates(np,d,"mac_iaicc_event",v,boot,1.,1.)[0],expect+10.)
    d["valid"][0,0,1]=False
    assert not estimates(np,d,"acpo_full",v,boot,1.,1.)[2][0,0,1]
    assert spec("acpo_full")[:2]==spec("acpo_no_chain")[:2]
    assert spec("acpo_full")[2]==spec("acpo_no_belief")[2]
    assert old.STEPS==195*base.ROLLOUT and len(old.SEEDS)==4

    # 固定模型种子可重建；不同训练种子不会共享初始化或随机流。
    draws=[]
    for seed in old.SEEDS:
        base.set_seed(seed,np,torch)
        draws.append(torch.rand(16))
    assert all(not torch.equal(a,b) for i,a in enumerate(draws) for b in draws[i+1:])
    base.set_seed(old.SEEDS[0],np,torch)
    torch.testing.assert_close(torch.rand(16),draws[0])

    # 每组做真实 E2 前后向，保存第一次更新，恢复优化器，再走同一评估路径。
    scratch=Path(__file__).resolve().parents[2]/"scratch"
    scratch.mkdir(exist_ok=True)
    root=Path(mkdtemp(dir=scratch,prefix="acpo_mac_test_"))
    print(f"开发自测产物：{root}",flush=True)
    test=SimpleNamespace(device="cpu",output=root)
    a=dict(args,ppo_epoch=1,critic_epoch=1,actor_num_mini_batch=2,critic_num_mini_batch=2)
    for method in sum(LINES.values(),()):
        folder=root/method; folder.mkdir()
        budget=base.LANES*48
        job=dict(seed=2101,method=method,steps=budget)
        train(test,folder,job,method,cfg,rows,env_type,a,torch,np,budget=budget,length=24,stop_after=budget//2)
        assert base.read(folder/"RESUME.json")["real_steps"]==budget//2
        train(test,folder,job,method,cfg,rows,env_type,a,torch,np,budget=budget,length=24)
        assert base.read(folder/"LIVE.json")["real_steps"]==budget
        bundle=load_policy(folder,budget,job,method,torch)
        assert episode(env_type,cfg,rows[:10],123,bundle,np,torch)["metrics"]["all_requests_finished"]
        if spec(method)[1]:
            air=bundle[0][1]
            prob=torch.tensor([[[.1,.2,.7],[.7,.1,.2]]]); mask=torch.tensor([[True,False]])
            torch.testing.assert_close(prob.sum(-1),torch.ones((1,2)))
            torch.testing.assert_close(air.belief(prob,mask),air.belief(prob[:,:1],mask[:,:1]))
        print(f"{method}：E2 更新、存档、断点恢复和评估自测通过",flush=True)


def run(cli):
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if cli.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 未就绪，未启动正式训练")
    args,_,vendor=base.harl_vendor(cli.harl_dir,np,torch)
    if cli.self_test:
        cfg=base.config(cli.config,"E2")
        rows=base.trace(base.config(cli.config,"E1"),cli.train_trace)
        self_test(cli,cfg,rows,old.observed_env(gym,np,cfg)[0],args,np,torch)
        return 0
    versions=dict(torch=str(torch.__version__),numpy=np.__version__,sb3=sb3.__version__,gymnasium=gym.__version__)
    cfg,rows,bank,original=old.bank_for(cli,versions)
    bins=Counter(math.ceil(r.time_min/cfg.decision_min-1e-9) for r in rows)
    if max(bins.values())!=1:
        raise ValueError("训练轨迹不是原 E2 1.0× 单乘客分钟合同；拒绝静默漏客")
    source_path=cli.acac_source/"PROTOCOL.json"
    source=base.read(source_path)
    if (source["schema"]!="acac_e2_legal_decision_event_mappo_v1" or source["base_protocol"]!=original or
        source["harl_args"]!=old.canonical(args) or source["harl_files"]!=vendor or
        not old.same_source(Path(old.__file__),source["source_sha"])):
        raise RuntimeError("指定参考不是原 E2 ACAC Full 合同")
    refs, provenance = {}, {}
    for seed in old.SEEDS:
        ref=cli.acac_source/"cells"/f"ACAC_FULL__s{seed}"
        status=base.read(ref/"STATUS.json"); path=ref/"EVALUATION.json"
        if (status["job"]["protocol_sha"],status["job"]["method"],status["job"]["seed"],status["real_steps"],
            status["evaluated_through_final"],status["evaluation_sha"])!=(base.digest(source_path),"ACAC_FULL",seed,
            old.STEPS,True,base.digest(path)):
            raise ValueError(f"ACAC Full 参考评估核验不符：{ref}")
        refs[seed]=base.read(path); provenance[str(seed)]=status["evaluation_sha"]
    modes=LINES[cli.line]
    manifest=old.canonical(dict(schema="e2_acpo_mac_event_v1",methods=modes,seeds=old.SEEDS,steps=old.STEPS,
                 rates=old.RATES,marks=old.MARKS,config=asdict(cfg),train_trace=old.demand_sha(rows),
                 source_hashes={"entry":base.digest(Path(__file__)),"acac":source["source_sha"],
                                "environment":original["environment_sha"],"dispatch":original["dispatch_sha"],
                                "baseline_manifest":base.digest(source_path),"reference_eval":provenance},
                 ppo=args,harl=vendor,versions=versions,device=cli.device,
                 training="各格独立初始化；原 E2 物理和需求；不重训 ACAC Full；全 FP32",
                 reference="历史 MAPPO 只保留配对评估记录，不声明在本轮独立重放其四种子模型"))
    path=cli.output/"PROTOCOL.json"
    if path.exists() and base.read(path)!=manifest:
        prior = base.read(path)
        expected = old.canonical(manifest)
        expected["source_hashes"]["entry"] = cli.resume_legacy_code
        if not cli.resume_legacy_code or prior != expected:
            raise ValueError("除已明确指定的旧脚本哈希外，训练合同必须完全一致")
        base.save(cli.output/"RESUME_PATCH.json",dict(old=cli.resume_legacy_code,
                  new=manifest["source_hashes"]["entry"],fix="日志间隔键转换为 Python int"))
        manifest = prior
    if not path.exists():
        base.save(path,manifest)
    base.save(cli.output/"DEMAND_BANK.json",dict(train=[asdict(r) for r in rows],
              **{n:[asdict(r) for r in rr] for n,_,rr in bank}))
    identity=base.digest(path)
    env_type,_=old.observed_env(gym,np,cfg)
    results, failures={},{}
    print(f"{cli.line}：计划 {len(modes)*len(old.SEEDS)} 格，{len(modes)*len(old.SEEDS)*old.STEPS:,} 真实步",flush=True)
    for method in modes:
        for seed in old.SEEDS:
            key=f"{method}__s{seed}"
            cell=cli.output/"cells"/key
            job=dict(protocol_sha=identity,method=method,seed=seed,steps=old.STEPS)
            status=cell/"STATUS.json"
            try:
                jp=cell/"JOB.json"
                if jp.exists() and base.read(jp)!=job:
                    raise ValueError("训练格身份不同")
                base.save(jp,job)
                base.save(cell/"CONFIG.json",dict(job,mode=spec(method),ppo=args,source_hashes=manifest["source_hashes"]))
                if status.exists():
                    record=base.read(status)
                    if record["job"]!=job or record["real_steps"]!=old.STEPS or record["evaluation_sha"]!=base.digest(cell/"EVALUATION.json"):
                        raise ValueError("已有完成记录无效")
                else:
                    print(f"{key}：开始或续训",flush=True)
                    train(cli,cell,job,method,cfg,rows,env_type,args,torch,np)
                    record=evaluate(cli,cell,job,method,cfg,bank,env_type,refs[seed],np,torch)
                    base.save(status,record)
                results[key]=record
                print(f"{key}：训练与评估完成",flush=True)
            except (InterruptedError,KeyboardInterrupt):
                return 130
            except Exception:
                failures[key]=traceback.format_exc()
                base.save(cell/"ERROR.json",dict(job=job,error=failures[key]))
                print(failures[key],flush=True)
            base.save(cli.output/"SUMMARY.json",dict(completed=results,failures=failures))
    if len(results)==12 and not failures:
        base.save(cli.output/"RUN_COMPLETE.json",dict(line=cli.line,cells=12,real_steps=12*old.STEPS,protocol_sha=identity))
    return int(bool(failures))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("config","train-trace","harl-dir"):
        p.add_argument("--"+key,type=Path,required=True)
    for key in ("base-output","acac-source","output"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--line",choices=tuple(LINES))
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--allow-trusted-checkpoints",action="store_true")
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--resume-legacy-code", help="仅接受对应旧脚本 SHA256 的原合同，不改写旧身份")
    cli=p.parse_args()
    if cli.self_test:
        if cli.device!="cpu":
            p.error("本地开发自测显式使用 --device cpu")
        return run(cli)
    if not all((cli.line,cli.output,cli.base_output,cli.acac_source,cli.allow_trusted_checkpoints)):
        p.error("正式训练需要 --line/--output/--base-output/--acac-source/--allow-trusted-checkpoints")
    cli.output=cli.output.resolve()/cli.line
    for src in (cli.base_output.resolve(),cli.acac_source.resolve()):
        if src==cli.output or src in cli.output.parents or cli.output in src.parents:
            p.error("新输出目录不能与历史训练重叠")
    with base.lock_run(cli.output):
        return run(cli)


if __name__=="__main__":
    raise SystemExit(main())
