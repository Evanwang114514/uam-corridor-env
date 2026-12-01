"""E2 的三个文献启发方法；沿用原物理、批次、PPO、评估和断点合同。"""
from collections import Counter
from copy import deepcopy
import argparse
import hashlib
from pathlib import Path

import train_corridor_acac_batch_e2 as b
import train_corridor_acac_cf_credit_e2 as cf


A5, A6, B5 = "A5_HAPPO_ORDER", "A6_PMAT_AGPS", "B5_HAPPO_CREDIT"
ORIGINAL = {n: getattr(b, n) for n in (
    "train", "Collector", "model_types", "eval_bundle", "replay", "choose_order",
    "contract", "write_report")}
OLD_BANK = b.old.bank_for
WARMUP = 12


def models(torch, method):
    nn = torch.nn
    Order, Prefix = ORIGINAL["model_types"](torch)

    class ContextOrder(Order):
        def __init__(self, dim):
            super().__init__(dim)
            self.context = nn.TransformerEncoderLayer(
                64, 4, 128, dropout=0., batch_first=True)

        def scores(self, obs, valid=None):
            single = obs.ndim == 2
            x = obs[None] if single else obs
            x = self.context(self.encoder(x), src_key_padding_mask=None if valid is None else ~valid)
            scores = self.score(x).squeeze(-1)
            return scores[0] if single else scores

    class OrderQ(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(2*dim+130, 64), nn.LeakyReLU(),
                                     nn.Linear(64, 64), nn.LeakyReLU(), nn.Linear(64, 3))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
            self.register_buffer("audits", torch.zeros(3, dtype=torch.long))
            self.register_buffer("enabled", torch.zeros((), dtype=torch.bool))

        def forward(self, x):
            return self.net(x)

    class PrefixChain(Prefix):
        def __init__(self, dim, width):
            super().__init__(dim, width)
            self.root = nn.Linear(dim+2*width, 1)
            nn.init.zeros_(self.root.weight)
            nn.init.zeros_(self.root.bias)
            self.register_buffer("rounds", torch.zeros((), dtype=torch.long))

        def chain(self, anchor, obs, actions):
            return torch.cat((self.root(anchor), self(anchor, obs, actions)), dim=1)

    return (ContextOrder if method == A6 else OrderQ if method == A5 else Order), PrefixChain


def candidates(torch, np, t, actor, hidden, lane, obs):
    # 候选都从同一份真实策略隐状态出发；只把被选中的候选交给正式采样器。
    n = len(obs)
    p, a = (t(x).reshape(1, -1).expand(n, -1) for x in hidden)
    x = t(obs)
    h = actor.history.one(x, x.new_full((n,), lane.clock),
                          torch.ones(n, dtype=torch.bool, device=x.device), p.clone())
    prefix = x.new_tensor([len(lane.pending)-n, n]).expand(n, -1)
    features = torch.cat((x, x.mean(0).expand_as(x), p, a, prefix), -1)
    return features, actor.head(h).softmax(-1), h


def pl_choice(torch, model, lane, t, obs_for, method, seed, static):
    if not hasattr(model, "context"):
        return ORIGINAL["choose_order"](torch, model, lane, t, obs_for, method, seed, static)
    if len(lane.remaining) == 1:
        return lane.remaining[0], None
    obs, scores = static
    ids = tuple(lane.pending)
    valid = tuple(pid in lane.remaining for pid in ids)
    lp = scores.masked_fill(~t(valid), -torch.inf).log_softmax(-1)
    if getattr(model,"deterministic_order",False):
        return ids[int(lp.argmax())], None
    u = b.uniform("order", seed, lane.index, lane.episode, lane.now, len(ids)-sum(valid))
    i = min(len(ids)-1, int(lp.exp().cumsum(0).cpu().numpy().searchsorted(u, side="right")))
    if not valid[i]:
        i = max(j for j, good in enumerate(valid) if good)
    choice = b.Choice(ids, obs, i, float(lp[i]))
    choice.available = valid
    return ids[i], choice


def finish_branches(torch, np, actors, norm, branches, key):
    # 复用 B3 的身份绑定采样；未固定的动作始终按该分支的最新状态重新采样。
    active = list(branches)
    while active:
        while True:
            ps = [(p, p.lane.remaining[0], p.lane.observation(p.lane.remaining[0]))
                  for p in active if p.lane.remaining]
            if not ps:
                break
            for (p, pid, _), a in zip(ps, cf.draw_keyed(torch,np,actors,norm,ps,0,key), strict=True):
                p.lane.commit(pid, a)
        air = [(p, None, p.lane.mid) for p in active if p.lane.view.eligible()]
        acts = {id(p): a for (p, _, _), a in
                zip(air, cf.draw_keyed(torch,np,actors,norm,air,1,key), strict=True)}
        alive = []
        for p in active:
            reward, done, trunc = p.lane.advance(acts.get(id(p), 0))
            p.gain += .99**p.steps * reward
            p.steps += 1
            if done or trunc:
                p.terminal, p.truncated = done, trunc
                p.lane.view.close()
            else:
                p.lane.begin_tick()
                if not p.lane.pending:
                    p.lane.commit(None, 0)
                alive.append(p)
        active = alive


def make_branch(lane, hidden, pid, a):
    copied = deepcopy(lane)
    cf.check_copy(lane, copied)
    copied.commit(pid, a)
    return cf.Branch(0, a, copied, hidden.copy())


def order_labels(torch, np, actors, norm, lane, h, key):
    obs = norm.normalize_obs(np.stack([lane.observation(pid) for pid in lane.remaining]))
    feats, probs, encoded = candidates(torch, np, torch.as_tensor, actors[0], h, lane, obs)
    leaves = []
    for i, pid in enumerate(lane.remaining):
        h2 = h.copy()
        h2[0] = encoded[i].numpy()
        leaves.extend(make_branch(lane,h2,pid,a) for a in range(3))
    finish_branches(torch,np,actors,norm,leaves,key)
    return dict(x=feats.numpy(), prob=probs.numpy(),
                y=np.array([p.gain for p in leaves], np.float32).reshape(-1,3),
                label_detail=dict(candidates=list(lane.remaining), action_prob=probs.tolist(),
                                  discounted_returns=[p.gain for p in leaves]),
                minutes=sum(p.steps for p in leaves), n=len(leaves),
                truncated=sum(p.truncated for p in leaves))


def prefix_labels(torch, np, actors, norm, lane, h, anchor, key):
    # 枚举当前双/三人分钟，跨分钟只采样共享随机流的真实续程。
    leaves = []
    def tree(ln, hidden, observations, actions):
        if not ln.remaining:
            leaf = cf.Branch(0, actions[-1], ln, hidden.copy())
            leaves.append(leaf)
            return observations, actions, leaf
        pid = ln.remaining[0]
        obs = norm.normalize_obs(ln.observation(pid)[None])
        actor = actors[0]
        h2 = hidden.copy()
        enc = actor.history.one(torch.as_tensor(obs), torch.tensor([ln.clock],dtype=torch.float32),
                                torch.tensor([True]), torch.from_numpy(hidden[0:1]))
        h2[0] = enc[0].numpy()
        probs = actor.head(enc).softmax(-1)[0].numpy()
        children = []
        for a in range(3):
            nxt = make_branch(ln,h2,pid,a)
            children.append(tree(nxt.lane,h2,(*observations,obs[0]),(*actions,a)))
        return observations, actions, (probs,children)

    root = tree(lane,h,(),())
    finish_branches(torch,np,actors,norm,leaves,key)
    records = []
    def value(node):
        observations, actions, children = node
        if isinstance(children, cf.Branch):
            y = children.gain
        else:
            probs, sons = children
            if not np.isclose(probs.sum(), 1., atol=1e-6):
                raise AssertionError("分支策略概率不归一")
            y = float(np.dot(probs, [value(s) for s in sons]))
        records.append((anchor, observations, actions, y))
        return y
    value(root)
    if len(leaves) != 3**len(lane.pending):
        raise AssertionError("完整动作组合枚举有缺项")
    return dict(records=records, label_detail=dict(
        prefix_returns=[dict(actions=list(a), value=y) for _,_,a,y in records]),
                minutes=sum(p.steps for p in leaves), n=len(leaves),
                truncated=sum(p.truncated for p in leaves))


class Collector(ORIGINAL["Collector"]):
    def __init__(self, *args):
        super().__init__(*args)
        if self.method == "B2_PREFIX_Q":
            self.method = B5

    def collect(self, length, order_model):
        np, torch = self.np, self.torch
        ticks = [[] for _ in self.lanes]
        roots = {}
        # 在 rollout 开始时固定抽样键，避免依赖分钟记录的内部字段。
        origins = {ln.index: (ln.env.now, ln.clock, ln.episode) for ln in self.lanes}
        for j in range(length):
            for lane in self.lanes:
                lane.begin_tick()
            v, anchors = self.tick_values(self.lanes)
            ah, ch = self.ah.cpu().numpy().copy(), self.ch.cpu().numpy().copy()
            record = [b.Minute(ln.index, ln.clock, ln.now, ah[i], ch[i], [],
                               value=float(v[i]), anchor=anchors[i])
                      for i, ln in enumerate(self.lanes)]
            static = {}
            for ln, mt in zip(self.lanes, record, strict=True):
                i = ln.index
                if self.method == A6 and len(ln.pending) > 1:
                    arr = self.observations(ln, ln.pending)
                    static[i] = (arr, order_model.scores(self.t(arr)))
                    mt.order_choices = []
                    mt.order_value = float(order_model.set_value(self.t(arr)[None],
                                           self.t(np.ones((1,len(arr)), bool)))[0])
                if not ln.pending:
                    ln.commit(None, 0)
            while True:
                offers = []
                for ln, mt in zip(self.lanes, record, strict=True):
                    if not ln.remaining:
                        continue
                    i, pid = ln.index, ln.remaining[0]
                    size, depth = len(ln.pending), len(ln.pending)-len(ln.remaining)
                    origin = origins[i]
                    lo = int(b.uniform("literature_root",self.seed,i,origin)*max(1,length-700))
                    wanted = int(b.uniform("literature_depth",self.seed,origin) < .5) if i == 1 and self.method == A5 else 0
                    # 每个 rollout 至多一双人根、一三人根；不按标签或实际收益挑样本。
                    if (self.method in (A5,B5) and i in (0,1) and i not in roots and j >= lo
                            and size == 2+i and depth == wanted):
                        clone = deepcopy(ln)
                        cf.check_copy(ln, clone)
                        roots[i] = (mt, clone, self.ah[i].cpu().numpy().copy())
                    if self.method == A5 and len(ln.remaining)>1 and bool(order_model.enabled):
                        obs = self.observations(ln,ln.remaining)
                        f, p, _ = candidates(torch,np,self.t,self.actors[0],self.ah[i],ln,obs)
                        pid = ln.remaining[int((order_model(f)*p).sum(-1).argmax())]
                    if i in static:
                        pid, choice = pl_choice(torch,order_model,ln,self.t,None,A6,self.seed,static[i])
                        if choice is not None:
                            mt.order_choices.append(choice)
                    offers.append((ln,pid,ln.observation(pid)))
                if not offers:
                    break
                for (ln,pid,_), ev in zip(offers,self.draw(0,offers),strict=True):
                    record[ln.index].passengers.append(ev)
                    ln.commit(pid,ev.action)
            offers = [(ln,None,ln.mid) for ln in self.lanes if ln.view.eligible()]
            for (ln,_,_), ev in zip(offers,self.draw(1,offers),strict=True):
                record[ln.index].aircraft = ev
            for ln,mt in zip(self.lanes,record,strict=True):
                mt.reward, mt.terminal, mt.trunc = ln.advance(mt.aircraft.action if mt.aircraft else 0)
                ticks[ln.index].append(mt)
                if mt.terminal or mt.trunc:
                    ln.reset()
                    self.ah[ln.index] = self.ch[ln.index] = 0
        if self.method in (A5,B5):
            import cloudpickle
            if set(roots) != {0,1}:
                raise RuntimeError("没有采齐双人和三人反事实批次")
            Actor, _, _ = b.old.model_types(torch)
            # 构造分支 CPU 模型不能消耗实际训练的动作采样随机流。
            with torch.random.fork_rng(devices=[]):
                actors = [Actor(self.norm.observation_space.shape[0],True).eval() for _ in range(2)]
            for dst, src in zip(actors,self.actors,strict=True):
                dst.load_state_dict(src.state_dict(),strict=True)
            for mt, lane, hidden in roots.values():
                key = (self.seed,lane.index,lane.episode,lane.now)
                snapshot = hashlib.sha256(cloudpickle.dumps((lane,hidden))).hexdigest()
                if self.method == A5:
                    mt.literature = order_labels(torch,np,actors,self.norm,lane,hidden,key)
                else:
                    mt.literature = prefix_labels(torch,np,actors,self.norm,lane,hidden,mt.anchor,key)
                mt.literature["label_detail"].update(
                    rng_key=list(key), snapshot_sha=snapshot, passenger_count=len(lane.pending),
                    branch_minutes=mt.literature["minutes"], branches=mt.literature["n"])
                lane.view.close()
        return ticks, self.tick_values(self.lanes)[0]


def label_stats(labels):
    if len(labels) != 2:
        raise RuntimeError("必须有两个预定反事实根")
    return dict(cf_branch_minutes=sum(x["minutes"] for x in labels),
                cf_branches=sum(x["n"] for x in labels),
                cf_truncated=sum(int(x["truncated"]) for x in labels),
                cf_label_audit=[x["label_detail"] for x in labels])


def order_update(torch,np,t,net,opt,ticks,vn,vc,args,audit):
    if hasattr(net, "enabled"):
        labels = [m.literature for lane in ticks for m in lane if hasattr(m,"literature")]
        stats = label_stats(labels)
        # 更新前对新根作候选比较；不把同一批先用于拟合再报告命中。
        scale = max(1., float(vn.denormalize(np.ones((1,1),np.float32))[0,0]
                              -vn.denormalize(np.zeros((1,1),np.float32))[0,0]))
        center = float(vn.denormalize(np.zeros((1,1),np.float32))[0,0])
        hits = total = 0
        with torch.no_grad():
            for x in labels:
                pred = (net(t(x["x"])).cpu().numpy()*scale+center)
                q = (x["y"]*x["prob"]).sum(-1)
                p = (pred*x["prob"]).sum(-1)
                for i in range(len(p)):
                    for j in range(i):
                        if abs(q[i]-q[j]) > 1e-5:
                            hits += int((q[i]-q[j])*(p[i]-p[j]) > 0)
                            total += 1
            net.audits.add_(t([1,hits,total]))
            rounds, matched, pairs = net.audits.tolist()
            if rounds >= WARMUP and pairs >= 16 and 2*matched > pairs:
                net.enabled.fill_(True)
        x = t(np.concatenate([r["x"] for r in labels]))
        y = t((np.concatenate([r["y"] for r in labels])-center)/scale)
        mse = float((net(x).detach()-y).square().mean())
        for _ in range(args["critic_epoch"]):
            loss = torch.nn.functional.smooth_l1_loss(net(x),y)
            b.old.optimize(torch,opt,net,args["value_loss_coef"]*loss,args)
        return dict(stats, order_q_pre_mse=mse, order_q_pairs=total, order_q_hits=hits,
                    order_q_gate=bool(net.enabled), order_q_cumulative_pairs=pairs,
                    order_q_cumulative_hits=matched)

    group = [m for lane in ticks for m in lane if m.order_choices]
    if not group:
        raise RuntimeError("零合法排列样本")
    values = np.array([m.order_value for m in group], np.float32)
    target = np.array([m.target for m in group], np.float32)
    adv = target-vn.denormalize(values[:,None]).ravel()
    adv = (adv-adv.mean())/(adv.std()+1e-5)
    metrics = b.Metrics()

    def rebuild(items):
        obs, mask = b.pad_sets(np,[m.order_choices[0].obs for m in items])
        scores = net.scores(t(obs),t(mask))
        choices = [c for m in items for c in m.order_choices]
        row = np.repeat(np.arange(len(items)),[len(m.order_choices) for m in items])
        available = np.zeros((len(choices),mask.shape[1]),bool)
        for i,c in enumerate(choices):
            available[i,:len(c.available)] = c.available
        dist = torch.distributions.Categorical(logits=scores[t(row)].masked_fill(~t(available),-torch.inf))
        lp = dist.log_prob(t(np.array([c.picked for c in choices],np.int64)))
        diff = lp-t(np.array([c.logp for c in choices],np.float32))
        joint = lp.new_zeros(len(items)).index_add(0,t(row),diff)
        return joint, lp.new_zeros(len(items)).index_add(0,t(row),dist.entropy())

    # 原完整候选集重编码；剩余候选掩码只作用在评分之后。
    with torch.no_grad():
        error = max(float(rebuild(group[i:i+128])[0].abs().max()) for i in range(0,len(group),128))
        if audit:
            o = t(group[0].order_choices[0].obs)
            other = o.clone()
            other[1,0] += 1.
            response = float((net.scores(o)[0]-net.scores(other)[0]).abs())
            if not response > 1e-7:
                raise AssertionError("PMAT 候选上下文变化未影响首个候选评分")
            metrics.add(order_context_response=response)
    if error > 3e-4:
        raise AssertionError(f"整排列旧 log-prob 重建误差：{error}")
    metrics.add(order_logp_max_error=error)
    for ix in b.batches(np,len(group),args["ppo_epoch"],args["actor_num_mini_batch"]):
        ratio, ent = rebuild([group[i] for i in ix])
        b.update_policy(torch,net,opt,ratio,t(adv[ix]),ent,args,metrics,"order")
    for ix in b.batches(np,len(group),args["critic_epoch"],args["critic_num_mini_batch"]):
        obs, mask = b.pad_sets(np,[group[i].order_choices[0].obs for i in ix])
        val = net.set_value(t(obs),t(mask))[:,None]
        loss = vc.cal_value_loss(val,t(values[ix])[:,None],t(target[ix])[:,None],vn)
        b.old.optimize(torch,opt,net,args["value_loss_coef"]*loss,args)
        metrics.add(order_value_loss=float(loss.detach()))
    return dict(order_minutes=len(group),**metrics.report())


def prefix_credit(torch,np,t,net,opt,ticks,args,scale,rng):
    labels = [m.literature for lane in ticks for m in lane if hasattr(m,"literature")]
    stats = label_stats(labels)
    count = 0
    if int(net.rounds) >= WARMUP:
        group = [m for lane in ticks for m in lane if len(m.passengers)>1]
        with torch.no_grad():
            for j in range(0,len(group),256):
                items = group[j:j+256]
                anchor,obs,action,_ = b.prefix_arrays(np,items)
                q = net.chain(t(anchor),t(obs),t(action)).cpu().numpy()*scale
                for row,m in zip(q,items,strict=True):
                    credit = np.diff(row[:len(m.passengers)+1])
                    if not np.isclose(credit.sum(),row[len(m.passengers)]-row[0],atol=2e-4):
                        raise AssertionError("前缀价值链不守恒")
                    for ev,a in zip(m.passengers,credit,strict=True):
                        ev.adv = float(a)
                        count += 1
    records = [r for x in labels for r in x["records"]]
    anchor, obs, act, target, depth = [], [], [], [], []
    dim = next(len(o[0]) for _,o,_,_ in records if o)
    for a,o,p,y in records:
        x = np.zeros((3,dim),np.float32)
        z = np.zeros(3,np.int64)
        if o:
            x[:len(o)],z[:len(o)] = o,p
        anchor.append(a); obs.append(x); act.append(z); depth.append(len(o)); target.append(y/scale)
    a,x,z,k,y = (t(np.asarray(v,dtype=d)) for v,d in zip(
        (anchor,obs,act,depth,target),(np.float32,np.float32,np.int64,np.int64,np.float32),strict=True))
    pred = lambda: net.chain(a,x,z).gather(1,k[:,None]).squeeze(1)
    mse = float((pred().detach()-y).square().mean())
    for _ in range(args["critic_epoch"]):
        loss = torch.nn.functional.smooth_l1_loss(pred(),y)
        b.old.optimize(torch,opt,net,args["value_loss_coef"]*loss,args)
    net.rounds.add_(1)
    return dict(stats,prefix_cf_nodes=len(records),prefix_pre_mse=mse,prefix_cf_atoms_used=count)


def replay(env_type,cfg,rows,seed,method,bundle,np,torch):
    if method != A5:
        if method != A6:
            return ORIGINAL["replay"](env_type,cfg,rows,seed,method,bundle,np,torch)
        call = ORIGINAL["replay"]
        main = call(env_type,cfg,rows,seed,"A3_STATIC",bundle,np,torch)
        net = bundle[3]
        net.deterministic_order = True
        try:
            main["deterministic_order"] = call(env_type,cfg,rows,seed,"A3_STATIC",bundle,np,torch)
        finally:
            net.deterministic_order = False
        return main
    actors,norm,width,net,_ = bundle
    b.base.set_seed(seed,np,torch)
    lane = b.MinuteBatchLane(env_type(cfg,rows,"MAPPO"),0)
    h = [torch.zeros((1,width)) for _ in range(2)]
    t = torch.as_tensor
    audit = Counter()

    def act(role,x,valid):
        minute = lane.env.now//lane.env._ticks(cfg.decision_min)+1
        h[role] = actors[role].history.one(t(norm.normalize_obs(x[None])),t([minute]),t([valid]),h[role])
        return int(torch.distributions.Categorical(logits=actors[role].head(h[role])).sample())

    try:
        with torch.no_grad():
            while not lane.env.done:
                lane.begin_tick()
                audit["multi_passenger_minutes"] += int(len(lane.pending)>1)
                audit["three_plus_passenger_minutes"] += int(len(lane.pending)>2)
                if not lane.pending:
                    lane.commit(None,act(0,lane.observation(),False))
                while lane.remaining:
                    pid = lane.remaining[0]
                    if len(lane.remaining)>1 and bool(net.enabled):
                        obs = norm.normalize_obs(np.stack([lane.observation(p) for p in lane.remaining]))
                        f,p,_ = candidates(torch,np,t,actors[0],h,lane,obs)
                        pid = lane.remaining[int((net(f)*p).sum(-1).argmax())]
                        if len(lane.remaining)==len(lane.pending):
                            audit["first_passenger_changed_minutes"] += int(pid!=lane.pending[0])
                    lane.commit(pid,act(0,lane.observation(pid),True))
                    audit["passenger_events"] += 1
                lane.advance(act(1,lane.mid,lane.view.eligible()))
                audit["physical_minutes"] += 1
        return dict(metrics=lane.env.metrics(),control=dict(lane.view.stat),audit=dict(audit),
                    order_q_enabled=bool(net.enabled))
    finally:
        lane.view.close()


def select_models(func, method_index):
    # 只在这个新进程内替换模型工厂；历史文件与正式产物均只读。
    def wrapper(*args):
        method = args[method_index]
        prior = b.model_types
        b.model_types = lambda torch: models(torch,method)
        try:
            return func(*args)
        finally:
            b.model_types = prior
    return wrapper


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--historical-order",type=Path,required=True)
    p.add_argument("--historical-credit",type=Path)
    opts, argv = p.parse_known_args()
    history = opts.historical_order.resolve()
    old = b.base.read(history/"PROTOCOL.json")
    if (old["line"], old["burst_pairs"], old["burst_triples"]) != ("order",60,24):
        raise ValueError("不是冻结的原排序训练合同")
    inputs = dict(history_order=b.base.digest(history/"PROTOCOL.json"), source=b.base.digest(Path(__file__)),
                  cf_source=b.base.digest(Path(cf.__file__)), warmup=WARMUP,
                  precision="全 FP32，关闭 TF32；不放宽旧概率阈值",
                  branches="每 rollout 一双一三；B5 枚举当分钟并使用条件概率，跨分钟共享随机键",
                  a5_continuation="分支后续使用 FIFO 与冻结演员，不把标签称为最优剩余排列价值")

    def bank(cli, versions):
        cfg, rows, heldout, protocol = OLD_BANK(cli,versions)
        if cli.burst_pairs != 60 or cli.burst_triples != 24:
            raise ValueError("禁止改变突发合同")
        if b.old.demand_sha(b.burst_trace(rows,60,24)) != old["train_burst"]:
            raise ValueError("突发训练需求与正式历史不符")
        if protocol["bank"] != old["eval_contract"]:
            raise ValueError("回放库与历史不一致")
        here = cli.output.resolve()
        for ref in (history, opts.historical_credit):
            if ref is not None:
                ref = ref.resolve()
                if here==ref or ref in here.parents or here in ref.parents:
                    raise ValueError("新产物与历史结果目录重叠")
        return cfg,rows,heldout,protocol

    def contract(path, manifest):
        if path.name=="PROTOCOL.json" and isinstance(manifest,dict) and "common" in manifest:
            manifest = dict(manifest,literature=inputs)
        return ORIGINAL["contract"](path,manifest)

    def report(cli,baseline,data,errors):
        shown = dict(data)
        if cli.line=="credit" and opts.historical_credit is not None:
            root = opts.historical_credit
            if (root/"SUMMARY.json").is_file():
                h = b.base.read(root/"PROTOCOL.json")
                current = b.base.read(cli.output/"PROTOCOL.json")
                keys = ("train_burst","eval_contract","source_protocol_sha","references","ppo","credit_precision","marks","steps","rates","seeds")
                if h["line"]!="credit" or any(h.get(k)!=current.get(k) for k in keys):
                    raise ValueError("B0 历史合约与新版信用线不匹配")
                ref = b.base.read(root/"SUMMARY.json")["methods"].get("B0_SHARED",{})
                sha = b.base.digest(root/"PROTOCOL.json")
                shown["B0_SHARED"] = {s:r for s,r in ref.items() if
                    r.get("job",{}).get("protocol_sha")==sha and r.get("real_steps")==b.STEPS
                    and len(r.get("rates",[]))==5 and "burst_1x" in r}
        ORIGINAL["write_report"](cli,baseline,shown,errors)

    def train(*args):
        import torch
        b.credit_precision(torch)
        select_models(ORIGINAL["train"],3)(*args)
        _,cell,_,method=args[:4]
        if method==A5:
            ptr = b.base.read(cell/"checkpoints"/f"{b.STEPS:09d}.json")
            model,_ = b.old.checked_pointer(cell,ptr,b.STEPS)
            state = torch.load(model,map_location="cpu",weights_only=False)
            if not bool(state["models"]["order"]["enabled"]):
                raise RuntimeError("A5 未通过新分支候选排序门槛；不将 FIFO 冒充 A5 结果")

    b.ORDER = ("A0_ORIGINAL",A5,A6)
    b.CREDIT = (B5,)
    b.TRAIN = (A5,A6,B5)
    b.Collector, b.choose_order = Collector, pl_choice
    b.order_update, b.prefix_credit, b.replay = order_update, prefix_credit, replay
    b.train, b.eval_bundle = train, select_models(ORIGINAL["eval_bundle"],8)
    b.contract, b.write_report, b.old.bank_for = contract, report, bank
    # 原训练器只有 B2 才启用前缀头；用同一内部别名，不改变落盘的方法身份。
    def internal_train(cli,cell,job,method,*tail):
        if method != B5:
            return train(cli,cell,job,method,*tail)
        return train(cli,cell,job,"B2_PREFIX_Q",*tail)
    b.train = internal_train
    return b.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
