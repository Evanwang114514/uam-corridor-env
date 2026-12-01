"""B8：反事实校准的部分人时信用降权；不改环境、原团队奖励和 PPO。"""
import argparse
from copy import deepcopy
from pathlib import Path

import diagnose_acac_b8_prd_e2 as diag

b, cf, base = diag.batch, diag.cf, diag.base
METHOD = "B8_PRD_CREDIT"
ALIAS = "B2_PREFIX_Q"
WARMUP, MIN_CHECKS, TOL, WEIGHT = 12, 32, 1., .5
original_train, original_types = b.train,b.model_types
original_bank, original_contract, original_report = b.old.bank_for,b.contract,b.write_report


def types(torch):
    Order, _ = original_types(torch)
    nn = torch.nn
    class Components(nn.Module):
        def __init__(self, dim, width):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(dim+width+8,64),nn.LeakyReLU(),
                                     nn.Linear(64,64),nn.LeakyReLU())
            self.q = nn.Linear(64,3)
            self.low = nn.Linear(64,1)
            self.register_buffer("audit",torch.zeros((2,2),dtype=torch.long))
            self.register_buffer("rounds",torch.zeros((),dtype=torch.long))
            self.register_buffer("applied",torch.zeros((),dtype=torch.long))

        def forward(self,x):
            z = self.net(x)
            return self.q(z),self.low(z).squeeze(-1)
    return Order,Components


class Collector(b.Collector):
    def collect(self,length,order_model):
        self.roots = {}
        # begin_tick 前只读环境时钟；lane.now 尚未建立，或仍是上一分钟。
        key = tuple((ln.episode,ln.env.now) for ln in self.lanes)
        self.root_after = [int(b.uniform("prd_root",self.seed,key,i)*(length//2)) for i in (0,1)]
        self.tick_no = -1
        ticks,bootstrap = super().collect(length,order_model)
        if set(self.roots)!={0,1}:
            raise RuntimeError("PRD 未覆盖双人和三人训练批次")
        Actor,_,_ = b.old.model_types(self.torch)
        with self.torch.random.fork_rng(devices=[]):
            actors = [Actor(self.norm.observation_space.shape[0],True).eval() for _ in range(2)]
        for dest,source in zip(actors,self.actors,strict=True):
            dest.load_state_dict(source.state_dict(),strict=True)
        for ln,h,event,recipients in self.roots.values():
            key = ("prd",self.seed,ln.index,ln.episode,ln.now,event.pid)
            rolls = [diag.run_branches(self.torch,self.np,actors,self.norm,ln,h,event.pid,recipients,(*key,r))
                     for r in range(2)]
            event.prd_label = (recipients,rolls)
            ln.view.close()
        return ticks,bootstrap

    def tick_values(self,lanes):
        self.tick_no += 1
        return super().tick_values(lanes)

    def draw(self,role,offers):
        events = super().draw(role,offers)
        if role!=0:
            return events
        for (ln,pid,_),e in zip(offers,events,strict=True):
            n = len(ln.pending)
            if n<2:
                continue
            # 相关性和分量 Q 只读焦点动作提交以前的历史、已揭示 OD 与位置。
            e.prd_features = {}
            for j,rec in enumerate(ln.pending):
                if rec==pid:
                    continue
                r = ln.env.passengers[rec].req
                extra = self.np.asarray([*r.origin,*r.destination,n,e.q,j,int(rec in ln.remaining)],
                                        dtype=self.np.float32)
                e.prd_features[rec] = self.np.concatenate((e.obs,e.ah_after,extra))
            key = (self.seed,ln.index,ln.episode,ln.now)
            focal = int(b.uniform("prd_focal",*key)*n)
            i = ln.index
            if i in (0,1) and i not in self.roots and n==i+2 and self.tick_no>=self.root_after[i] and e.q==focal:
                snap = deepcopy(ln)
                cf.check_copy(ln,snap)
                self.roots[i] = (snap,self.ah[i].cpu().numpy().copy(),e,tuple(ln.pending))
        return events


def prd_credit(torch,np,t,net,opt,ticks,args,scale,rng):
    # “自身”和“其余乘客”始终留在共享信用中，只修正同批次其他乘客的分量。
    events = [e for lane in ticks for minute in lane for e in minute.passengers if hasattr(e,"prd_features")]
    labels, branch_minutes = [],0
    for e in events:
        if not hasattr(e,"prd_label"):
            continue
        recipients,rolls = e.prd_label
        branch_minutes += sum(r["minutes"] for roll in rolls for r in roll)
        for rec in recipients:
            if rec!=e.pid:
                y = np.asarray([[r["components"][rec] for r in roll] for roll in rolls],np.float32)
                labels.append((e.prd_features[rec],len(recipients)-2,y))
    if len(labels)!=3:
        raise AssertionError("每轮应获得双人及三人共三个非自身分量")
    x = t(np.stack([r[0] for r in labels]))
    q_target = t(np.stack([r[2][0] for r in labels])/scale)
    cls = t(np.asarray([np.ptp(r[2][0])<=TOL for r in labels],np.float32))
    used = 0
    with torch.no_grad():
        q,logit = net(x)
        q_error = float((q-q_target).abs().mean()*scale)
        prior = net.audit.tolist()
        armed = [int(net.rounds)>=WARMUP and n>=MIN_CHECKS and 10*bad<=n for n,bad in prior]
        for i,(_,group,ys) in enumerate(labels):
            if float(logit[i].sigmoid())>=.8 and float((q[i].max()-q[i].min())*scale)<=TOL:
                net.audit[group,0]+=1
                net.audit[group,1]+=int(np.ptp(ys[1])>TOL)
        items = [(e,f) for e in events if armed[len(e.prd_features)-1] for f in e.prd_features.values()]
        for i in range(0,len(items),512):
            group = items[i:i+512]
            value,logit = net(t(np.stack([f for _,f in group])))
            q = value.cpu().numpy()*scale
            eligible = (logit.sigmoid()>=.8).cpu().numpy() & (np.ptp(q,axis=1)<=TOL)
            for j,(e,_) in enumerate(group):
                if eligible[j]:
                    # 用旧策略概率对分量动作 Q 做中心化；全权重为 1 时不改变 B0 信用。
                    prob = e.prd_policy
                    e.adv += (WEIGHT-1.)*float(q[j,e.action]-np.dot(prob,q[j]))
                    used += 1
        net.applied.add_(used)
    for _ in range(args["critic_epoch"]):
        p,z = net(x)
        loss = (torch.nn.functional.smooth_l1_loss(p,q_target)
                + torch.nn.functional.binary_cross_entropy_with_logits(z,cls))
        b.old.optimize(torch,opt,net,args["value_loss_coef"]*loss,args)
    net.rounds.add_(1)
    return dict(prd_applied_components=used,prd_applied_total=int(net.applied),
                prd_holdout_checks=net.audit.tolist(),prd_pre_mae=q_error,prd_branch_minutes=branch_minutes,
                prd_audit_labels=[dict(group=g,fit=y[0].tolist(),check=y[1].tolist()) for _,g,y in labels])


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--b5-output",type=Path,required=True)
    pre.add_argument("--historical-credit",type=Path,required=True)
    extra,argv = pre.parse_known_args()
    parent = extra.b5_output.resolve()
    p = parent/"PROTOCOL.json"
    meta = base.read(p)
    done = base.read(parent/"RUN_COMPLETE.json")
    if (done["cells"],done["failures"],done["protocol_sha"])!=(4,0,base.digest(p)):
        raise ValueError("B5 未完整完成或完成标记不匹配")
    for s in b.SEEDS:
        cell = parent/"cells"/f"B5_HAPPO_CREDIT__s{s}"
        status = base.read(cell/"STATUS.json")
        if (status["job"]["protocol_sha"]!=done["protocol_sha"] or status["real_steps"]!=b.STEPS
                or status["evaluation_sha"]!=base.digest(cell/"EVALUATION.json")):
            raise ValueError("B5 单格未完整通过")
    hist = extra.historical_credit.resolve()
    hp = hist/"PROTOCOL.json"
    old = base.read(hp)
    refs = base.read(hist/"SUMMARY.json")["methods"].get("B0_SHARED",{})
    reference_sha = base.digest(hp)
    if (set(refs)!=set(map(str,b.SEEDS)) or any(r["real_steps"]!=b.STEPS
            or r["job"]["protocol_sha"]!=reference_sha
            or len(r["rates"])!=len(b.RATES) or "burst_1x" not in r
            for r in refs.values())):
        raise ValueError("缺少完整配对 B0")
    reference_keys = ("train_burst","eval_contract","source_protocol_sha","references",
                      "ppo","credit_precision","marks","steps","rates","seeds")

    def bank(cli,versions):
        cfg,rows,heldout,protocol = original_bank(cli,versions)
        here = cli.output.resolve()
        for reference in (hist,parent):
            if here==reference or reference in here.parents or here in reference.parents:
                raise ValueError("不得覆盖历史 B0 或 B5 目录")
        if (b.old.demand_sha(b.burst_trace(rows,cli.burst_pairs,cli.burst_triples))!=meta["train_burst"]
                or protocol["bank"]!=meta["eval_contract"]):
            raise ValueError("B8 与 B5 的训练或评估轨迹不同")
        return cfg,rows,heldout,protocol

    def contract(path,m):
        if path.name=="PROTOCOL.json" and "common" in m:
            # 启动前检查对照，避免跑完第一格才发现历史合同不匹配。
            if any(old.get(k)!=b.old.canonical(m.get(k)) for k in reference_keys):
                raise ValueError("历史 B0 与 B8 合同不匹配")
            m = dict(m,prd=dict(script=base.digest(Path(__file__)),diagnostic=base.digest(Path(diag.__file__)),
                                parent=base.digest(p),b0_protocol=reference_sha,warmup=WARMUP,min_checks=MIN_CHECKS,
                                low_threshold=TOL,component_weight=WEIGHT,probability_threshold=.8,
                                calibration="双人/三人分别累计；用更新前预测与独立随机流校准",
                                advantage="B0 加分量反事实 Q 差修正；不是逐客 Macro-GAE 复现"))
        return original_contract(path,m)

    def report(cli,baseline,data,errors):
        original_report(cli,baseline,dict(data,B0_SHARED=refs),errors)

    def train(cli,cell,job,method,*args):
        import torch
        original_train(cli,cell,job,ALIAS,*args)
        pointer = base.read(cell/"checkpoints"/f"{b.STEPS:09d}.json")
        model,_ = b.old.checked_pointer(cell,pointer,b.STEPS)
        state = torch.load(model,map_location="cpu",weights_only=False)["models"]["prefix_q"]
        base.save(cell/"PRD_GATE.json",dict(applied=int(state["applied"]),holdout=state["audit"].tolist()))
        if int(state["applied"])==0:
            raise RuntimeError("B8 未实际启用降权；不把共享信用结果冒充 B8")

    original_draw = Collector.draw
    def draw(self,role,offers):
        events = original_draw(self,role,offers)
        if role==0:
            for e in events:
                if hasattr(e,"prd_features"):
                    e.prd_policy = self.actors[0].head(self.t(e.ah_after)[None]).softmax(-1)[0].cpu().numpy()
        return events

    Collector.draw = draw
    b.CREDIT,b.TRAIN = (METHOD,),(METHOD,)
    b.Collector,b.model_types,b.prefix_credit,b.train = Collector,types,prd_credit,train
    b.old.bank_for,b.contract,b.write_report = bank,contract,report
    return b.main(["--line","credit",*argv])


if __name__=="__main__":
    raise SystemExit(main())
