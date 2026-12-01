"""B8 训练前验收：逐客人时守恒与配对反事实相关性，不训练或修改权重。"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from math import isclose
from pathlib import Path
from statistics import mean

import train_corridor_acac_batch_e2 as batch
import train_corridor_acac_cf_credit_e2 as cf


base, old = batch.base, batch.old
CASES = {"stress_1p4": 2, "burst_1p0": 3}
GAMMA = .99
RNG_KEYS = (0, 1, 2, 3)
EPS_MIN = 1.


def ledger(env):
    # since 是当前阶段起点，不是原始请求时间；终态不再累加。
    return {pid: sum(p.phases.values()) + (env.now-p.since if p.state!="finished" else 0)
            for pid,p in env.passengers.items()}


def advance(lane, action, recipients):
    env = lane.env
    before = ledger(env)
    reward, done, trunc = lane.advance(action)
    after = ledger(env)
    added = {pid:n-before.get(pid,0) for pid,n in after.items()}
    if not before.keys() <= after.keys() or min(added.values(),default=0)<0:
        raise AssertionError("逐客人时账本丢失乘客或发生倒退")
    team = -sum(added.values())*env.cfg.tick_min
    if not isclose(team,reward,abs_tol=1e-7,rel_tol=0.):
        raise AssertionError(f"逐客人时之和 != 原奖励：{team} / {reward}")
    parts = {pid:-added.get(pid,0)*env.cfg.tick_min for pid in recipients}
    rest = team-sum(parts.values())
    return reward,done,trunc,parts,rest


def run_branches(torch,np,actors,norm,root,h,pid,recipients,key):
    active = []
    for action in range(3):
        ln = deepcopy(root)
        cf.check_copy(root,ln)
        ln.commit(pid,action)
        active.append(cf.Branch(0,action,ln,h.copy()))
    result = []
    for part in active:
        part.parts, part.rest = Counter(), 0.
    while active:
        while True:
            offers = [(p,p.lane.remaining[0],p.lane.observation(p.lane.remaining[0]))
                      for p in active if p.lane.remaining]
            if not offers:
                break
            for (p,req,_),a in zip(offers,cf.draw_keyed(torch,np,actors,norm,offers,0,key),strict=True):
                p.lane.commit(req,a)
        offers = [(p,None,p.lane.mid) for p in active if p.lane.view.eligible()]
        air = {id(p):a for (p,_,_),a in
               zip(offers,cf.draw_keyed(torch,np,actors,norm,offers,1,key),strict=True)}
        alive = []
        for p in active:
            r,done,trunc,parts,rest = advance(p.lane,air.get(id(p),0),recipients)
            discount = GAMMA**p.steps
            p.gain += discount*r
            p.rest += discount*rest
            for rec, value in parts.items():
                p.parts[rec] += discount*value
            p.steps += 1
            if done or trunc:
                if not isclose(p.gain,sum(p.parts.values())+p.rest,abs_tol=1e-6,rel_tol=0.):
                    raise AssertionError("贴现团队回报与分量不守恒")
                result.append(dict(action=p.action,team=p.gain,components=dict(p.parts),rest=p.rest,
                                   minutes=p.steps,completion=p.lane.env.metrics()["completion"]))
                p.lane.view.close()
            else:
                p.lane.begin_tick()
                if not p.lane.pending:
                    p.lane.commit(None,0)
                alive.append(p)
        active = alive
    return sorted(result,key=lambda x:x["action"])


def diagnose(torch,np,env_type,cfg,rows,bundle,seed,name,scenario):
    actors,norm,width,_,_ = bundle
    lane = batch.MinuteBatchLane(env_type(cfg,rows,"MAPPO"),0)
    ref = cf.Branch(0,0,lane,np.zeros((2,width),np.float32))
    desired = CASES[scenario]
    # 独立于动作和结果确定两个采样窗口；以合法批次内已有对象为接收者。
    anchor = [30+int(batch.uniform(seed,name,scenario,0)*30),
              115+int(batch.uniform(seed,name,scenario,1)*30)]
    roots = []
    while not lane.env.done:
        lane.begin_tick()
        recipients = tuple(lane.pending)
        if not recipients:
            lane.commit(None,0)
        focus = None
        if len(roots)<len(anchor) and len(recipients)==desired and lane.clock>=anchor[len(roots)]:
            focus = int(batch.uniform("b8_focus",seed,name,scenario,lane.now)*desired)
        for k,pid in enumerate(recipients):
            offer = [(ref,pid,lane.observation(pid))]
            act = cf.draw_keyed(torch,np,actors,norm,offer,0,(seed,name,scenario,"root"))[0]
            if k == focus:
                key = (seed,name,scenario,lane.now,pid)
                # 当前乘客已经编码，替换动作时不第二次更新其 GRU。
                branches = [run_branches(torch,np,actors,norm,lane,ref.h,pid,recipients,(*key,r))
                            for r in RNG_KEYS]
                roots.append(dict(tick=lane.now,position=k,focal=pid,recipients=recipients,branches=branches))
            lane.commit(pid,act)
        action = (cf.draw_keyed(torch,np,actors,norm,[(ref,None,lane.mid)],1,
                                (seed,name,scenario,"root"))[0] if lane.view.eligible() else 0)
        advance(lane,action,recipients)
        ref.steps += 1
    metrics = lane.env.metrics()
    lane.view.close()
    if len(roots)!=len(anchor):
        raise AssertionError("该回合未覆盖预定数量的双人或三人根")
    return dict(roots=roots,baseline_minutes=ref.steps,metrics=metrics)


def summarize(output, outcomes):
    data = []
    for (seed,name,scenario), result in outcomes.items():
        for root in result["roots"]:
            for pid in root["recipients"]:
                if pid==root["focal"]:
                    continue
                vectors = [[x["components"][pid] for x in roll] for roll in root["branches"]]
                # 用两条随机流筛选，再用另外两条检查；不是可用于在线执行的相关性模型。
                early = [mean(roll[a] for roll in vectors[:2]) for a in range(3)]
                late = [mean(roll[a] for roll in vectors[2:]) for a in range(3)]
                spread = lambda x:max(x)-min(x)
                data.append(dict(seed=seed,trace=name,case=scenario,tick=root["tick"],
                                 position=root["position"],focal=root["focal"],recipient=pid,
                                 screen_range=spread(early),check_range=spread(late),
                                 check_worst_rng_range=max(map(spread,vectors[2:])),
                                 screened_low=spread(early)<=EPS_MIN,
                                 confirmed_low=max(map(spread,vectors[2:]))<=EPS_MIN))
    if data:
        tmp = output/"RELEVANCE.tmp"
        with tmp.open("w",encoding="utf-8-sig",newline="") as f:
            w = csv.DictWriter(f,fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
        tmp.replace(output/"RELEVANCE.csv")
    summary = {}
    for mode in CASES:
        rows = [r for r in data if r["case"]==mode]
        low = [r for r in rows if r["screened_low"]]
        summary[mode] = dict(recipient_pairs=len(rows),screened_low=len(low),
                             confirmed_low=sum(r["confirmed_low"] for r in low),
                             false_low=sum(not r["confirmed_low"] for r in low))
    minutes = sum(a["minutes"] for e in outcomes.values() for root in e["roots"]
                  for roll in root["branches"] for a in roll)
    base.save(output/"SUMMARY.json",dict(cases=summary,conditions=len(outcomes),
              discounted_tolerance_min=EPS_MIN,branch_minutes=minutes,training_steps=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config","train-trace","harl-dir","base-output","acac-source","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--allow-trusted-checkpoints",action="store_true",required=True)
    a = parser.parse_args()
    a.output = a.output.resolve()
    for root in (a.acac_source.resolve(),a.base_output.resolve()):
        if a.output==root or root in a.output.parents or a.output in root.parents:
            parser.error("诊断目录不能与历史结果重叠")
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch
    torch.set_num_threads(1)
    versions = dict(torch=str(torch.__version__),numpy=np.__version__,
                    sb3=sb3.__version__,gymnasium=gym.__version__)
    cfg,_,bank,protocol = old.bank_for(a,versions)
    args,_,vendor = base.harl_vendor(a.harl_dir,np,torch)
    sp = a.acac_source/"PROTOCOL.json"
    src = base.read(sp)
    if (src["base_protocol"]!=protocol or src["harl_files"]!=vendor or args["gamma"]!=GAMMA
            or not old.same_source(Path(old.__file__),src["source_sha"])):
        raise ValueError("ACAC 底座、HARL 或折扣合同不一致")
    sources = batch.source_cells(a,sp)
    env_type,_ = old.observed_env(gym,np,cfg)
    with base.lock_run(a.output):
        batch.contract(a.output/"PROTOCOL.json",dict(
            script=base.digest(Path(__file__)), batch=base.digest(Path(batch.__file__)),
            cf=base.digest(Path(cf.__file__)), weights={s:sources[s]["pointer"] for s in sources},
            config=base.digest(a.config), base=base.digest(a.base_output/"PROTOCOL.json"),
            gamma=GAMMA,cases=CASES,seeds=batch.SEEDS,continuation_keys=RNG_KEYS,
            threshold=EPS_MIN,reference="E2 验证库；FIFO；双人高压和三人突发分别汇总"))
        outcomes,errors = {},{}
        with torch.inference_mode():
            for seed in batch.SEEDS:
                bundle = batch.eval_bundle(a,env_type,cfg,bank[0][2],sources[seed],
                                           None,None,0,"A0_ORIGINAL",torch)
                for name,role,rows in bank:
                    if role!="validation":
                        continue
                    for mode in CASES:
                        key = (seed,name,mode)
                        dest = a.output/"episodes"/f"s{seed}__{name}__{mode}.json"
                        try:
                            if dest.is_file():
                                row = base.read(dest)
                            else:
                                dense = (batch.pressure_trace(rows,1.4) if mode=="stress_1p4"
                                         else batch.burst_trace(rows,60,24))
                                row = diagnose(torch,np,env_type,cfg,dense,bundle,seed,name,mode)
                                base.save(dest,row)
                            outcomes[key] = row
                            print(f"{key}：已完成账本及 {len(row['roots'])} 个反事实根",flush=True)
                        except Exception as exc:
                            errors[str(key)] = repr(exc)
                            print(f"{key}：失败 {exc!r}",flush=True)
        summarize(a.output,outcomes)
        base.save(a.output/"ERRORS.json",errors)
        expected = len(batch.SEEDS)*4*len(CASES)
        print(f"B8 验收回放：{len(outcomes)}/{expected}，失败 {len(errors)}",flush=True)
        if errors or len(outcomes)!=expected:
            return 1
        base.save(a.output/"RUN_COMPLETE.json",dict(conditions=expected,training_steps=0))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
