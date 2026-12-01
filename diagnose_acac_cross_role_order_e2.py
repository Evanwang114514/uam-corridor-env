"""逐架 ACAC 固定 1.4×：只在一个共同决策分钟反转角色顺序的零训练诊断。"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
from hashlib import blake2b
import math
from pathlib import Path
from statistics import mean
import traceback

import replay_corridor_density_wave_e2 as replay
import train_corridor_per_aircraft_e2 as per


BASE = replay.base
METHOD = "ACAC_FULL_PER_AIRCRAFT"
TRACES = ("final_8301", "final_8302")
PREFIX_RNG = 123
BRANCH_RNGS = (127, 129, 131)
START_MINUTE = 90


def clock(lane):
    e = lane.view.env
    return e.now // e._ticks(e.cfg.decision_min) + 1


def uniform(rng, tick, role, ident):
    key = repr((rng, tick, role, ident)).encode()
    n = int.from_bytes(blake2b(key, digest_size=8).digest(), "little")
    return (n >> 11) / (1 << 53)


def eligible(lane):
    e = lane.view.env
    pending = [p for p in e.passengers.values() if p.state == "route"]
    if not pending or e.now * e.cfg.tick_min < START_MINUTE:
        return False
    # 去掉可能在本分钟的同一物理时刻直接进入载客队列的接驳。
    if any(e._drive(p.req.origin, e.cfg.stations[s].xy, e.cfg.access_kmh) <= 0
           for s in e.dep for p in pending):
        return False
    if e._events and e._events[0][0] <= e.now:
        return False
    return any(sum(bool(e.queue[s]) and e._can_return(a, s) for s in e.dep) >= 2 for a in e._return_planes())


def snapshot(lane, h):
    v = lane.view
    return deepcopy((v.env, v.history, v.stat, v.route_index)), [z.clone() for z in h]


def restore(factory, rows, frozen):
    lane = factory(rows)
    v = lane.view
    (v.env, v.history, v.stat, v.route_index), hidden = frozen
    v.env, v.history, v.stat, v.route_index = deepcopy((v.env, v.history, v.stat, v.route_index))
    v.phase = 0
    lane.plane = None
    return lane, [x.clone() for x in hidden]


def minute(lane, hidden, model, torch, rng=None, aircraft_first=False):
    _, norm, actors, _ = model
    v, e = lane.view, lane.view.env
    tick = e.now
    first, second = {}, {}

    def pick(role, obs, obj=None, legal=None):
        h = hidden[role]
        x = torch.from_numpy(norm.normalize_obs(obs[None]))
        hidden[role] = actors[role].history.one(x, torch.tensor([clock(lane)]),
                                                torch.tensor([obj is not None]), h)
        logits = actors[role].head(hidden[role])
        if legal is not None:
            logits = logits.masked_fill(~torch.tensor([legal], dtype=torch.bool), -torch.inf)
        if rng is None:
            return int(torch.distributions.Categorical(logits=logits).sample().item())
        # 从被处理对象取样；翻转角色顺序不改变同一对象使用的随机数。
        probs = torch.softmax(logits, -1)[0].double().tolist()
        u = uniform(rng, tick, role, obj.id if role == 1 else obj.req.id if obj else None)
        mass = sum(probs)
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("行为概率非法")
        x = u * mass
        for j, prob in enumerate(probs):
            x -= prob
            if x < 0:
                return j
        return max(j for j, prob in enumerate(probs) if prob > 0)

    def passengers(use_original_interface):
        pending = sum(p.state == "route" for p in e.passengers.values())
        count = max(0, pending-1) if use_original_interface else pending
        for _ in range(count):
            p = v.focal()
            a = pick(0, v.observation(), p)
            dest = BASE.STATIONS[a]
            e._route(p, dest)
            v.stat["route_" + dest] += 1
            first[str(p.req.id)] = dest
        if not use_original_interface:
            return None
        p = v.focal()
        a = pick(0, v.observation(), p)
        if p is not None:
            first[str(p.req.id)] = BASE.STATIONS[a]
        return lane.step(a)

    def aircraft(packet):
        obs, reward, done, trunc, info = packet
        while any(info["legal"]):
            if done or trunc or reward or e.now != tick:
                raise AssertionError("逐架派发不能计奖或推进物理时钟")
            plane = lane.plane
            a = pick(1, obs, plane, info["legal"])
            second[str(plane.id)] = BASE.STATIONS[a]
            obs, reward, done, trunc, info = lane.step(a)

    with torch.no_grad():
        if not aircraft_first:
            aircraft(passengers(True))
        else:
            if not eligible(lane):
                raise AssertionError("禁止在未满足共享合法条件的快照反转顺序")
            # 同刻到达和本地载客服务仍在空返前处理，沿用原物理优先权。
            e._drain()
            if not eligible(lane):
                raise AssertionError("处理同刻载客服务后失去共同合法条件")
            # 飞机尚未看到乘客动作：按现有「无已选站乘客」编码，不泄露未来动作。
            v.phase, v.route_index, lane.focal = 1, 0, None
            lane.tick = tick
            lane.mid = v.observation(post=True, focal=None)
            lane.remaining = {s: len(e.queue[s]) for s in e.dep}
            lane.remaining_planes = iter(e._return_planes())
            lane.atom_count = lane.choice_count = lane.reserved = 0
            aircraft(lane._offer(first=lane.mid))
            # 乘客读到已承诺的空返预约；此处不推进时钟或提前执行未来事件。
            v.phase = 0
            passengers(False)
            v.phase = 1
        if e.now != tick:
            raise AssertionError("两个角色均完成前不得推进分钟")
        lane.step(per.FINISH)
    return dict(passenger=first, aircraft=second)


def case(cli, cfg, model, rows, historical, np, torch):
    factory, _, _, width = model
    lane = factory(rows)
    BASE.set_seed(PREFIX_RNG, np, torch)
    h = [torch.zeros((1, width)) for _ in range(2)]
    seed_snapshot, tick = None, None
    try:
        lane.reset(seed=123)
        while not lane.view.env.done:
            if seed_snapshot is None and eligible(lane):
                seed_snapshot, tick = snapshot(lane, h), lane.view.env.now
            minute(lane, h, model, torch)
        observed = lane.view.env.metrics()
        if observed != historical["metrics"] or dict(lane.view.stat) != historical["control"]:
            raise ValueError("原顺序回放与历史压力结果不完全一致，拒绝归因")
    finally:
        lane.close()
    if seed_snapshot is None:
        raise ValueError("没有符合条件的共同决策分钟")
    pairs = []
    for rng in BRANCH_RNGS:
        results = {}
        for label, swap in (("passenger_first", False), ("aircraft_first", True)):
            branch, hidden = restore(factory, rows, seed_snapshot)
            try:
                actions = minute(branch, hidden, model, torch, rng, aircraft_first=swap)
                while not branch.view.env.done:
                    minute(branch, hidden, model, torch, rng)
                metrics = branch.view.env.metrics()
                results[label] = dict(actions=actions, metrics=metrics)
            finally:
                branch.close()
        p, a = (results[k] for k in ("passenger_first", "aircraft_first"))
        pm, am = p["metrics"]["mean_att_min"], a["metrics"]["mean_att_min"]
        pairs.append(dict(rng=rng, delta_att_min=None if None in (pm, am) else am-pm,
                          passenger_changed=p["actions"]["passenger"] != a["actions"]["passenger"],
                          aircraft_changed=p["actions"]["aircraft"] != a["actions"]["aircraft"], **results))
    return dict(minute=tick*cfg.tick_min, historical_att=observed["mean_att_min"], pairs=pairs)


def run(cli):
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    versions = dict(torch=str(torch.__version__), numpy=np.__version__, sb3=sb3.__version__, gymnasium=gym.__version__)
    cfg, _, bank, _ = replay.acac.bank_for(cli, versions)
    args, _, _ = BASE.harl_vendor(cli.harl_dir, np, torch)
    finals = {name: rows for name, role, rows in bank if role == "final"}
    scope = dict(models=list(replay.acac.SEEDS), traces=list(TRACES), suffix_rngs=list(BRANCH_RNGS),
                 prefix_rng=PREFIX_RNG, start_minute=START_MINUTE, rate=1.4, versions=versions,
                 code={Path(x).name: BASE.digest(Path(x)) for x in (__file__, replay.__file__, per.__file__, BASE.__file__)})
    path = cli.output / "PROTOCOL.json"
    if path.exists() and BASE.read(path) != scope:
        raise ValueError("已有不同诊断合同，请换目录")
    BASE.save(path, scope)
    sha = BASE.digest(path)
    done, errors = {}, {}
    for seed in replay.acac.SEEDS:
        cell = replay.locate(cli, METHOD, seed)
        try:
            with replay.bundle(cli, cfg, finals[TRACES[0]], METHOD, cell, args, gym, np, torch) as (model, ptr):
                for trace in TRACES:
                    key = f"s{seed}_{trace}"
                    try:
                        if (cli.output / "STOP_REQUESTED").exists():
                            return 130
                        old = cell / "pressure" / f"1.4_{trace}_{PREFIX_RNG}.json"
                        raw = finals[trace]
                        t0 = min(x.time_min for x in raw)
                        rows = BASE.validate_requests([replace(x, time_min=t0+(x.time_min-t0)/1.4) for x in raw])
                        signature = [sha, ptr["model_sha"], ptr["norm_sha"], BASE.digest(old), replay.acac.demand_sha(rows)]
                        dest = cli.output / "cells" / f"{key}.json"
                        if dest.is_file():
                            row = BASE.read(dest)
                            if row["signature"] != signature:
                                raise ValueError("已有回放与本次合同不匹配")
                        else:
                            row = dict(signature=signature, **case(cli, cfg, model, rows, BASE.read(old)["result"], np, torch))
                            BASE.save(dest, row)
                        done[key] = row
                        print(f"{key}：在第 {row['minute']:.0f} 分钟换序，ΔATT="
                              f"{[x['delta_att_min'] for x in row['pairs']]}", flush=True)
                    except Exception:
                        errors[key] = traceback.format_exc()
                        print(errors[key], flush=True)
        except Exception:
            errors[str(seed)] = traceback.format_exc()
            print(errors[str(seed)], flush=True)
    pairs = [p for row in done.values() for p in row["pairs"]]
    vals = [p["delta_att_min"] for p in pairs if p["delta_att_min"] is not None]
    summary = dict(snapshots=len(done), paired=len(pairs), complete_pairs=len(vals),
                   passenger_changed_pairs=sum(p["passenger_changed"] for p in pairs),
                   aircraft_changed_pairs=sum(p["aircraft_changed"] for p in pairs),
                   aircraft_first_better=sum(x < -1e-8 for x in vals),
                   aircraft_first_worse=sum(x > 1e-8 for x in vals),
                   equal=sum(abs(x) <= 1e-8 for x in vals),
                   mean_delta_att_min=mean(vals) if vals else None,
                   mean_abs_delta_att_min=mean(map(abs, vals)) if vals else None, errors=errors)
    BASE.save(cli.output / "SUMMARY.json", summary)
    if not errors and len(done) == len(replay.acac.SEEDS)*len(TRACES):
        BASE.save(cli.output / "RUN_COMPLETE.json", summary)
    print(summary, flush=True)
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "train-trace", "harl-dir", "base-output", "per-output", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--allow-trusted-checkpoints", action="store_true", required=True)
    cli = parser.parse_args()
    for key, val in vars(cli).items():
        if isinstance(val, Path):
            setattr(cli, key, val.resolve())
    if any(cli.output == x or x in cli.output.parents or cli.output in x.parents
           for x in (cli.base_output, cli.per_output)):
        parser.error("诊断输出不能覆盖原结果")
    with BASE.lock_run(cli.output):
        return run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
