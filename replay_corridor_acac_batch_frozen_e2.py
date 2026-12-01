"""只验证 ACAC Full 冻结批次后的乘客 Actor 调用顺序；不训练。"""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from itertools import zip_longest
from pathlib import Path
import pickle

import train_corridor_acac_mappo_e2 as acac
import train_eval_corridor_uagmc_happo_mappo as base
from corridor_env import validate_requests


ORDERS = ("fifo", "reverse", "random")
RATE = 1.4


def keyed_int(*key):
    return int.from_bytes(hashlib.blake2b(repr(key).encode("utf-8"), digest_size=8).digest(), "big")


def draw(logits, *key):
    # 每个决策对象独立取同一分位数，不按 Actor 被调用的先后消耗随机流。
    u = (keyed_int(*key) >> 11) / (1 << 53)
    cdf = logits[0].double().softmax(dim=-1).cumsum(dim=-1).tolist()
    return next((i for i, p in enumerate(cdf) if u < p), len(cdf) - 1)


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def pressure(rows):
    t0 = min(r.time_min for r in rows)
    return validate_requests([replace(r, time_min=t0 + (r.time_min - t0) / RATE) for r in rows])


def frozen_obs(view, norm, ids, torch):
    # 只覆盖观测的当前乘客指针；各自 OD 不同，物理状态尚未接受任何动作。
    if "focal" in vars(view):
        raise AssertionError("观测乘客指针已被其他逻辑覆盖")
    out = {}
    try:
        for pid in ids:
            view.focal = lambda pid=pid: view.env.passengers[pid]
            out[pid] = torch.as_tensor(norm.normalize_obs(view.observation()[None]))
    finally:
        if "focal" in vars(view):
            del view.focal
    return out


def replay(view_type, cfg, rows, bundle, trace, seed, order, torch):
    passenger, aircraft, norm, width = bundle
    view = view_type(cfg, rows, "MAPPO")
    records = []
    multi = changed = 0
    with torch.inference_mode():
        try:
            view.reset(seed=seed)
            env = view.env
            hp, ha = (torch.zeros(1, width, dtype=torch.float32) for _ in range(2))
            valid = torch.tensor([True])
            while not env.done:
                now = env.now
                minute = torch.tensor([now // env._ticks(cfg.decision_min) + 1])
                if view.phase != 0:
                    raise AssertionError("没有从乘客阶段开始这一分钟")
                fifo = tuple(p.req.id for p in env.passengers.values() if p.state == "route")
                rng_key = (seed, trace, now)
                calls = {"fifo": lambda: fifo, "reverse": lambda: fifo[::-1],
                         "random": lambda: tuple(sorted(fifo, key=lambda pid: keyed_int(
                             "order", *rng_key, pid)))}[order]()
                multi += len(fifo) > 1
                changed += calls != fifo

                x = frozen_obs(view, norm, fifo, torch)
                actions, logits_hash = {}, {}
                # 每个 Actor 评分都从同一个历史起点出发，不把临时隐藏态传给下一个人。
                for pid in calls:
                    h = passenger.history.one(x[pid], minute, valid, hp)
                    logits = passenger.head(h)
                    actions[pid] = draw(logits, "passenger", *rng_key, pid)
                    logits_hash[pid] = fingerprint(logits)

                # 动作全定后才写回。持久 GRU 固定 FIFO、逐人使用批次开始时的观测。
                for pid in fifo:
                    hp = passenger.history.one(x[pid], minute, valid, hp)

                # 动作固定 FIFO 入队；最后一位由旧接口处理本分钟事件、生成飞机观测。
                for pid in fifo[:-1]:
                    station = base.STATIONS[actions[pid]]
                    env._route(env.passengers[pid], station)
                    view.stat["route_" + station] += 1
                if fifo and view.focal().req.id != fifo[-1]:
                    raise AssertionError("旧接口最后一位乘客与 FIFO 不符")
                mid, reward, done, cutoff, info = view.step(actions[fifo[-1]] if fifo else 0)
                if reward or done or cutoff or info["physical_increment"] or now != env.now:
                    raise AssertionError("乘客批次阶段改变了物理时钟或奖励")

                # 飞机仍是原优先级 Actor；它的随机流独立，不切换到逐架动作。
                air_legal = bool(info["eligible"])
                aobs = torch.as_tensor(norm.normalize_obs(mid[None]))
                ha = aircraft.history.one(aobs, minute, torch.tensor([air_legal]), ha)
                air = draw(aircraft.head(ha), "aircraft", *rng_key)
                _, reward, done, cutoff, info = view.step(air)
                if info["physical_increment"] != 1:
                    raise AssertionError("整个批次应只推进一个原生真实步")
                records.append(dict(now=now, passenger_actions=tuple((pid, actions[pid]) for pid in fifo),
                                    passenger_logits=tuple(logits_hash[pid] for pid in fifo),
                                    passenger_history=fingerprint(hp), aircraft_obs=fingerprint(aobs),
                                    aircraft_legal=air_legal, aircraft_priority=air, aircraft_history=fingerprint(ha),
                                    dispatched=info["dispatched"], charge_only=info["charge_only"],
                                    next_now=env.now, reward=float(reward), done=bool(done), cutoff=bool(cutoff)))
                if done or cutoff:
                    break
            return dict(multi_minutes=multi, changed_order_minutes=changed, minutes=len(records),
                        metrics=env.metrics(), control=dict(view.stat)), records
        finally:
            view.close()


def compare(reference, actual):
    rs, rr = reference
    ts, tr = actual
    for i, (left, right) in enumerate(zip_longest(rr, tr)):
        if left != right:
            fields = list(left.keys() | right.keys()) if left is not None and right is not None else []
            diff = {k: (left.get(k), right.get(k)) for k in sorted(fields) if left.get(k) != right.get(k)}
            return dict(step=i, now=(left or right)["now"], differences=diff,
                        episode_lengths=(len(rr), len(tr)))
    if rs["metrics"] != ts["metrics"] or rs["control"] != ts["control"]:
        return dict(reason="整局指标或调度计数不同")
    if not ts["changed_order_minutes"]:
        return dict(reason="没有实际改变任何一分钟的调用顺序")
    return None


def source_cells(cli, source, path):
    found = {}
    for seed in acac.SEEDS:
        cell = cli.acac_source / "cells" / f"ACAC_FULL__s{seed}"
        job = base.read(cell / "JOB.json")
        if (job["method"], job["seed"], job["steps"], job["protocol_sha"]) != (
            "ACAC_FULL", seed, acac.STEPS, base.digest(path)
        ):
            raise ValueError(f"权重训练合同不符：{cell}")
        pointer = base.read(cell / "checkpoints" / f"{acac.STEPS:09d}.json")
        model, norm = acac.checked_pointer(cell, pointer, acac.STEPS)
        found[seed] = (model, norm, pointer, job)
    return found


def run(cli):
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    versions = dict(torch=str(torch.__version__), numpy=np.__version__,
                    gymnasium=gym.__version__, sb3=sb3.__version__)
    # 求值不依赖训练库或其他实验入口，只核验并复用原物理、权重与归一化。
    cfg, _, bank, protocol = acac.bank_for(cli, {})
    path = cli.acac_source / "PROTOCOL.json"
    source = base.read(path)
    if (source["schema"] != "acac_e2_legal_decision_event_mappo_v1" or
            source["base_protocol"] != protocol or
            not acac.same_source(Path(acac.__file__), source["source_sha"])):
        raise ValueError("只接受已核验的原 E2 ACAC Full，不接受更新版调机模型")
    cells = source_cells(cli, source, path)
    traces = {name: pressure(rows) for name, role, rows in bank if role == "validation"}
    contract = dict(schema="e2_batch_frozen_actor_order_v1", rate=RATE, orders=list(ORDERS),
                    policy_seed=cli.policy_seed, source_protocol_sha=base.digest(path),
                    entry_sha=base.digest(Path(__file__)), versions=versions,
                    checkpoints={str(s): v[2] for s, v in cells.items()},
                    validation_trace_sha={name: acac.demand_sha(rows) for name, rows in traces.items()})
    design = cli.output / "PROTOCOL.json"
    if design.exists() and base.read(design) != contract:
        raise ValueError("输出目录已有不同回放合同；请使用新目录")
    base.save(design, contract)
    view_type, _ = acac.observed_env(gym, np, cfg)
    Actor, _, width = acac.model_types(torch)
    results = []
    expected = len(cells) * len(traces)
    for seed, (model, normal, _, job) in cells.items():
        print(f"载入 ACAC Full s{seed} 最终模型", flush=True)
        state = torch.load(model, map_location="cpu", weights_only=False)
        if (state["real_steps"], state["job"], len(state["weights"])) != (acac.STEPS, job, 3):
            raise ValueError(f"checkpoint 内部身份不符：{model}")
        with normal.open("rb") as stream:
            norm = pickle.load(stream)
        norm.training = False
        dim = base.PACK + 8
        if (not norm.norm_obs or norm.norm_reward or norm.observation_space.shape != (dim,)
                or norm.obs_rms.mean.shape != (dim,) or norm.obs_rms.var.shape != (dim,)):
            raise ValueError(f"原 ObsNorm 形状或归一化开关不符：{normal}")
        actors = [Actor(dim, True).eval() for _ in range(2)]
        for actor, weights in zip(actors, state["weights"][:2], strict=True):
            actor.load_state_dict(weights, strict=True)
        for trace, rows in traces.items():
            case = cli.output / "cases" / f"s{seed}__{trace}.json"
            if case.is_file():
                results.append(base.read(case))
                continue
            bundle = (*actors, norm, width)
            run_args = (view_type, cfg, rows, bundle, trace, cli.policy_seed)
            runs = {}
            for order in ORDERS:
                runs[order] = replay(*run_args, order, torch)
                r = runs[order][0]
                print(f"s{seed} {trace} {order}：多乘客分钟={r['multi_minutes']}，"
                      f"遍历变化={r['changed_order_minutes']}，ATT={r['metrics']['mean_att_min']}", flush=True)
            checks = {o: compare(runs["fifo"], runs[o]) for o in ORDERS[1:]}
            result = dict(train_seed=seed, trace=trace, policy_seed=cli.policy_seed,
                          arms={o: r[0] for o, r in runs.items()}, first_mismatch=checks,
                          all_identical=all(v is None for v in checks.values()))
            base.save(case, result)
            results.append(result)
            print(f"已核对 {len(results)}/{expected} 组：s{seed} {trace}，一致={result['all_identical']}", flush=True)
    passed = sum(r["all_identical"] for r in results)
    summary = dict(training_steps=0, matched_cases=len(results), replays=len(results) * len(ORDERS),
                   identical_cases=passed, different_cases=len(results) - passed,
                   full_completion_cases=sum(all(r["metrics"]["all_requests_finished"] for r in x["arms"].values())
                                             for x in results))
    base.save(cli.output / "RUN_COMPLETE.json", summary)
    print(summary, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "train-trace", "base-output", "acac-source", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--policy-seed", type=int, default=123)
    p.add_argument("--allow-trusted-checkpoints", action="store_true", help="只加载本项目自有模型及 ObsNorm")
    cli = p.parse_args()
    if not cli.allow_trusted_checkpoints:
        p.error("必须显式确认 --allow-trusted-checkpoints，切勿加载外部权重")
    output = cli.output.resolve()
    for original in (cli.base_output.resolve(), cli.acac_source.resolve()):
        if output == original or output.is_relative_to(original) or original.is_relative_to(output):
            p.error("新输出路径不能与原实验重叠")
    with base.lock_run(output):
        run(cli)


if __name__ == "__main__":
    main()
