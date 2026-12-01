"""固定 ACAC Full：对照同一双人快照的 AB/BA，检查步内反馈及跨随机流收益。"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
from statistics import mean
import traceback

import train_corridor_acac_batch_e2 as b


RATES = (1.4, 1.7, 2.0)
PREFIX_SEED = 123
SELECT_SEEDS = (5101, 5102, 5103, 5104)
TEST_SEEDS = (6101, 6102, 6103, 6104, 6105, 6106, 6107, 6108)
FIELDS = (("history", 0, 168), ("od", 168, 172), ("resources", 172, 210),
          ("tdm", 210, 225), ("events_and_masks", 225, 2409), ("tail", 2409, 2418))


def policy(torch, actors, norm, lane, hidden, role, raw, valid, rng, pid=None):
    x = norm.normalize_obs(raw[None])
    minute = lane.env.now // lane.env._ticks(lane.env.cfg.decision_min) + 1
    hidden[role] = actors[role].history.one(
        torch.as_tensor(x), torch.as_tensor([minute]), torch.as_tensor([valid]), hidden[role])
    logits = actors[role].head(hidden[role]).reshape(-1)
    prob = logits.softmax(0).double().numpy()
    # 每个乘客按身份绑定随机数，飞机使用另一条随机流。
    u = b.uniform("passenger" if role == 0 else "aircraft", rng, lane.now, pid)
    action = min(len(prob) - 1, int(prob.cumsum().searchsorted(u, side="right")))
    return action, x[0], logits.tolist(), prob.tolist(), u


def tick(torch, actors, norm, lane, hidden, rng, order=None, collect=False):
    if order is None:
        order = tuple(lane.rule_order("A0_ORIGINAL", rng))
    elif len(order) != 2 or set(order) != set(lane.pending):
        raise AssertionError("分支未命中预选的同一个双人批次")
    detail = {}
    if not order:
        lane.commit(None, 0)
    for pid in order:
        raw = lane.observation(pid)
        before = hidden[0].clone() if collect else None
        action, x, logits, probs, uniform = policy(
            torch, actors, norm, lane, hidden, 0, raw, True, rng, pid)
        if collect:
            if len(raw) != 2418:
                raise ValueError("观测布局不是冻结的 2418 维合同")
            station = b.base.STATIONS[action]
            person = lane.env.passengers[pid]
            eta = lane.env._drive(person.req.origin, lane.env.cfg.stations[station].xy,
                                  lane.env.cfg.access_kmh)
            detail[pid] = dict(raw=raw.copy(), normalized=x.copy(), before=before[0].numpy(),
                               after=hidden[0][0].numpy(), logits=logits, prob=probs,
                               uniform=uniform, station=station, access_ticks=eta)
        lane.commit(pid, action)
        if lane.env.now != lane.now:
            raise AssertionError("乘客决策阶段推进了物理时钟")
        if collect and len(lane.remaining):
            # 首位乘客只能登记承诺；末位之后才走原接口的服务事件处理。
            events = [when for when, _, fn, args in lane.env._events
                      if fn.__name__ == "_arrive_queue" and args[0].req.id == pid]
            if events != [lane.now + eta]:
                raise AssertionError("未找到首位乘客的接驳承诺")
    eligible = lane.view.eligible()
    action = policy(torch, actors, norm, lane, hidden, 1, lane.mid, eligible, rng)[0]
    _, done, truncated = lane.advance(action if eligible else 0)
    return done or truncated, detail


def roots(torch, actors, norm, env, cfg, rows, seed, name, rate):
    lane = b.MinuteBatchLane(env(cfg, rows, "MAPPO"), 0)
    hidden = [torch.zeros((1, 64)) for _ in actors]
    chosen = {}
    counts = dict(same=0, different=0)
    try:
        while not lane.env.done:
            lane.begin_tick()
            if len(lane.pending) == 2:
                def closest(pid):
                    person = lane.env.passengers[pid]
                    return min(b.base.STATIONS, key=lambda s: lane.env._drive(
                        person.req.origin, cfg.stations[s].xy, cfg.access_kmh))

                nearest = [closest(pid) for pid in lane.pending]
                kind = "same" if nearest[0] == nearest[1] else "different"
                counts[kind] += 1
                # 仅用预定的身份键选快照，不用动作结果或 ATT 筛选。
                rk = b.uniform("feedback-root", seed, name, rate, lane.now, *lane.pending)
                if kind not in chosen or rk < chosen[kind][0]:
                    if kind in chosen:
                        chosen[kind][1].view.close()
                    chosen[kind] = (rk, deepcopy(lane), [h.clone() for h in hidden], nearest)
            tick(torch, actors, norm, lane, hidden, PREFIX_SEED)
    finally:
        lane.view.close()
    return chosen, counts


def branch(torch, actors, norm, source, state, rng, order):
    lane = deepcopy(source)
    hidden = [h.clone() for h in state]
    try:
        done, detail = tick(torch, actors, norm, lane, hidden, rng, order, collect=True)
        while not done:
            lane.begin_tick()
            done, _ = tick(torch, actors, norm, lane, hidden, rng)
        m = lane.env.metrics()
        p = m["phase_min_per_generated"]
        if m["generated"] != m["planned"] or m["fixed_cutoff_cost_min"] is None:
            raise AssertionError("需求未全部揭示，无法进行同口径固定截止比较")
        return detail, dict(att=m["mean_att_min"], cost=m["fixed_cutoff_cost_min"],
                            completion=m["completion"], queue=p["queue"], pad_wait=p["pad_wait"])
    finally:
        lane.view.close()


def compare(np, first, second):
    if first["uniform"] != second["uniform"]:
        raise AssertionError("AB/BA 没有共享同一乘客的随机数")
    if not np.array_equal(first["raw"][168:172], second["raw"][168:172]):
        raise AssertionError("同一乘客的焦点 OD 在分支间变化")

    def changes(x, y):
        d = np.abs(x - y)
        return {k: dict(n=int((d[lo:hi] > 1e-7).sum()),
                        max=float(d[lo:hi].max())) for k, lo, hi in FIELDS}

    return dict(raw_change=changes(first["raw"], second["raw"]),
                normalized_change=changes(first["normalized"], second["normalized"]),
                gru_before_l2=float(np.linalg.norm(second["before"] - first["before"])),
                gru_after_l2=float(np.linalg.norm(second["after"] - first["after"])),
                logits_first=first["logits"], logits_second=second["logits"],
                prob_first=first["prob"], prob_second=second["prob"],
                prob_tv=sum(abs(x-y) for x, y in zip(first["prob"], second["prob"])) / 2,
                station_first=first["station"], station_second=second["station"],
                access_ticks_first=first["access_ticks"],
                access_ticks_second=second["access_ticks"], uniform=first["uniform"])


def run_root(torch, np, actors, norm, root, state, path, ident):
    events = []
    ab = tuple(root.pending)
    ba = ab[::-1]
    for rng in (*SELECT_SEEDS, *TEST_SEEDS):
        x, mx = branch(torch, actors, norm, root, state, rng, ab)
        y, my = branch(torch, actors, norm, root, state, rng, ba)
        events.append(dict(rng=rng, ab=mx, ba=my, passenger={
            ab[0]: compare(np, x[ab[0]], y[ab[0]]),
            ab[1]: compare(np, y[ab[1]], x[ab[1]])}))
    train, test = events[:len(SELECT_SEEDS)], events[len(SELECT_SEEDS):]
    # 选择随机流只决定顺序；收益只用未参与选择的独立随机流统计。
    chosen = min(("ab", "ba"), key=lambda arm: mean(x[arm]["cost"] for x in train))
    delta = {}
    for metric in ("att", "cost", "completion", "queue", "pad_wait"):
        if any(x[arm][metric] is None for x in test for arm in ("ab", "ba")):
            delta[metric] = None
            continue
        win = mean(x[chosen][metric] for x in test)
        fifo = mean(x["ab"][metric] for x in test)
        rev = mean(x["ba"][metric] for x in test)
        delta[metric] = dict(ab=fifo, ba=rev, chosen=win,
                             chosen_minus_fifo=win-fifo, chosen_minus_random=win-(fifo+rev)/2)
    record = dict(**ident, physical_tick=root.now, ids=ab, selected=chosen,
                  heldout=delta, observations=events)
    b.base.save(path, record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "train-trace", "harl-dir", "base-output", "acac-source", "output"):
        p.add_argument(f"--{key}", type=Path, required=True)
    p.add_argument("--allow-trusted-checkpoints", action="store_true", required=True)
    a = p.parse_args()
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    out = a.output.resolve()
    for item in (a.acac_source, a.base_output):
        ref = item.resolve()
        if out == ref or ref in out.parents or out in ref.parents:
            p.error("输出目录不能与历史模型或基线重叠")
    versions = dict(torch=str(torch.__version__), numpy=np.__version__,
                    sb3=sb3.__version__, gymnasium=gym.__version__)
    cfg, _, bank, protocol = b.old.bank_for(a, versions)
    b.base.harl_vendor(a.harl_dir, np, torch)
    env, _ = b.old.observed_env(gym, np, cfg)
    src_protocol = a.acac_source / "PROTOCOL.json"
    if b.base.read(src_protocol)["base_protocol"] != protocol:
        raise ValueError("ACAC 来源合同不匹配")
    b.contract(out / "PROTOCOL.json", dict(
        code=b.base.digest(Path(__file__)), batch_code=b.base.digest(Path(b.__file__)),
        source=b.base.digest(src_protocol), rates=RATES, seeds=b.SEEDS, prefix=PREFIX_SEED,
        selection=SELECT_SEEDS, heldout=TEST_SEEDS,
        selection_rule="每种子/轨迹/压力分最近站同异各选一个双人批次；仅按固定键抽选"))
    summary, errors, missing = [], {}, []
    final = [(name, rows) for name, role, rows in bank if role == "final"]
    with torch.no_grad():
        for seed in b.SEEDS:
            folder = a.acac_source / "cells" / f"ACAC_FULL__s{seed}"
            src = dict(folder=folder, pointer=b.base.read(folder/"checkpoints"/f"{b.STEPS:09d}.json"),
                       job=b.base.read(folder/"JOB.json"))
            actors, norm, width, _, model_sha = b.eval_bundle(
                a, env, cfg, final[0][1], src, None, None, 0, "A0_ORIGINAL", torch)
            if width != 64:
                raise ValueError("冻结 GRU 的宽度变化")
            for name, original in final:
                for rate in RATES:
                    unit = f"s{seed}/{name}/{rate:.1f}"
                    try:
                        rows = b.pressure_trace(original, rate)
                        selected, counts = roots(torch, actors, norm, env, cfg, rows, seed, name, rate)
                    except Exception:
                        errors[unit] = traceback.format_exc()
                        print(errors[unit], flush=True)
                        continue
                    for kind in ("same", "different"):
                        key = f"{unit}/{kind}"
                        if kind not in selected:
                            missing.append(key)
                            continue
                        _, root, state, nearest = selected[kind]
                        ident = dict(seed=seed, trace=name, rate=rate, kind=kind, nearest=nearest,
                                     eligible_count=counts[kind], model_sha=model_sha,
                                     norm_sha=src["pointer"]["norm_sha"])
                        path = out / "cells" / unit / f"{kind}.json"
                        try:
                            if path.is_file():
                                record = b.base.read(path)
                                if (any(record[k] != val for k, val in ident.items())
                                        or record["physical_tick"] != root.now
                                        or record["ids"] != list(root.pending)):
                                    raise ValueError("既有结果的模型或快照身份不匹配")
                            else:
                                record = run_root(torch, np, actors, norm, root, state, path, ident)
                            summary.append({k: v for k, v in record.items() if k != "observations"})
                            print(f"{key} 完成；选择 {record['selected'].upper()}", flush=True)
                        except Exception:
                            errors[key] = traceback.format_exc()
                            print(errors[key], flush=True)
                        finally:
                            root.view.close()
    result = dict(completed=len(summary), expected_max=len(b.SEEDS)*len(final)*len(RATES)*2,
                  missing_strata=missing, errors=errors, roots=summary)
    b.base.save(out/"SUMMARY.json", result)
    print(f"已完成 {len(summary)} 个快照，失败 {len(errors)}，缺分层 {len(missing)}", flush=True)
    if errors or not summary:
        return 1
    b.base.save(out/"RUN_COMPLETE.json", {k: result[k] for k in
                                         ("completed", "expected_max", "missing_strata")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
