"""冻结 E2 物理与规则控制器，配对诊断乘客和飞机的决策触发时机。"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, replace
from math import ceil, isclose
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace

import corridor_dispatch
import corridor_env
import train_corridor_acac_event_e2_v2 as event
import train_eval_corridor_uagmc_happo_mappo as base
from corridor_dispatch import PriorityCorridor
from corridor_env import Request, baseline_route_actions, validate_requests


ARMS = {
    "M00": ("single", False), "M10": ("event", False),
    "M01": ("single", True), "M11": ("event", True),
    "MB0": ("batch", False),
}


def quantile(values, q):
    if not values:
        return None
    xs = sorted(values)
    i = (len(xs) - 1) * q
    j = int(i)
    return xs[j] + (xs[min(j + 1, len(xs) - 1)] - xs[j]) * (i - j)


def distribution(values):
    return dict(n=len(values), mean=mean(values) if values else None,
                p90=quantile(values, .9), p95=quantile(values, .95))


def fingerprint(e):
    # 旧分钟控制器的逐边界验收，比较物理状态而不比较带实例地址的回调。
    return (e.now, e.area_ticks, e.done, e.finished, e.passengers, e.planes, e.queue,
            e.local, e.pa, e.totals, e.turnq, e.chargeq, e.turn_active, e.charge_active,
            {k: vars(v) for k, v in e.pads.items()},
            [(t, seq, fn.__name__, args) for t, seq, fn, args in e._events])


def episode(cfg, rows, arm):
    start = perf_counter()
    p_mode, air_event = ARMS[arm]
    env = event.EventPhysics(cfg, policy_returns=True)
    env.reset(rows)
    ref = PriorityCorridor(cfg, policy_returns=True) if arm == "M00" else None
    if ref is not None:
        ref.reset(rows)
        if fingerprint(env) != fingerprint(ref):
            raise AssertionError("M00 初始物理状态与原分钟环境不一致")
    period = env._ticks(cfg.decision_min)
    dt = cfg.tick_min
    rates = dict.fromkeys(env.dep, 3.0)
    denominators = {s: 30.0 if s == "V0" else 6.0 for s in env.dep}
    audit, stats, ref_stats, aircraft_minutes = Counter(), Counter(), Counter(), Counter()
    p_log, a_log, opportunity_log = [], [], []
    pair_since = {}
    prior_sig = last_dispatch_sig = None
    integral = 0

    def observe_air(stage):
        nonlocal prior_sig, pair_since
        legal = env.targets()
        sig = event.Lane.signature(context, legal) if legal else None
        pairs = {(a.id, s) for a in env._return_planes() for s in legal
                 if env._can_return(a, s)}
        pair_since = {pair: pair_since.get(pair, env.now) for pair in pairs}
        if sig != prior_sig:
            opportunity_log.append(dict(tick=env.now, stage=stage, targets=list(legal),
                                        candidates=sorted(pairs), changed=True))
            if legal:
                audit["legal_signature_changes"] += 1
                audit["multi_target_signature_changes"] += int(len(legal) > 1)
            prior_sig = sig
        return legal, sig

    # 复用 v2 的机会签名；该函数只读取 context.env。
    context = SimpleNamespace(env=env)
    while not env.done:
        tick = env.now
        minute = tick % period == 0
        if ref is not None and minute and fingerprint(env) != fingerprint(ref):
            raise AssertionError(f"M00 在 tick={tick} 与原分钟物理路径不同")
        if p_mode == "event" or minute:
            obs = env.observation()
            ids = [r["id"] for r in obs["routing"]]
            if p_mode == "event":
                ids.sort()
            elif p_mode == "single":
                ids = ids[:1]
            for pid in ids:
                obs = env.observation()
                obs["routing"] = [p for p in obs["routing"] if p["id"] == pid]
                dest = baseline_route_actions(env, obs, "READY", rates, denominators)[pid]
                passenger = env.passengers[pid]
                revealed = env._ticks(passenger.req.time_min)
                p_log.append(dict(tick=tick, passenger=pid, station=dest,
                                  raw_request_min=passenger.req.time_min, reveal_tick=revealed,
                                  reveal_to_route_min=(tick - revealed) * dt,
                                  raw_to_route_min=tick * dt - passenger.req.time_min))
                env._route(passenger, dest)
                env._drain()
                if ref is not None:
                    ref._route(ref.passengers[pid], dest)
                    ref._drain()
                if env.now != tick:
                    raise AssertionError("选站动作推进了物理时钟")
        legal, sig = observe_air("pre_dispatch")
        if not legal:
            last_dispatch_sig = None
        dispatch_gate = (sig != last_dispatch_sig) if air_event else minute
        if not air_event and minute and not legal:
            audit["periodic_checks_without_opportunity"] += 1
        if legal and dispatch_gate:
            remaining = {s: len(env.queue[s]) for s in env.dep}
            target = max(legal, key=lambda s: env._lq_key(s, remaining))
            record = env.choose_returns(target, stats)
            for d in record["dispatch"]:
                pair = (d["aircraft"], d["destination"])
                d["legal_to_reservation_min"] = (
                    (tick - pair_since[pair]) * dt
                    if d["status"] == "reserved" and pair in pair_since else None)
            a_log.append(dict(tick=tick, **record))
            if ref is not None:
                ref.choose_returns(target, ref_stats)
            env._drain()
            _, last_dispatch_sig = observe_air("post_dispatch")
        if ref is not None and minute and not ref.done:
            ref.step()
        if env.done:
            break
        next_minute = (tick // period + 1) * period
        next_event = env._events[0][0] if env._events else env.cutoff
        # 观测计量点不会触发额外派机；跳过无事件又非决策边界的区间。
        end = min(next_minute, next_event, env.cutoff)
        audit["advance_calls"] += 1
        audit["physical_event_boundary_visits"] += int(end == next_event and bool(env._events))
        for p in env.planes.values():
            aircraft_minutes[p.state] += (end - tick) * dt
        pieces = env.advance_to(end)
        integral += sum((hi - lo) * n for lo, hi, n in pieces)
    if integral != env.area_ticks:
        raise AssertionError("累计人时不守恒")
    metrics = env.metrics()
    if ref is not None and (fingerprint(env) != fingerprint(ref) or metrics != ref.metrics()
                            or stats != ref_stats):
        raise AssertionError("M00 原分钟调机或终点指标不一致")
    full = metrics["all_requests_finished"]
    durations = [sum(p.phases.values()) * dt for p in env.passengers.values()] if full else []
    phase = metrics["phase_min_per_generated"]
    air_delays = [x["legal_to_reservation_min"] for a in a_log for x in a["dispatch"]
                  if x["legal_to_reservation_min"] is not None]
    metrics.update(p90_att_min=quantile(durations, .9), p95_att_min=quantile(durations, .95),
                   awt_queue_pad_min=phase["queue"] + phase["pad_wait"] if full else None)
    if full and not isclose(mean(durations), metrics["mean_att_min"], rel_tol=1e-10):
        raise AssertionError("逐客 ATT 与环境报告不一致")
    return dict(metrics=metrics, counts=dict(audit), control=dict(stats),
                aircraft_state_plane_minutes=dict(aircraft_minutes),
                passenger_delay=distribution([p["reveal_to_route_min"] for p in p_log]),
                raw_request_delay=distribution([p["raw_to_route_min"] for p in p_log]),
                aircraft_opportunity_to_reservation=distribution(air_delays),
                passenger_decision_intervals=distribution(
                    [(y["tick"] - x["tick"]) * dt for x, y in zip(p_log, p_log[1:])]),
                aircraft_decision_intervals=distribution(
                    [(y["tick"] - x["tick"]) * dt for x, y in zip(a_log, a_log[1:])]),
                passenger_events=p_log, aircraft_events=a_log, opportunity_changes=opportunity_log,
                simulated_min=env.now * dt, wall_seconds=perf_counter() - start,
                legacy_minute_parity=ref is not None)


def quantization(cfg, rows):
    env = PriorityCorridor(cfg)
    groups = {}
    lb = Counter()
    for r in rows:
        groups.setdefault(env._ticks(r.time_min), []).append(r.time_min)
        lb[ceil(r.time_min / cfg.decision_min - 1e-9)] += 1
    return dict(requests=len(rows), same_tick_multi=sum(len(xs) > 1 for xs in groups.values()),
                quantization_only_groups=sum(len(set(xs)) > 1 for xs in groups.values()),
                minute_multi=sum(v > 1 for v in lb.values()),
                reveal_roundup_min=distribution(
                    [max(0., t * cfg.tick_min - x) for t, xs in groups.items() for x in xs]))


def report(out, results, arms):
    episodes, contrasts = [], []
    for (name, rate), cases in results.items():
        for arm, row in cases.items():
            m = row["metrics"]
            episodes.append(dict(trace=name, rate=rate, arm=arm, att=m["mean_att_min"],
                                 p90=m["p90_att_min"], p95=m["p95_att_min"],
                                 completion=m["completion"], fixed_cutoff=m["fixed_cutoff_cost_min"],
                                 awt_queue_pad=m["awt_queue_pad_min"],
                                 route_delay=row["passenger_delay"]["mean"],
                                 reservations_delay=row["aircraft_opportunity_to_reservation"]["mean"],
                                 dispatches=row["control"].get("air_dispatched", 0)))
        if any(arm not in cases for arm in ARMS if arm != "MB0"):
            continue
        for metric in ("mean_att_min", "fixed_cutoff_cost_min", "completion"):
            a, b, c, d = (cases[k]["metrics"][metric] for k in ("M00", "M10", "M01", "M11"))
            row = dict(trace=name, rate=rate, metric=metric)
            for k, x in (("d10", b), ("d01", c), ("d11", d)):
                if None not in (a, x):
                    row[k] = x-a
            if None not in (a, b, c, d):
                row.update(passenger=((b-a)+(d-c))/2,
                           aircraft=((c-a)+(d-b))/2, interaction=d-b-c+a)
            if "MB0" in cases and (x := cases["MB0"]["metrics"][metric]) is not None:
                if a is not None:
                    row["batch_minus_M00"] = x-a
                if b is not None:
                    row["event_minus_batch"] = b-x
            contrasts.append(row)
    for name, rows, fields in (
        ("EPISODES", episodes, ("trace","rate","arm","att","p90","p95","completion",
                               "fixed_cutoff","awt_queue_pad","route_delay","reservations_delay","dispatches")),
        ("PAIRED", contrasts, ("trace","rate","metric","d10","d01","d11","passenger",
                               "aircraft","interaction","batch_minus_M00","event_minus_batch")),
    ):
        temp = out / f"{name}.tmp"
        with temp.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(out / f"{name}.csv")
    base.save(out/"SUMMARY.json", dict(completed=len(episodes), arms=arms, contrasts=contrasts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "baseline", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--with-batch-control", action="store_true")
    a = parser.parse_args()
    cfg = base.config(a.config, "E2")
    prot_path, bank_path = (a.baseline/"PROTOCOL.json", a.baseline/"DEMAND_BANK.json")
    prot, bank = base.read(prot_path), base.read(bank_path)
    if ((cfg.tick_min, cfg.decision_min) != (.1, 1.)
            or event.canonical(asdict(cfg)) != prot["configs"]["E2"]
            or prot["dispatch_protocol"] != corridor_dispatch.DISPATCH_PROTOCOL):
        raise ValueError("环境配置或原调机协议与 E2 合同不一致")
    pinned = dict(entry_sha=Path(base.__file__), environment_sha=Path(corridor_env.__file__),
                  dispatch_sha=Path(corridor_dispatch.__file__))
    for key, path in pinned.items():
        if not event.same_source(path, prot[key]):
            raise ValueError(f"原协议依赖源码不一致：{path.name}")
    arms = tuple(k for k in ARMS if k != "MB0" or a.with_batch_control)
    traces = {}
    for spec in prot["bank"]:
        if spec["role"] != "validation":
            continue
        name = spec["name"]
        rows = tuple(Request(r["id"], r["time_min"], tuple(r["origin"]), tuple(r["destination"]))
                     for r in bank[name])
        if event.demand_sha(rows) != spec["sha256"] or len(rows) != 300:
            raise ValueError(f"验证轨迹不匹配：{name}")
        traces[name] = rows
    if len(traces) != 4:
        raise ValueError("必须是四条冻结验证轨迹")
    contract = event.canonical(dict(
        config=base.digest(a.config), baseline=base.digest(prot_path), demand_bank=base.digest(bank_path),
        source=base.digest(Path(__file__)), event_v2=base.digest(Path(event.__file__)),
        arms={k: ARMS[k] for k in arms}, rates=(1.0, 1.4), controller="READY + 显式 LQ"))
    a.output.mkdir(parents=True, exist_ok=True)
    with base.lock_run(a.output):
        path = a.output/"PROTOCOL.json"
        if path.exists() and base.read(path) != contract:
            raise ValueError("旧输出合同不一致，请换目录")
        if not path.exists():
            base.save(path, contract)
        results, errors = {}, {}
        total = len(traces) * 2 * len(arms)
        for name, original in traces.items():
            t0 = min(r.time_min for r in original)
            for rate in (1.0, 1.4):
                rows = validate_requests([replace(r, time_min=t0+(r.time_min-t0)/rate) for r in original])
                folder = a.output/"episodes"/name/f"{rate:.1f}"
                base.save(folder/"QUANTIZATION.json", quantization(cfg, rows))
                results[name, rate] = cases = {}
                for arm in arms:
                    key = f"{name}/{rate:.1f}/{arm}"
                    dest = folder/f"{arm}.json"
                    try:
                        if dest.exists():
                            row = base.read(dest)
                        else:
                            row = episode(cfg, rows, arm)
                            base.save(dest, row)
                        m = row["metrics"]
                        cases[arm] = row
                        print(f"{key} 完成：ATT={m['mean_att_min']}，完成率={m['completion']}", flush=True)
                    except Exception as exc:
                        errors[key] = repr(exc)
                        print(f"{key} 失败：{exc!r}", flush=True)
        report(a.output, results, arms)
        base.save(a.output/"ERRORS.json", errors)
        n = sum(map(len, results.values()))
        print(f"回放结束：{n}/{total}，失败 {len(errors)}", flush=True)
        if errors or n != total:
            raise SystemExit(1)
        base.save(a.output/"RUN_COMPLETE.json", dict(completed=n, expected=total, failures=0))


if __name__ == "__main__":
    main()
