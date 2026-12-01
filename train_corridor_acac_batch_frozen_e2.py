"""复用经过核验的 B0_SHARED 训练器，只切换乘客的步内反馈；四种子各 1,996,800 步。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import importlib
from pathlib import Path
from statistics import mean, stdev
import sys
import traceback


METHOD = "B0_BATCH_FROZEN"
BASELINE = "B0_SHARED"


def collector_type(b):
    class FrozenCollector(b.Collector):
        def collect(self, length, order_model):
            if order_model is not None or self.method != METHOD:
                raise AssertionError("此对照不包含排序器或新的信用头")
            np, torch = self.np, self.torch
            ticks = [[] for _ in self.lanes]
            for _ in range(length):
                for ln in self.lanes:
                    ln.begin_tick()
                v, anchors = self.tick_values(self.lanes)
                ah, ch = self.ah.cpu().numpy().copy(), self.ch.cpu().numpy().copy()
                records = [b.Minute(ln.index, ln.clock, ln.now, ah[i], ch[i], [],
                                    value=float(v[i]), anchor=anchors[i])
                           for i, ln in enumerate(self.lanes)]

                # 批次内所有观测在第一次提交前取得，保留各乘客的 OD 与焦点特征。
                snapshots = {ln.index: [(pid, ln.observation(pid)) for pid in ln.pending]
                             for ln in self.lanes}
                hp_start = self.ah[:, 0].clone()
                hp_carry = hp_start.clone()
                for q in range(max(map(len, snapshots.values()), default=0)):
                    offers = [(ln, *snapshots[ln.index][q]) for ln in self.lanes
                              if q < len(snapshots[ln.index])]
                    ix = [ln.index for ln, _, _ in offers]
                    # 原 draw 维护 Critic 历史并记录 old logp；只替换乘客 Actor 的输入历史。
                    self.ah[ix, 0] = hp_start[ix]
                    events = self.draw(0, offers)
                    if q == 0:
                        hp_carry[ix] = self.ah[ix, 0]
                    else:
                        clock = self.t(np.asarray([ln.clock for ln, _, _ in offers], np.float32))
                        hp_carry[ix] = self.actors[0].history.one(
                            self.t(np.stack([ev.obs for ev in events])), clock,
                            torch.ones(len(ix), dtype=torch.bool, device=self.device), hp_carry[ix])
                    for (ln, _, _), ev in zip(offers, events, strict=True):
                        ev.q = q
                        records[ln.index].passengers.append(ev)

                # 全部动作选出才提交；持久历史单独按 FIFO 写回，不把它当成采样条件。
                self.ah[:, 0] = hp_carry
                for ln, mt in zip(self.lanes, records, strict=True):
                    if mt.passengers:
                        for ev in mt.passengers:
                            ln.commit(ev.pid, ev.action)
                    else:
                        ln.commit(None, 0)

                offers = [(ln, None, ln.mid) for ln in self.lanes if ln.view.eligible()]
                for (ln, _, _), ev in zip(offers, self.draw(1, offers), strict=True):
                    records[ln.index].aircraft = ev
                for ln, mt in zip(self.lanes, records, strict=True):
                    air = mt.aircraft
                    mt.reward, mt.terminal, mt.trunc = ln.advance(air.action if air is not None else 0)
                    ticks[ln.index].append(mt)
                    if mt.terminal or mt.trunc:
                        ln.reset()
                        self.ah[ln.index] = 0
                        self.ch[ln.index] = 0
            return ticks, self.tick_values(self.lanes)[0]

    return FrozenCollector


def rebuild_with_frozen_actor(original):
    def rebuild(torch, np, t, history, data, role, k):
        h = original(torch, np, t, history, data, role, k)
        if role != 0 or k != "ah":
            return h
        # 原 packed GRU 仍计算 FIFO 持久轨迹。第二位及以后的乘客，从本分钟入口重算策略历史。
        clock = data["clock"]
        positions = np.arange(clock.shape[1])[None, :]
        first = np.ones(clock.shape, dtype=bool)
        first[:, 1:] = clock[:, 1:] != clock[:, :-1]
        start = np.maximum.accumulate(np.where(first, positions, 0), axis=1)
        i, j = np.nonzero((data["roles"] == 0) & (positions > start))
        if not len(i):
            return h
        prev = start[i, j] - 1
        carry = torch.where(t(prev[:, None] < 0), t(data[k][i, role]), h[t(i), t(prev.clip(min=0))])
        alternate = history.one(t(data["obs"][i, j]), t(clock[i, j]),
                                torch.ones(len(i), dtype=torch.bool, device=h.device), carry)
        # 写入的是独立动作分布需要的隐藏态，原持久轨迹仍保持可微。
        return h.index_put((t(i), t(j)), alternate)

    return rebuild


def replay_factory(b):
    original = b.replay

    def replay(env_type, cfg, rows, seed, method, bundle, np, torch):
        if method != METHOD:
            return original(env_type, cfg, rows, seed, method, bundle, np, torch)
        actors, norm, width, _, _ = bundle
        b.base.set_seed(seed, np, torch)
        lane = b.MinuteBatchLane(env_type(cfg, rows, "MAPPO"), 0)
        hp, ha = [torch.zeros(1, width) for _ in range(2)]
        t = torch.as_tensor
        yes = t([True])
        audit = Counter()

        def sample(actor, h):
            return int(torch.distributions.Categorical(logits=actor.head(h)).sample().item())

        try:
            with torch.no_grad():
                while not lane.env.done:
                    lane.begin_tick()
                    clock = t([lane.env.now // lane.env._ticks(cfg.decision_min) + 1])
                    frozen = [(pid, t(norm.normalize_obs(lane.observation(pid)[None])))
                              for pid in lane.pending]
                    audit["multi_passenger_minutes"] += len(frozen) > 1
                    audit["three_plus_passenger_minutes"] += len(frozen) > 2
                    ahs = [actors[0].history.one(x, clock, yes, hp) for _, x in frozen]
                    actions = [sample(actors[0], h) for h in ahs]
                    # B0 历史评估在没有机会时也抽一次，但动作无效且不更新 GRU。
                    if not frozen:
                        lane.commit(None, sample(actors[0], hp))
                    else:
                        hp = ahs[0]
                        for _, x in frozen[1:]:
                            hp = actors[0].history.one(x, clock, yes, hp)
                        for (pid, _), action in zip(frozen, actions, strict=True):
                            lane.commit(pid, action)
                        audit["passenger_events"] += len(frozen)
                    ax = t(norm.normalize_obs(lane.mid[None]))
                    ha = actors[1].history.one(ax, clock, t([lane.view.eligible()]), ha)
                    _, done, truncated = lane.advance(sample(actors[1], ha))
                    audit["physical_minutes"] += 1
                    if done or truncated:
                        break
            return dict(metrics=lane.env.metrics(), control=dict(lane.view.stat), audit=dict(audit))
        finally:
            lane.view.close()

    return replay


def baseline_rows(b, cli, common, bank):
    base = b.base
    folder = cli.historical_credit
    path = folder / "PROTOCOL.json"
    historical = base.read(path)
    digest = base.digest(path)
    if (historical.get("schema"), historical.get("line")) != ("corridor_acac_minute_batch_v1", "credit"):
        raise ValueError("指定的目录不是历史 B0 信用线")
    if not b.old.same_source(Path(b.__file__), historical["code_sha"]):
        raise ValueError("B0 源码与历史指纹不符；请使用当时训练目录内的 GRUFP32 版本")
    mismatches = [k for k, v in b.old.canonical(common).items() if historical.get(k) != v]
    if mismatches:
        raise ValueError(f"B0 训练合同字段不同，不能配对：{mismatches}")
    expected = {(name, seed) for name, role, _ in bank if role == "final" for seed in b.POLICY_SEEDS}
    result = {}
    for seed in b.SEEDS:
        cell = folder / "cells" / f"{BASELINE}__s{seed}"
        job = dict(protocol_sha=digest, method=BASELINE, seed=seed, steps=b.STEPS)
        if not (cell / "STATUS.json").is_file():
            raise FileNotFoundError(f"B0 配对种子未完整归档：{cell}")
        pointer = base.read(cell / "checkpoints" / f"{b.STEPS:09d}.json")
        _, _ = b.old.checked_pointer(cell, pointer, b.STEPS)
        status = base.read(cell / "STATUS.json")
        if (base.read(cell / "JOB.json") != job or status["job"] != job or
                status["real_steps"] != b.STEPS or
                status["evaluation_sha"] != base.digest(cell / "EVALUATION.json") or
                [r["rate"] for r in status["rates"]] != list(b.RATES)):
            raise ValueError(f"B0 完成记录或评估合同不一致：{cell}")
        for rate in b.RATES:
            for trace, ps in expected:
                row = base.read(cell / "pressure" / f"{rate:.1f}" / f"{trace}_{ps}.json")
                sig = row["signature"]
                if ((row["step"], row["rate"], row["trace"], row["policy_seed"]) !=
                    (b.STEPS, rate, trace, ps) or sig["job"] != job or
                        (sig["model_sha"], sig["norm_sha"]) != (pointer["model_sha"], pointer["norm_sha"])):
                    raise ValueError(f"B0 配对回放身份不一致：{seed}/{trace}/{ps}/{rate}")
        result[str(seed)] = dict(status, checkpoint=pointer)
    return result


def report(b, cli, historical, results, failures):
    pairs = {}
    for seed, status in results.items():
        control = historical[seed]
        cases = [dict(rate=x["rate"], sequential=y, frozen=x) for y, x in
                 zip(control["rates"], status["rates"], strict=True)]
        cases.append(dict(rate="burst_1x", sequential=control["burst_1x"], frozen=status["burst_1x"]))
        for x in cases:
            f, c = (x[key]["mean_att_min"] for key in ("frozen", "sequential"))
            x["delta_att_frozen_minus_sequential"] = f - c if None not in (f, c) else None
        pairs[seed] = cases
    by_rate = []
    for i, rate in enumerate((*b.RATES, "burst_1x")):
        values = [cases[i]["delta_att_frozen_minus_sequential"] for cases in pairs.values()]
        delta = [x for x in values if x is not None]
        by_rate.append(dict(rate=rate, train_seeds=len(values), comparable=len(delta),
                            paired_delta_mean=mean(delta) if delta else None,
                            paired_delta_sd=stdev(delta) if len(delta) > 1 else None,
                            frozen_wins=sum(x < 0 for x in delta)))
    b.base.save(cli.output / "SUMMARY.json", dict(paired=pairs, by_rate=by_rate, failures=failures))


def run(b, cli):
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    precision = b.credit_precision(torch)
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定的 CUDA 不可用，不自动切换设备")
    base, acac = b.base, b.old
    versions = dict(torch=str(torch.__version__), numpy=np.__version__, sb3=sb3.__version__, gymnasium=gym.__version__)
    cfg, original, bank, physical = acac.bank_for(cli, versions)
    args, _, vendor = base.harl_vendor(cli.harl_dir, np, torch)
    source_path = cli.acac_source / "PROTOCOL.json"
    source = base.read(source_path)
    if (source["schema"] != "acac_e2_legal_decision_event_mappo_v1" or source["base_protocol"] != physical
            or source["harl_args"] != acac.canonical(args) or source["harl_files"] != vendor
            or not acac.same_source(Path(acac.__file__), source["source_sha"])):
        raise ValueError("原 ACAC Full 来源与冻结合同不符")
    sources = b.source_cells(cli, source_path)
    burst = b.burst_trace(original, cli.burst_pairs, cli.burst_triples)
    common = dict(base_protocol_sha=base.digest(cli.base_output / "PROTOCOL.json"),
                  source_protocol_sha=base.digest(source_path), config=asdict(cfg),
                  references={s: {k: v for k, v in src.items() if k not in ("folder", "evaluation")}
                              for s, src in sources.items()},
                  train_source=acac.demand_sha(original), train_burst=acac.demand_sha(burst),
                  burst_pairs=cli.burst_pairs, burst_triples=cli.burst_triples, requests=len(burst),
                  eval_contract=physical["bank"], seeds=b.SEEDS, rates=b.RATES, marks=b.MARKS, steps=b.STEPS,
                  ppo=args, device=cli.device, versions=versions, credit_precision=precision,
                  env_source_sha=physical["environment_sha"], dispatch_sha=physical["dispatch_sha"])
    historical = baseline_rows(b, cli, common, bank)
    manifest = dict(common, schema="corridor_acac_frozen_batch_matched_b0_v1", method=METHOD,
                    code_sha=base.digest(Path(__file__)), b0_code_sha=base.digest(Path(b.__file__)),
                    b0_protocol_sha=base.digest(cli.historical_credit / "PROTOCOL.json"),
                    b0_evaluation={s: r["evaluation_sha"] for s, r in historical.items()},
                    retain_rollouts=cli.retain_rollouts,
                    change="乘客从批次入口观测及同一 GRU 采样，动作全定后固定 FIFO 提交并写回历史；其余沿用 B0")
    digest = b.contract(cli.output / "PROTOCOL.json", manifest)
    b.contract(cli.output / "DEMAND_BANK.json", dict(train_original=[asdict(r) for r in original],
               train=[asdict(r) for r in burst], **{n: [asdict(r) for r in rows] for n, _, rows in bank}))
    print(f"已核验 B0 四种子；新训练预算：{len(b.SEEDS) * b.STEPS:,} 真实步", flush=True)

    env_type, _ = acac.observed_env(gym, np, cfg)
    # 仅当前进程切换采样和策略历史重算；不改 B0 文件或其他实验入口。
    b.Collector, b.rebuild, b.replay = collector_type(b), rebuild_with_frozen_actor(b.rebuild), replay_factory(b)
    b.TRAIN = (*b.TRAIN, METHOD)
    results, failures = {}, []
    for seed in b.SEEDS:
        cell = cli.output / "cells" / f"{METHOD}__s{seed}"
        status_path = cell / "STATUS.json"
        job = dict(protocol_sha=digest, method=METHOD, seed=seed, steps=b.STEPS)
        try:
            b.guard(cli)
            b.contract(cell / "JOB.json", job)
            if status_path.is_file():
                status = base.read(status_path)
                if (status["job"] != job or status["real_steps"] != b.STEPS or
                        status["evaluation_sha"] != base.digest(cell / "EVALUATION.json")):
                    raise ValueError("本格完成文件身份不符")
            else:
                print(f"{cell.name}：开始或继续", flush=True)
                b.train(cli, cell, job, METHOD, seed, cfg, burst, env_type, sources[seed], args, np, torch)
                status = b.eval_cell(cli, cell, job, METHOD, cfg, bank, env_type, sources[seed], np, torch)
                base.save(status_path, status)
            results[str(seed)] = status
            print(f"{cell.name}：已完成评估；{len(results)}/{len(b.SEEDS)} 格", flush=True)
        except (KeyboardInterrupt, InterruptedError):
            raise
        except Exception:
            error = dict(seed=seed, error=traceback.format_exc())
            base.save(cell / "ERROR.json", error)
            print(error["error"], flush=True)
            failures.append(error)
        report(b, cli, historical, results, failures)
    if len(results) == len(b.SEEDS) and not failures:
        base.save(cli.output / "RUN_COMPLETE.json", dict(protocol_sha=digest, cells=len(results),
                  real_steps=sum(v["real_steps"] for v in results.values()), failures=0))
    return int(bool(failures))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("config", "train-trace", "harl-dir", "base-output", "acac-source", "historical-credit", "b0-code-dir", "output"):
        p.add_argument("--" + arg, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--allow-trusted-checkpoints", action="store_true")
    cli = p.parse_args()
    if not cli.allow_trusted_checkpoints:
        p.error("只允许加载本项目自有存档，请显式给出 --allow-trusted-checkpoints")
    for existing in (cli.base_output, cli.acac_source, cli.historical_credit, cli.b0_code_dir):
        if cli.output == existing or existing in cli.output.parents or cli.output in existing.parents:
            p.error("新输出目录与源代码或历史实验重叠")
    cli.burst_pairs, cli.burst_triples, cli.retain_rollouts = 60, 24, "final"
    sys.path.insert(0, str(cli.b0_code_dir))
    b = importlib.import_module("train_corridor_acac_batch_e2")
    if Path(b.__file__).resolve() != cli.b0_code_dir / "train_corridor_acac_batch_e2.py":
        raise ValueError("加载到的不是指定 B0 训练器")
    with b.base.lock_run(cli.output):
        try:
            return run(b, cli)
        except (KeyboardInterrupt, InterruptedError) as exc:
            print(f"已暂停，保留已完成的 rollout：{exc}", flush=True)
            return 130
        except Exception:
            b.base.save(cli.output / "RUN_ERROR.json", dict(error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    raise SystemExit(main())
