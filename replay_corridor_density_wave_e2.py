"""E2 零训练密度回放：同样 300 人，比较原轨迹与低—中—高—中—低的波形。"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean
import traceback

import train_corridor_acac_mappo_e2 as acac
import train_eval_corridor_uagmc_happo_mappo as base


PRIORITY = ("MAPPO", "HAPPO", "ACAC_FULL", "UAGMC_AIR")
PER_AIR = tuple(f"{m}_PER_AIRCRAFT" for m in PRIORITY[:3])
POLICY_SEEDS = (123, 124, 125)
WAVE_COUNTS = (36, 60, 108, 60, 36)


def wave(rows):
    rows = base.validate_requests(list(rows))
    lo, hi = rows[0].time_min, rows[-1].time_min
    if len(rows) != sum(WAVE_COUNTS) or hi <= lo:
        raise ValueError("时变轨迹要求原始 300 人且首末揭示时刻不同")
    bounds = [lo + (hi - lo) * k / 5 for k in range(5)] + [hi]
    out = []
    for phase, n in enumerate(WAVE_COUNTS):
        left, right = bounds[phase:phase+2]
        for j in range(n):
            # 首尾保留原时刻；其余请求放在各相位内部，不跨相位搬 OD 或改 ID。
            f = (0. if phase == 0 and j == 0 else
                 1. if phase == 4 and j == n-1 else (j + .5) / n)
            out.append(replace(rows[len(out)], time_min=left + (right-left) * f))
    return out, bounds


def phase_of(t, bounds):
    return sum(t >= end for end in bounds[1:-1])


def locate(cli, method, seed):
    if method in PER_AIR:
        root = cli.happo_per_output if method == "HAPPO_PER_AIRCRAFT" else cli.per_output
        return root / method / "cells" / f"{method}__s{seed}"
    if method == "ACAC_FULL":
        return cli.acac_source / "cells" / f"ACAC_FULL__s{seed}"
    root = (cli.uagmc_air_output or cli.base_output) if method == "UAGMC_AIR" else (
        cli.base_output if seed < 2103 else cli.transfer_output)
    return root / "cells" / f"E2__{method}__s{seed}"


@contextmanager
def bundle(cli, cfg, rows, method, folder, args, gym, np, torch):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    own = method.startswith("ACAC_FULL")
    per = method in PER_AIR
    backbone = method.removesuffix("_PER_AIRCRAFT")
    if per:
        from train_corridor_per_aircraft_e2 import make_lane
        factory = lambda trace: make_lane(gym, np, cfg, trace)
    else:
        ctor = acac.observed_env(gym, np, cfg)[0] if own else base.build_gym(gym, np)
        factory = lambda trace: ctor(cfg, trace, "MAPPO" if own else method)
    pointer = base.read(folder / "checkpoints" / f"{acac.STEPS:09d}.json")
    model_path, norm_path = acac.checked_pointer(folder, pointer, acac.STEPS)
    vec = DummyVecEnv([lambda: factory(rows)])
    norm = None
    try:
        norm = VecNormalize.load(str(norm_path), vec)
        norm.training = norm.norm_reward = False
        if method == "UAGMC_AIR":
            model = PPO.load(model_path, device="cpu")
            if (model.num_timesteps != acac.STEPS or model.observation_space != norm.observation_space
                    or model.action_space != norm.action_space):
                raise ValueError("UAGMC_AIR 的正式存档、归一化或双动作空间不一致")
            yield (factory, norm, model, None), pointer
            return
        state = torch.load(model_path, map_location="cpu", weights_only=False)
        if state["real_steps"] != acac.STEPS:
            raise ValueError("权重内部不是最终物理步")
        if "job" in state and state["job"] != base.read(folder / "JOB.json"):
            raise ValueError("权重与本格 JOB 不匹配")
        if own:
            Actor, _, width = acac.model_types(torch)
            actors = [Actor(norm.observation_space.shape[0], True).eval() for _ in range(2)]
            for actor, weights in zip(actors, state["weights"][:2], strict=True):
                actor.load_state_dict(weights)
        else:
            width = None
            actors, _, _ = base.build_pair(backbone, args, norm.observation_space,
                                           norm.action_space, torch.device("cpu"))
            weights = state["actors"] if "actors" in state else state["weights"][:2]
            for actor, w in zip(actors, weights, strict=True):
                actor.actor.load_state_dict(w)
                actor.prep_rollout()
        yield (factory, norm, actors, width), pointer
    finally:
        (norm if norm is not None else vec).close()


def play(cfg, rows, bounds, method, seed, loaded, args, np, torch):
    factory, norm, model, width = loaded
    base.set_seed(seed, np, torch)
    wrapper = factory(rows)
    per = method in PER_AIR
    uagmc = method == "UAGMC_AIR"
    v = wrapper.view if per else wrapper.env if uagmc else wrapper
    e = v.env
    zeros = np.zeros((1, args["recurrent_n"], args["hidden_sizes"][-1]), np.float32)
    ones = np.ones((1, 1), np.float32)
    hidden = [torch.zeros((1, width)) for _ in range(2)] if width else None

    @torch.no_grad()
    def pick(role, ob, valid, legal=None):
        obs = norm.normalize_obs(ob[None])
        if uagmc:
            return model.predict(obs, deterministic=False)[0][0]
        if hidden is not None:
            clock = e.now // e._ticks(cfg.decision_min) + 1
            hidden[role] = model[role].history.one(torch.from_numpy(obs), torch.tensor([clock]),
                                                   torch.tensor([valid]), hidden[role])
            logits = model[role].head(hidden[role])
            if legal is not None:
                logits = logits.masked_fill(~torch.tensor([legal]), -torch.inf)
            return int(torch.distributions.Categorical(logits=logits).sample().item())
        mask = None if legal is None else np.asarray([legal], np.float32)
        return int(model[role].get_actions(obs, zeros, ones, available_actions=mask)[0].item())

    minutes, prior_generated = [], 0
    try:
        x, _ = wrapper.reset(seed=123)
        while not e.done:
            t = e.now * cfg.tick_min
            pending = sum(p.state == "route" for p in e.passengers.values())
            # 沿用原压力回放的乘客逐人选择；只在最后一人之后刷新本分钟物理服务。
            for _ in range(max(0, pending - 1)):
                a = pick(0, x, True)
                dest = base.STATIONS[int(a[0]) if uagmc else a]
                e._route(v.focal(), dest)
                v.stat["route_" + dest] += 1
                x = v.observation()
            prior_dispatched = v.stat["air_dispatched"]
            generated = len(e.passengers)
            queue = sum(len(e.queue[s]) for s in e.dep)
            unfinished = generated - e.finished
            first = pick(0, x, pending > 0)
            atoms = 0
            if per:
                from train_corridor_per_aircraft_e2 import FINISH
                x, _, _, _, info = wrapper.step(first)
                legal_targets = len(e.targets())
                choices = 0
                while any(info["legal"]):
                    legal = info["legal"]
                    atoms += 1
                    choices += sum(legal) >= 2
                    x, _, _, _, info = wrapper.step(pick(1, x, True, legal))
                x, _, _, _, _ = wrapper.step(FINISH)
            else:
                x, r, done, trunc, info = v.step(int(first[0]) if uagmc else first)
                if r or done or trunc or info["physical_increment"] != 0:
                    raise AssertionError("乘客阶段不得提前推进分钟")
                legal_targets = len(e.targets())
                choices = int(legal_targets >= 2)
                atoms = int(legal_targets > 0)
                a = int(first[1]) if uagmc else pick(1, x, legal_targets > 0)
                x, _, _, _, _ = v.step(a)
            minutes.append(dict(minute=t, phase=phase_of(t, bounds) if t <= bounds[-1] else 5,
                                generated=generated-prior_generated, passenger_atoms=pending,
                                aircraft_opportunity=bool(atoms), aircraft_choice_atoms=choices,
                                aircraft_atoms=atoms, legal_aircraft_targets=legal_targets,
                                dispatched=v.stat["air_dispatched"]-prior_dispatched,
                                queue=queue, unfinished=unfinished))
            prior_generated = generated
        metrics = e.metrics()
        cohorts = []
        for k in range(5):
            ids = [r.id for r in rows if phase_of(r.time_min, bounds) == k]
            finished = [e.passengers[pid] for pid in ids if pid in e.passengers
                        and e.passengers[pid].state == "finished"]
            full = len(ids) == len(finished) and bool(ids)
            cohorts.append(dict(phase=k, planned=len(ids), finished=len(finished),
                att_min=mean(sum(p.phases.values()) for p in finished)*cfg.tick_min if full else None,
                awt_min=mean(p.phases["queue"]+p.phases["pad_wait"] for p in finished)*cfg.tick_min if full else None,
                last_finished_min=max(p.since for p in finished)*cfg.tick_min if full else None))
        last_peak = cohorts[2]["last_finished_min"]
        return dict(metrics=metrics, minutes=minutes, cohorts=cohorts,
                    peak_cohort_clear_after_min=None if last_peak is None else max(0., last_peak - bounds[3]))
    finally:
        wrapper.close()


def write_csv(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def export(out, records):
    summary, phase_rows, paired = [], [], []
    for (method, seed, trace, rng, profile), r in sorted(records.items()):
        ident = dict(method=method, train_seed=seed, trace=trace, policy_seed=rng, profile=profile)
        m = r["metrics"]
        mm = r["minutes"]
        summary.append(dict(**ident, att_min=m["mean_att_min"], completion=m["completion"],
            finished=m["finished"], planned=m["planned"], person_min_per_generated=m["fixed_cutoff_cost_min"],
            peak_clear_min=r["peak_cohort_clear_after_min"], minutes=len(mm)))
        for k in range(6):
            window = [x for x in mm if x["phase"] == k]
            phase_rows.append(dict(**ident, phase=k+1, ticks=len(window),
                arriving=sum(x["generated"] for x in window),
                passenger_opportunities=sum(x["passenger_atoms"] > 0 for x in window),
                aircraft_opportunities=sum(x["aircraft_opportunity"] for x in window),
                aircraft_choices=sum(x["aircraft_choice_atoms"] > 0 for x in window),
                multi_passenger=sum(x["passenger_atoms"] >= 2 for x in window),
                multi_passenger_multi_dispatch=sum(x["passenger_atoms"] >= 2 and x["dispatched"] >= 2
                                                   for x in window),
                both_opportunities=sum(x["passenger_atoms"] > 0 and x["aircraft_opportunity"] for x in window),
                both_choices=sum(x["passenger_atoms"] > 0 and x["aircraft_choice_atoms"] > 0 for x in window),
                neither_opportunity=sum(x["passenger_atoms"] == 0 and not x["aircraft_opportunity"] for x in window),
                aircraft_dispatch=sum(x["dispatched"] for x in window),
                peak_queue=max((x["queue"] for x in window), default=None),
                mean_unfinished=mean(x["unfinished"] for x in window) if window else None,
                cohort_att_min=r["cohorts"][k]["att_min"] if k < 5 else None,
                cohort_awt_min=r["cohorts"][k]["awt_min"] if k < 5 else None))
        if profile == "wave":
            other = records.get((method, seed, trace, rng, "original"))
            if other:
                normal, pulse = other["metrics"]["mean_att_min"], m["mean_att_min"]
                paired.append(dict(method=method, train_seed=seed, trace=trace, policy_seed=rng,
                    original_att_min=normal, wave_att_min=pulse,
                    wave_minus_original_min=pulse-normal if None not in (normal, pulse) else None))
    write_csv(out / "EPISODES.csv", summary)
    write_csv(out / "PHASES.csv", phase_rows)
    write_csv(out / "PAIRED.csv", paired)


def run(cli):
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    versions = dict(torch=str(torch.__version__), numpy=np.__version__, sb3=sb3.__version__, gymnasium=gym.__version__)
    cfg, _, bank, original = acac.bank_for(cli, versions)
    transfer = base.read(cli.transfer_output / "PROTOCOL.json")
    if transfer["source_protocol"] != original:
        raise ValueError("补训模型引用的 E2 合同不匹配")
    args, _, vendor = base.harl_vendor(cli.harl_dir, np, torch)
    finals = {name: (rows, *wave(rows)) for name, role, rows in bank if role == "final"}
    plan = [(method, seed) for method in cli.methods
            for seed in (acac.SEEDS[:2] if method == "UAGMC_AIR" else acac.SEEDS)]
    manifest = acac.canonical(dict(schema="e2_density_wave_replay_v1", source=original, versions=versions,
        code={Path(f).name: base.digest(Path(f)) for f in (__file__, acac.__file__, base.__file__)},
        plan=plan, policy_seeds=POLICY_SEEDS, wave_counts=WAVE_COUNTS, training_steps=0,
        rng="相同评估种子，调用次数变化时不保证逐动作随机数耦合",
        traces={n: dict(bounds=b, original_sha=acac.demand_sha(o), wave_sha=acac.demand_sha(w))
                for n, (o, w, b) in finals.items()}))
    path = cli.output / "PROTOCOL.json"
    if path.exists() and base.read(path) != manifest:
        raise ValueError("回放合同不同；请换新输出目录")
    base.save(path, manifest)
    protocol_sha = base.digest(path)
    base.save(cli.output / "DEMAND_BANK.json", {n: dict(bounds=b, original=[asdict(r) for r in o],
        wave=[asdict(r) for r in w]) for n, (o, w, b) in finals.items()})
    expected = len(plan) * len(finals) * len(POLICY_SEEDS) * 2
    results, errors = {}, {}

    def report():
        export(cli.output, results)
        base.save(cli.output / "PROGRESS.json", dict(completed=len(results), expected=expected, errors=errors))

    print(f"开始零训练回放：{expected} 回合", flush=True)
    for method, seed in plan:
        try:
            folder = locate(cli, method, seed)
            job = base.read(folder / "JOB.json")
            status = base.read(folder / "STATUS.json")
            if (job["method"], job["seed"], status["evaluated_through_final"], status["real_steps"]) != (
                    method, seed, True, acac.STEPS):
                raise ValueError(f"缺少本方法正式完成记录：{folder}")
            if method in PRIORITY[:2] and (job["harl_args"], job["harl_files"]) != (acac.canonical(args), vendor):
                raise ValueError("HARL 合同不匹配")
            with bundle(cli, cfg, next(iter(finals.values()))[0], method, folder, args, gym, np, torch) as (loaded, ptr):
                signature = [protocol_sha, ptr["model_sha"], ptr["norm_sha"]]
                for name, (control, pulse, bounds) in finals.items():
                    for rng in POLICY_SEEDS:
                        for profile, rows in (("original", control), ("wave", pulse)):
                            if (cli.output / "STOP_REQUESTED").exists():
                                raise InterruptedError("回合边界暂停")
                            dest = cli.output / "episodes" / method / f"s{seed}" / f"{name}_{rng}_{profile}.json"
                            if dest.is_file():
                                entry = base.read(dest)
                                if entry["signature"] != signature:
                                    raise ValueError(f"已有回放的签名不一致：{dest}")
                            else:
                                entry = dict(signature=signature, result=play(cfg, rows, bounds, method, rng,
                                                                               loaded, args, np, torch))
                                base.save(dest, entry)
                                print(f"{method}/s{seed}/{name}/{rng}/{profile} 完成，"
                                      f"ATT={entry['result']['metrics']['mean_att_min']}", flush=True)
                            results[method, seed, name, rng, profile] = entry["result"]
        except (KeyboardInterrupt, InterruptedError):
            report()
            return 130
        except Exception:
            errors[f"{method}__s{seed}"] = traceback.format_exc()
            print(errors[f"{method}__s{seed}"], flush=True)
        report()
    if len(results) == expected and not errors:
        base.save(cli.output / "RUN_COMPLETE.json", dict(completed=expected, training_steps=0, failures=0))
        return 0
    return 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "train-trace", "harl-dir", "base-output", "transfer-output", "acac-source", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--uagmc-air-output", type=Path)
    p.add_argument("--per-output", type=Path)
    p.add_argument("--happo-per-output", type=Path)
    p.add_argument("--methods", nargs="+", choices=(*PRIORITY, *PER_AIR), default=PRIORITY)
    p.add_argument("--allow-trusted-checkpoints", required=True, action="store_true")
    cli = p.parse_args()
    for key, val in vars(cli).items():
        if isinstance(val, Path):
            setattr(cli, key, val.resolve())
    sources = (cli.base_output, cli.transfer_output, cli.acac_source, cli.uagmc_air_output,
               cli.per_output, cli.happo_per_output)
    if any(source and (source == cli.output or source in cli.output.parents or cli.output in source.parents)
           for source in sources):
        p.error("输出与只读历史模型目录重叠")
    if len(set(cli.methods)) != len(cli.methods):
        p.error("方法不能重复")
    if any(m in (PER_AIR[0], PER_AIR[2]) for m in cli.methods) and not cli.per_output:
        p.error("逐架 MAPPO / ACAC 需指定 --per-output")
    if PER_AIR[1] in cli.methods and not cli.happo_per_output:
        p.error("逐架 HAPPO 需指定 --happo-per-output")
    with base.lock_run(cli.output):
        return run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
