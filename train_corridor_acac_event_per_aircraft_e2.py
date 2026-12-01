"""E2：冻结 ACAC 事件版 v2 Full，仅将飞机动作从批次优先级改为逐架选站。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import statistics
import traceback

import train_corridor_acac_event_e2_v2 as event


base = event.base
OriginalLane = event.Lane
SOURCE_SHA = "6067bbb85f0c72d686dba0cef595851b62ee08a99bc31116e095eddb8ff1f2b9"
METHOD = "ACAC_EVENT_FULL_PER_AIRCRAFT"


class PerAircraftLane(OriginalLane):
    """保留原触发条件、乘客路径与计量点，只展开原本的一次飞机批次动作。"""

    def reset(self):
        super().reset()
        self.batch = None
        self.aircraft_id = None

    def snapshot(self):
        return dict(super().snapshot(), batch=self.batch, aircraft_id=self.aircraft_id)

    def restore(self, state):
        super().restore(state)
        self.batch, self.aircraft_id = state["batch"], state["aircraft_id"]

    def _pick(self):
        e = self.env
        batch = self.batch
        while batch["cursor"] < len(batch["ids"]):
            pid = batch["ids"][batch["cursor"]]
            batch["cursor"] += 1
            plane = e.planes[pid]
            mask = tuple(batch["remaining"].get(s, 0) > 0 and e._can_return(plane, s)
                         for s in base.STATIONS)
            if any(mask):
                self.aircraft_id = pid
                return mask
        self.aircraft_id = None
        return None

    def offer(self, role, passenger, mask, obs, pieces):
        if role == 0:
            return super().offer(role, passenger, mask, obs, pieces)
        # 父类已通过原始事件触发门。按原执行器的飞机顺序和需求账本展开。
        if self.batch is not None:
            raise RuntimeError("飞机批次尚未结束")
        e = self.env
        self.batch = dict(tick=e.now, ids=tuple(p.id for p in e._return_planes()), cursor=0,
                          remaining={s: len(e.queue[s]) for s in e.dep}, atoms=0)
        self.air_tick = e.now
        individual = self._pick()
        if individual is None:
            raise RuntimeError("批次触发后没有任何合法的逐架动作")
        self.view.stat["air_batches"] += 1
        return self._air_offer(individual, obs, pieces)

    def _air_offer(self, mask, obs, pieces):
        return dict(super().offer(1, None, mask, obs, pieces), aircraft=self.aircraft_id)

    def next(self):
        if self.pending is not None:
            raise RuntimeError("上一个动作尚未提交")
        if self.batch is not None:
            e = self.env
            if e.now != self.batch["tick"]:
                raise RuntimeError("飞机批次不得推进物理时钟")
            mask = self._pick()
            if mask is not None:
                focal = e.passengers.get(self.focal_id)
                obs = self.view.observation(post=True, focal=focal)
                # 后续动作看到已预约的资源；没有新的物理人时或时间位移。
                return self._air_offer(mask, obs, [])
            self.view.stat["multi_aircraft_batches"] += self.batch["atoms"] >= 2
            self.batch = None
            # 旧优先级批次和逐架接口均在整批派机完成后清算当前时刻事件。
            e._drain()
            self.air_signature = self.signature(e.targets())
        return super().next()

    def act(self, a):
        if self.pending is None or self.pending[0] == 0:
            return super().act(a)
        _, _, mask = self.pending
        if self.batch is None or self.aircraft_id is None or not 0 <= a < len(mask) or not mask[a]:
            raise RuntimeError("逐架调机只能提交当前飞机的合法目标")
        e = self.env
        if self.batch["tick"] != e.now:
            raise RuntimeError("飞机派发时间与批次不一致")
        self.pending = None
        pid = self.aircraft_id
        self.aircraft_id = None
        dest = base.STATIONS[a]
        status = e._dispatch(e.planes[pid], dest)
        stat = self.view.stat
        stat["air_decisions"] += 1
        stat["air_multi_target"] += sum(mask) >= 2
        stat["requested_" + dest] += 1
        stat["applied_" + dest] += 1
        self.batch["atoms"] += 1
        if status == "reserved":
            remaining = self.batch["remaining"]
            remaining[dest] = max(0, remaining[dest] - e.cfg.seats)
            stat["air_dispatched"] += 1
            stat["executed_" + dest] += 1
            stat["air_requested_executed"] += 1
        elif status == "charging":
            stat["air_charge_only"] += 1
        else:
            raise RuntimeError(f"掩码通过后仍出现不可行派发：{status}")
        if e.now != self.batch["tick"]:
            raise RuntimeError("逐架预约推进了物理时钟")
        return dict(requested=dest, applied=dest, available=[s for s, yes in zip(base.STATIONS, mask) if yes],
                    dispatch=[dict(aircraft=pid, destination=dest, status=status, fallback=None)],
                    fallback=None)


def report(root, runs, failures):
    result = event.summarize({METHOD: runs})
    rates = result["by_method_rate_seed"][METHOD]
    means = {}
    if len(runs) == len(event.SEEDS):
        for rate, rows in rates.items():
            att = [row["mean_att_min"] for row in rows.values()]
            means[rate] = dict(att_min=statistics.mean(att) if None not in att else None,
                               att_seed_sd_min=statistics.stdev(att) if None not in att else None,
                               completion=statistics.mean(row["completion"] for row in rows.values()))
    base.save(root / "SUMMARY.json", dict(result, four_seed_means=means, failures=failures,
                                          completed=len(runs)))


def run_cells(cli, pf, cfg, rows, bank, args, gym, np, torch):
    runs, failures = {}, {}
    for seed in event.SEEDS:
        if (cli.output / "STOP_REQUESTED").exists():
            report(cli.output, runs, failures)
            return 130
        cell = cli.output / "cells" / f"{METHOD}__s{seed}"
        job = dict(contract=base.digest(pf), method="FULL", variant=METHOD, seed=seed)
        jf, status, evaluation = (cell / f for f in ("JOB.json", "STATUS.json", "EVALUATION.json"))
        try:
            if jf.exists() and base.read(jf) != job:
                raise RuntimeError("已有训练格与本次合同不符")
            base.save(jf, job)
            if status.exists():
                done = base.read(status)
                if (done.get("job") != job or done.get("real_steps") != event.STEPS
                        or not done.get("evaluated_through_final")
                        or done.get("evaluation_sha") != base.digest(evaluation)):
                    raise RuntimeError("完成标记与评估文件不符")
                data = base.read(evaluation)["rows"]
                print(f"{cell.name}：已完成，复用本组结果", flush=True)
            else:
                print(f"{cell.name}：开始或继续训练", flush=True)
                train_coll = event.train_cell(cli, "FULL", seed, cell, job, gym, np, torch, cfg, rows, args)
                del train_coll
                eval_coll, _ = event.seed_models(torch, cfg, gym, np, rows, "FULL", "cpu", args, 1)
                data = []
                for mark in event.MARKS:
                    print(f"{cell.name}：回放 checkpoint {mark:,}", flush=True)
                    data.extend(event.replay(cli, cell, job, mark, eval_coll, bank, np, torch))
                del eval_coll
                base.save(evaluation, dict(rows=data))
                base.save(status, dict(job=job, real_steps=event.STEPS, evaluated_through_final=True,
                                       evaluation_sha=base.digest(evaluation)))
                print(f"{cell.name}：训练和五档评估完成", flush=True)
            runs[seed] = data
        except (InterruptedError, KeyboardInterrupt):
            print(f"{cell.name}：暂停，保留上次存档", flush=True)
            report(cli.output, runs, failures)
            return 130
        except Exception:
            failures[cell.name] = traceback.format_exc()
            print(failures[cell.name], flush=True)
            base.save(cell / "ERROR.json", dict(job=job, error=failures[cell.name]))
        report(cli.output, runs, failures)
    if failures:
        return 1
    base.save(cli.output / "RUN_COMPLETE.json",
              dict(method=METHOD, cells=len(runs), real_steps=len(runs) * event.STEPS,
                   rates=event.RATES, protocol_sha=base.digest(pf)))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "train-trace", "base-output", "harl-dir", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", choices=("cuda",), default="cuda")
    cli = p.parse_args()
    cli.output, root = cli.output.resolve(), cli.base_output.resolve()
    if cli.output == root or root in cli.output.parents or cli.output in root.parents:
        p.error("派生实验不得写进原基线目录或其上层")
    if not event.same_source(Path(event.__file__), SOURCE_SHA):
        p.error("本机 v2 训练源码与 83.34 分钟对照的归档源码不一致")
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        p.error("正式训练要求 CUDA 且只允许显式暴露一张 GPU")
    versions = dict(torch=str(torch.__version__), gymnasium=gym.__version__, numpy=np.__version__,
                    sb3=sb3.__version__)
    cfg, rows, bank, reference = event.bank_for(cli, versions)
    args, _, harl = base.harl_vendor(cli.harl_dir.resolve(), np, torch)
    if tuple(args[k] for k in ("n_rollout_threads", "episode_length", "gamma", "gae_lambda",
                               "actor_num_mini_batch", "critic_num_mini_batch", "ppo_epoch")) != (
                                   event.LANES, event.LENGTH, .99, .95, 20, 20, 5):
        p.error("训练规格与冻结 v2 不一致")
    manifest = event.canonical(dict(
        revision="acac_event_per_aircraft_e2_v1", method=METHOD, entry_sha=base.digest(Path(__file__)),
        original_entry_sha=SOURCE_SHA, config_sha=base.digest(cli.config), trace_sha=base.digest(cli.train_trace),
        reference=reference, harl_commit=base.HARL_COMMIT, harl=harl, args=args, runtime=versions,
        seeds=event.SEEDS, steps_per_cell=event.STEPS, marks=event.MARKS, rates=event.RATES,
        aircraft="保留事件触发门；在同 tick 依次提交每架飞机的合法站点，整批后清算物理事件",
        learning="完全复用 v2 FULL：事件 GRU、时间编码、注意力 Critic、Macro-GAE、PopArt 和 PPO",
        evaluation_device="cpu"))
    with base.lock_run(cli.output):
        pf = cli.output / "PROTOCOL.json"
        if pf.exists():
            if base.read(pf) != manifest:
                p.error("已有输出绑定另一合同，换新目录")
        elif any(item.name not in {"matrix.lock", "logs"} for item in cli.output.iterdir()):
            p.error("目录存在非本实验文件，不覆盖")
        else:
            base.save(pf, manifest)
        base.save(cli.output / "DEMAND_BANK.json",
                  dict(train=[asdict(r) for r in rows], **{n: [asdict(r) for r in rs] for n, _, rs in bank}))
        # 只在本进程的独立入口注入 Lane；不修改原 v2 文件、验收记录或已有 checkpoint。
        event.Lane = PerAircraftLane
        try:
            return run_cells(cli, pf, cfg, rows, bank, args, gym, np, torch)
        finally:
            event.Lane = OriginalLane


if __name__ == "__main__":
    raise SystemExit(main())
