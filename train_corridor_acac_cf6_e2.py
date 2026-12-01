"""走廊 E2：历史拆分与反事实选站六组对照；不修改原物理或训练入口。"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, replace
import itertools
import math
from pathlib import Path
import pickle
import shutil
import time
import traceback

import train_corridor_acac_mappo_e2 as old
import train_eval_corridor_uagmc_happo_mappo as base
from corridor_env import validate_requests


SEEDS, RATES = old.SEEDS, old.RATES
STEPS, STATIONS = old.STEPS, base.STATIONS
NATIVE_MODEL_TYPES = old.model_types
LANES = {
    "A": ("HF2", "CF_DELTA", "HF2_CF_RANK"),
    "B": ("CF_RANK", "HF0", "CF_GATE"),
}
LABEL_POLICY_SEEDS = (7101, 7102)
EVAL_POLICY_SEEDS = (123, 124, 125)
TIE = 0.05  # 标签单位：折扣人时除以本回合乘客总数；很接近的站不强行分胜负。
OD_HISTORY = tuple(f * 28 + i for f in range(6) for i in range(4))
OD_NOW = tuple(range(168, 172))
TDM_START = 168 + 4 + 38
OBJECT_FIELDS = OD_NOW + tuple(TDM_START + 5 * i + j for i in range(3) for j in (0, 1, 3, 4)) + (base.PACK - 1,)


def head_types(torch):
    nn = torch.nn

    class CounterfactualHead(nn.Module):
        # 两种学习目标共享大小、输入、初始化、优化器和训练样本。
        def __init__(self, dim):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(dim, 32), nn.Tanh(), nn.Linear(32, len(STATIONS)))

        def forward(self, x):
            return self.net(x)

    return CounterfactualHead


def hf2_types(torch):
    Actor, Critic, width = NATIVE_MODEL_TYPES(torch)
    History = type(Actor(1, True).history)
    nn = torch.nn
    # 构造类型时的探测模块不应改变实际 Actor/Critic 的初始化随机流。
    class SplitHistory(History):
        def __init__(self, dim, te):
            super().__init__(dim, te)
            if dim != base.PACK + 8:
                raise ValueError("HF-2 的显式字段索引不适用于当前观测布局")
            mask = torch.ones(dim)
            mask[list(OD_HISTORY + OBJECT_FIELDS)] = 0
            self.register_buffer("physical_mask", mask, persistent=False)
            self.object_stem = nn.Linear(len(OBJECT_FIELDS), width)
            nn.init.xavier_uniform_(self.object_stem.weight)
            nn.init.zeros_(self.object_stem.bias)

        def features(self, x, clock):
            # 历史帧仅保留物理字段；当前 OD、依赖焦点的 TDM 和有效标志独立映射后融合。
            physical = super().features(x * self.physical_mask, clock)
            focal = self.object_stem(x[..., list(OBJECT_FIELDS)])
            return physical + torch.nn.functional.leaky_relu(focal)

    class SplitActor(Actor):
        def __init__(self, dim, te):
            super().__init__(dim, te)
            # 共用网络保持与 Full 一致的初始化顺序；额外分支不消耗飞机或 Critic 的随机流。
            original = self.history
            with torch.random.fork_rng(devices=[]):
                self.history = SplitHistory(dim, te)
            missing, extra = self.history.load_state_dict(original.state_dict(), strict=False)
            if set(missing) != {"object_stem.weight", "object_stem.bias"} or extra:
                raise RuntimeError("共用历史层参数与 ACAC Full 不兼容")

    created = 0

    def actor_for_role(dim, te):
        nonlocal created
        # 旧入口固定按 Passenger、Aircraft 构造两个 Actor；仅 Passenger 改表示。
        created += 1
        if created > 2:
            raise RuntimeError("旧 Actor 构造次数改变，不能继续依赖原角色顺序")
        return (SplitActor if created == 1 else Actor)(dim, te)

    return actor_for_role, Critic, width


def build_hf2_types(torch):
    with torch.random.fork_rng(devices=[]):
        return hf2_types(torch)


def ensure_contract(path, payload):
    payload = old.canonical(payload)
    if path.is_file():
        if base.read(path) != payload:
            raise ValueError(f"已有运行合同不同，请新建输出目录：{path}")
    else:
        base.save(path, payload)
    return payload


def guard(root):
    if (root / "STOP_REQUESTED").exists() or shutil.disk_usage(root).free < 5 * 2**30:
        raise InterruptedError("已请求暂停或磁盘低于 5 GiB；保留已写出的进度")


def await_file(cli, path):
    if path.is_file():
        return
    deadline = time.monotonic()+cli.wait_seconds
    print(f"等待队列 B 的只读产物：{path}", flush=True)
    while not path.is_file() and time.monotonic() < deadline:
        guard(cli.output)
        time.sleep(2)
    if not path.is_file():
        raise FileNotFoundError(f"队列 B 尚未生成产物，请检查 B 日志后用同一目录恢复：{path}")


def source_cell(root, seed):
    return root / "cells" / f"ACAC_FULL__s{seed}"


def checkpoint(folder):
    p = base.read(folder / "checkpoints" / f"{STEPS:09d}.json")
    if p["real_steps"] != STEPS:
        raise ValueError(f"不是最终检查点：{folder}")
    return p, *old.checked_pointer(folder, p, STEPS)


def load_policy(torch, folder, expected_job, hf2=False):
    p, weights, norm_path = checkpoint(folder)
    # 仅加载已验证合同和哈希的自有实验存档；不应传入第三方 pickle。
    state = torch.load(weights, map_location="cpu", weights_only=False)
    if (state["real_steps"], state["job"]) != (STEPS, expected_job):
        raise ValueError(f"检查点身份不符：{folder}")
    with norm_path.open("rb") as f:
        norm = pickle.load(f)
    norm.training = norm.norm_reward = False
    factory = build_hf2_types(torch) if hf2 else old.model_types(torch)
    actor, _, width = factory
    models = [actor(norm.observation_space.shape[0], True).eval() for _ in range(2)]
    for model, weight in zip(models, state["weights"][:2], strict=True):
        model.load_state_dict(weight)
    return models, norm, width, p


def pressure(rows, rate):
    first = min(r.time_min for r in rows)
    return validate_requests([replace(r, time_min=first+(r.time_min-first)/rate) for r in rows])


class Replay:
    """同一回放只通过现有 _route/step 提交；提前处理同分钟的前 N-1 人，最后一人走原接口。"""

    def __init__(self, env_type, cfg, policy, np, torch, head=None, feature_norm=None, gate=None, gated=False):
        self.env_type, self.cfg = env_type, cfg
        self.actors, self.norm, self.width, self.pointer = policy
        self.np, self.torch = np, torch
        self.head, self.feature_norm, self.gate, self.gated = head, feature_norm, gate, gated

    def features(self, obs):
        return self.feature_norm.normalize_obs(obs[None])[0]

    def reset(self, rows, seed):
        base.set_seed(seed, self.np, self.torch)
        env = self.env_type(self.cfg, rows, "MAPPO")
        obs, _ = env.reset(seed=123)
        hidden = [self.torch.zeros((1, self.width)) for _ in range(2)]
        return env, obs, hidden

    def act(self, env, obs, hidden):
        torch = self.torch
        role, legal = env.phase, env.eligible()
        minute = env.env.now // env.env._ticks(self.cfg.decision_min) + 1
        normal = torch.from_numpy(self.norm.normalize_obs(obs[None]))
        actor = self.actors[role]
        hidden[role] = actor.history.one(normal, torch.tensor([minute]), torch.tensor([legal]), hidden[role])
        return int(torch.distributions.Categorical(logits=actor.head(hidden[role])).sample())

    def apply(self, env, action, extra):
        if extra:
            station = STATIONS[action]
            env.env._route(env.focal(), station)
            env.stat["route_"+station] += 1
            return env.observation(), 0.
        return env.step(action)[:2]

    def next(self, env, obs, hidden, extra, counters, on_passenger=None):
        role = env.phase
        p = env.focal() if role == 0 else None
        a = self.act(env, obs, hidden)
        if p is not None:
            counters["passenger_decisions"] += 1
            if on_passenger:
                on_passenger(env, obs, hidden, a, extra, p)
            if self.head is not None:
                scores = self.head(self.torch.from_numpy(self.features(obs)))
                selected = int(scores.argmax())
                margin = float(scores[selected]-scores[a])
                if selected != a and (not self.gated or self.gate is not None and margin >= self.gate):
                    a = selected
                    counters["overrides"] += 1
        return self.apply(env, a, extra)

    def follow(self, env, obs, hidden, gamma=1., on_passenger=None):
        discounted, ticks, batched = 0., 0, 0
        counters = dict(passenger_decisions=0, overrides=0)
        while not env.env.done:
            if env.phase == 0:
                n = sum(p.state == "route" for p in env.env.passengers.values())
                batched += int(n > 1)
                for _ in range(max(0, n-1)):
                    obs, r = self.next(env, obs, hidden, True, counters, on_passenger)
                    if r:
                        raise RuntimeError("批内乘客动作不应产生物理奖励")
            role = env.phase
            obs, r = self.next(env, obs, hidden, False, counters, on_passenger)
            if role == 1:
                discounted += gamma ** ticks * r
                ticks += 1
            elif r:
                raise RuntimeError("乘客阶段不应产生物理奖励")
        return env.env.metrics(), discounted, dict(counters, batched_minutes=batched, physical_steps=ticks)

    def episode(self, rows, seed, on_passenger=None):
        env, obs, hidden = self.reset(rows, seed)
        try:
            return self.follow(env, obs, hidden, on_passenger=on_passenger)
        finally:
            env.close()


def check_clone(env, copy_env):
    a, b = env.env, copy_env.env
    if (a is b or a.now != b.now or a.area_ticks != b.area_ticks
            or len(a._events) != len(b._events)):
        raise RuntimeError("反事实克隆的物理状态或事件数量不一致")
    for src, dst in zip(a._events, b._events, strict=True):
        if (src[:2] != dst[:2] or src[2].__name__ != dst[2].__name__
                or getattr(dst[2], "__self__", None) is not b):
            raise RuntimeError("事件回调没有正确克隆")
        for u, v in zip(src[3], dst[3], strict=True):
            if hasattr(u, "req") and (v is u or v is not b.passengers[u.req.id]):
                raise RuntimeError("克隆事件仍引用原乘客")
            if type(u).__name__ == "Aircraft" and (v is u or v is not b.planes[u.id]):
                raise RuntimeError("克隆事件仍引用原飞机")


def label_run(replay, rows, seed, count, gamma, root):
    torch, np = replay.torch, replay.np
    # 均匀覆盖回合，只按序号取样，不按观测到的收益挑状态。
    chosen = set(np.linspace(0, len(rows)-1, count, dtype=int).tolist())
    records, index = [], 0

    def visit(env, obs, hidden, action, extra, p):
        nonlocal index
        current = index
        index += 1
        if current not in chosen:
            return
        guard(root)
        snap = copy.deepcopy(env)
        check_clone(env, snap)
        rng = base.rng_snapshot(np, torch)
        costs, factual, branch_minutes = [], None, 0
        try:
            for dest in range(len(STATIONS)):
                base.rng_restore(rng, "cpu", np, torch)
                branch = copy.deepcopy(snap)
                ob, r = replay.apply(branch, dest, extra)
                if r:
                    raise RuntimeError("选站分支错误地推进了物理时钟")
                m, team_return, audit = replay.follow(branch, ob, [h.clone() for h in hidden], gamma)
                costs.append(-team_return/len(rows))
                branch_minutes += audit["physical_steps"]
                if dest == action:
                    factual = m["fixed_cutoff_cost_min"]
                branch.close()
        finally:
            base.rng_restore(rng, "cpu", np, torch)
            snap.close()
        records.append(dict(x=replay.features(obs).tolist(), costs=costs, action=action,
                            pid=p.req.id, ordinal=current, factual_cost=factual,
                            branch_minutes=branch_minutes))

    m, _, _ = replay.episode(rows, seed, visit)
    if len(records) != len(chosen) or any(not math.isclose(r["factual_cost"], m["fixed_cutoff_cost_min"],
                                                         abs_tol=1e-10) for r in records):
        raise RuntimeError("反事实原动作分支未复现同一回合，或标签组未完整生成")
    return records


def label_bank(cli, replay, rows, seed, signature, gamma, generate):
    paths = [cli.output / "labels" / f"s{seed}_r{s}.json" for s in LABEL_POLICY_SEEDS]
    all_rows, shas = [], []
    for s, p in zip(LABEL_POLICY_SEEDS, paths, strict=True):
        key = dict(signature, optimizer_seed=seed, policy_seed=s, anchors=cli.anchors, gamma=gamma)
        if not p.is_file():
            if not generate:
                await_file(cli, p)
            else:
                rows0 = label_run(replay, rows, s, cli.anchors, gamma, cli.output)
                base.save(p, dict(key=key, rows=rows0, branches=3*len(rows0),
                                  branch_minutes=sum(r["branch_minutes"] for r in rows0)))
                print(f"s{seed} 配对标签回合 {s} 完成：{len(rows0)} 个状态", flush=True)
        d = base.read(p)
        if d["key"] != key or len(d["rows"]) != cli.anchors:
            raise ValueError(f"标签缓存合同不同或不完整：{p}")
        all_rows.extend(d["rows"])
        shas.append(base.digest(p))
    return all_rows, shas


def rank_validation(cli, replay, bank, seed, signature, gamma, generate):
    # 和门槛校准轨迹分开；不参与拟合，也绝不使用最终评估需求。
    name, trace = [(name, t) for name, role, t in bank if role == "validation"][2]
    path = cli.output / "labels" / f"validation_s{seed}.json"
    key = dict(signature, trace=name, rate=1.4, policy_seed=126, anchors=12, gamma=gamma)
    if not path.is_file():
        if generate:
            data = label_run(replay, pressure(trace, 1.4), 126, 12, gamma, cli.output)
            base.save(path, dict(key=key, rows=data, branches=3*len(data),
                                 branch_minutes=sum(r["branch_minutes"] for r in data)))
        else:
            await_file(cli, path)
    saved = base.read(path)
    if saved["key"] != key or len(saved["rows"]) != 12:
        raise ValueError(f"反事实排序验证缓存合同不符：{path}")
    return saved["rows"], base.digest(path)


def validate_head(torch, head, rows):
    xs = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    ys = torch.tensor([r["costs"] for r in rows], dtype=torch.float32)
    pred = head(xs)
    best = ys.min(dim=1).values
    orig = torch.tensor([r["action"] for r in rows])
    regret = ys.gather(1, pred.argmax(dim=1, keepdim=True))[:, 0]-best
    baseline = ys.gather(1, orig[:, None])[:, 0]-best
    hits = int((regret <= TIE).sum())
    decisive, matches = 0, 0
    for i, j in itertools.combinations(range(len(STATIONS)), 2):
        d = ys[:, j]-ys[:, i]
        keep = d.abs() > TIE
        decisive += int(keep.sum())
        matches += int((((pred[:, i]-pred[:, j])*d > 0) & keep).sum())
    return dict(n=len(rows), top_hits=hits, baseline_top_hits=int((baseline <= TIE).sum()),
                decisive_pairs=decisive, correct_pairs=matches,
                mean_regret=float(regret.mean()), baseline_mean_regret=float(baseline.mean()))


def torch_save(torch, path, payload):
    tmp = path.with_suffix(".pending.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def fit_head(cli, torch, np, method, seed, records, label_shas, cell):
    key = dict(method=method, seed=seed, label_shas=label_shas, epochs=cli.head_epochs,
               width=32, lr=.001, batch=16, tie=TIE)
    filename = cell / "HEAD.pt"
    if filename.is_file():
        return read_head(torch, filename, method, seed, key)
    base.set_seed(seed, np, torch)
    head = head_types(torch)(len(records[0]["x"]))
    x = torch.tensor([r["x"] for r in records], dtype=torch.float32)
    cost = torch.tensor([r["costs"] for r in records], dtype=torch.float32)
    acted = torch.tensor([r["action"] for r in records])
    pair = list(itertools.combinations(range(len(STATIONS)), 2))
    if not torch.isfinite(x).all() or not torch.isfinite(cost).all():
        raise ValueError("反事实训练数据含非有限值")
    if method == "CF_RANK" and not any(((cost[:, i]-cost[:, j]).abs() > TIE).any() for i, j in pair):
        raise ValueError("训练标签里没有可区分的候选站")
    opt = torch.optim.Adam(head.parameters(), lr=key["lr"])
    final_loss = None
    for _ in range(cli.head_epochs):
        guard(cli.output)
        for ii in torch.randperm(len(x)).split(key["batch"]):
            prediction = head(x[ii])
            if method == "CF_DELTA":
                b = acted[ii, None]
                target = -(cost[ii] - cost[ii].gather(1, b))
                loss = torch.nn.functional.smooth_l1_loss(prediction-prediction.gather(1, b), target)
            else:
                dif = torch.stack([cost[ii, j]-cost[ii, i] for i, j in pair], dim=-1)
                score = torch.stack([prediction[:, i]-prediction[:, j] for i, j in pair], dim=-1)
                keep = dif.abs() > TIE
                if not keep.any():
                    continue
                loss = torch.nn.functional.softplus(-dif[keep].sign()*score[keep]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            final_loss = float(loss.detach())
    torch_save(torch, filename, dict(key=key, dim=x.shape[-1], weights=head.state_dict(),
                                    final_loss=final_loss, samples=len(x)))
    return head.eval(), base.digest(filename)


def read_head(torch, path, method, seed, key=None):
    d = torch.load(path, map_location="cpu", weights_only=True)
    k = d["key"]
    if (k["method"], k["seed"]) != (method, seed) or (key is not None and k != key):
        raise ValueError(f"反事实头身份或合同不符：{path}")
    net = head_types(torch)(d["dim"])
    net.load_state_dict(d["weights"])
    return net.eval(), base.digest(path)


def replay_row(replay, rows, rate, name, role, seed):
    metrics, _, audit = replay.episode(pressure(rows, rate), seed)
    return dict(rate=rate, trace=name, role=role, policy_seed=seed, metrics=metrics, audit=audit)


def fit_gate(replay, bank, records):
    torch = replay.torch
    x = torch.tensor([r["x"] for r in records], dtype=torch.float32)
    score = replay.head(x)
    acted = torch.tensor([r["action"] for r in records])[:, None]
    margin = score.max(dim=-1).values-score.gather(1, acted)[:, 0]
    positive = margin[margin > 0]
    thresholds = [None, 0.] + ([float(positive.quantile(.5)), float(positive.quantile(.85))]
                               if len(positive) else [])
    # 只用预先固定的前两条验证轨迹校准，不看最终轨迹。
    validation = [(name, rows) for name, role, rows in bank if role == "validation"][:2]
    trials = []
    for threshold in dict.fromkeys(thresholds):
        replay.gate, replay.gated = threshold, True
        per_rate = {}
        for rate in (1., 1.4):
            rows = [replay_row(replay, trace, rate, name, "validation", 123)
                    for name, trace in validation]
            per_rate[str(rate)] = old.summarize(rows)
        trials.append(dict(threshold=threshold, rates=per_rate))
    control = trials[0]["rates"]
    valid = [v for v in trials if all(v["rates"][str(r)]["completion"] >= control[str(r)]["completion"]
                                      for r in (1., 1.4))
             and v["rates"]["1.0"]["fixed_cutoff_cost_min"] <= control["1.0"]["fixed_cutoff_cost_min"] + .05]
    best = min(valid, key=lambda d: (d["rates"]["1.4"]["fixed_cutoff_cost_min"],
                                    -(d["threshold"] if d["threshold"] is not None else math.inf)))
    return dict(threshold=best["threshold"], trials=trials)


def evaluation(cli, replay, bank, cell, signature):
    results = []
    for rate in RATES:
        for name, role, trace in bank:
            if role != "final":
                continue
            for seed in EVAL_POLICY_SEEDS:
                guard(cli.output)
                path = cell / "pressure" / f"r{rate:.1f}_{name}_p{seed}.json"
                stamp = dict(signature, rate=rate, trace=name, seed=seed)
                if not path.exists():
                    result = replay_row(replay, trace, rate, name, role, seed)
                    base.save(path, dict(signature=stamp, result=result))
                saved = base.read(path)
                if saved["signature"] != stamp:
                    raise ValueError(f"回放缓存合同不符：{path}")
                results.append(saved["result"])
        print(f"{cell.name}：{rate:.1f}× 回放完成", flush=True)
    per_rate = [dict(rate=rate, **old.summarize([r for r in results if r["rate"] == rate]),
                     overrides=sum(r["audit"]["overrides"] for r in results if r["rate"] == rate),
                     passenger_decisions=sum(r["audit"]["passenger_decisions"] for r in results if r["rate"] == rate))
                for rate in RATES]
    base.save(cell / "EVALUATION.json", dict(rows=results, rates=per_rate, signature=signature))
    return per_rate


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "train-trace", "harl-dir", "base-output", "acac-source", "output"):
        p.add_argument("--"+k, required=True, type=Path)
    p.add_argument("--lane", choices=tuple(LANES), required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="只决定 HF-2 的 PPO 训练设备")
    p.add_argument("--anchors", type=int, default=24, help="每个标签回合均匀抽取的状态数")
    p.add_argument("--head-epochs", type=int, default=20)
    p.add_argument("--wait-seconds", type=int, default=1800, help="队列 A 等待 B 产物的最长时间")
    return p.parse_args(argv)


def main(argv=None):
    cli = parse(argv)
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    if not 1 <= cli.anchors <= 300 or cli.head_epochs < 1 or cli.wait_seconds < 0:
        raise ValueError("标签采样数或小头轮次不合法")
    cli.output = cli.output.resolve()
    for src in (cli.base_output.resolve(), cli.acac_source.resolve()):
        if cli.output == src or cli.output.is_relative_to(src) or src.is_relative_to(cli.output):
            raise ValueError("新实验输出必须与历史目录分离")
    lane_root = cli.output / cli.lane
    lane_lock = base.lock_run(lane_root)
    versions = dict(torch=str(torch.__version__), numpy=np.__version__, sb3=sb3.__version__, gymnasium=gym.__version__)
    cfg, rows, bank, reference = old.bank_for(cli, versions)
    args, _, vendor = base.harl_vendor(cli.harl_dir.resolve(), np, torch)
    source_contract_path = cli.acac_source / "PROTOCOL.json"
    source = base.read(source_contract_path)
    if (source["base_protocol"] != reference or source["harl_args"] != old.canonical(args)
            or source["harl_files"] != vendor
            or not old.same_source(Path(old.__file__), source["source_sha"])):
        raise ValueError("原 Full 与当前物理、算法源码或 HARL 合同不一致")
    if args["clip_param"] != .20 or args["gamma"] != .99 or base.ROLLOUT != 10240:
        raise ValueError("必须沿用已跑 ACAC-UAM 合同：PPO Clip 0.20、gamma 0.99、rollout 10240")
    interval = math.ceil(cfg.decision_min/cfg.tick_min-1e-9)
    arrived = [math.ceil(math.ceil(r.time_min/cfg.tick_min-1e-9)/interval) for r in rows]
    if len(set(arrived)) != len(arrived):
        raise ValueError("训练 1.0× 不再是已核对的单人分钟轨迹，不可直接复用旧训练入口")
    env_type, _ = old.observed_env(gym, np, cfg)
    common = old.canonical(dict(schema="corridor_acac_cf6_e2_v1", source_sha=base.digest(Path(__file__)),
        acac_protocol_sha=base.digest(source_contract_path), base_protocol=reference, versions=versions,
        seeds=SEEDS, rates=RATES, ppo_steps=STEPS, routes="统一按分钟批量回放；训练仍使用已冻结的 1.0× 轨迹",
        label=dict(anchors=cli.anchors, seeds=LABEL_POLICY_SEEDS, train_sha=old.demand_sha(rows),
                   cost="分支折扣累计人时 / 计划乘客数；只替换当前选站，后续冻结策略重新响应"),
        head_epochs=cli.head_epochs, tie=TIE,
        architecture="历史拆分只改乘客 Actor；Delta/Rank 用同一原 Full 的观测归一化和共享标签",
        execution="HF0仅回放；HF2仅此组完整PPO；Gate与组合仅复用已有权重"))
    ensure_contract(lane_root / "PROTOCOL.json", dict(common, lane=cli.lane, methods=LANES[cli.lane],
                                                     hf2_device=cli.device if cli.lane == "A" else None))
    ensure_contract(lane_root / "DEMAND_BANK.json", dict(train=[asdict(r) for r in rows],
                          **{n:[asdict(r) for r in t] for n, _, t in bank}))
    failures = []
    results = {}
    for method in LANES[cli.lane]:
        results[method] = {}
        for seed in SEEDS:
            guard(cli.output)
            cell = lane_root / "cells" / f"{method}__s{seed}"
            try:
                source_folder = source_cell(cli.acac_source, seed)
                source_job = base.read(source_folder / "JOB.json")
                if (source_job["seed"], source_job["method"], source_job["layer"], source_job["steps"],
                    source_job["protocol_sha"]) != (seed, "ACAC_FULL", "E2", STEPS, common["acac_protocol_sha"]):
                    raise ValueError("原 Full 检查点的种子/环境/运行合同不符")
                full = load_policy(torch, source_folder, source_job)
                label_key = dict(protocol=common, model_sha=full[3]["model_sha"], norm_sha=full[3]["norm_sha"])
                job = ensure_contract(cell / "JOB.json", dict(method=method, seed=seed, steps=STEPS if method=="HF2" else 0,
                        signature=base.digest(lane_root / "PROTOCOL.json"), source_model=full[3]["model_sha"]))
                status_path = cell / "STATUS.json"
                if status_path.is_file():
                    status = base.read(status_path)
                    if (status["job"] != job or not status["evaluated_through_final"]
                            or status["evaluation_sha"] != base.digest(cell/"EVALUATION.json")):
                        raise ValueError("完成标记或评估哈希不符")
                    results[method][str(seed)] = status["rates"]
                    continue
                policy, scorer, scorer_sha, threshold, gate_sha = full, None, None, None, None
                if method == "HF2":
                    if cli.device == "cuda" and not torch.cuda.is_available():
                        raise RuntimeError("指定了 CUDA 但未发现可用显卡")
                    factory = old.model_types
                    old.model_types = build_hf2_types
                    try:
                        old.train(cell, cli, job, "ACAC_FULL", seed, cfg, rows, env_type, args, gym, np, torch)
                    finally:
                        old.model_types = factory
                    policy = load_policy(torch, cell, job, hf2=True)
                with torch.inference_mode():
                    if method in ("CF_DELTA", "CF_RANK", "CF_GATE"):
                        reference_replay = Replay(env_type, cfg, full, np, torch, feature_norm=full[1])
                        records, shas = label_bank(cli, reference_replay, rows, seed, label_key, args["gamma"],
                                                   generate=method == "CF_RANK")
                if method in ("CF_DELTA", "CF_RANK"):
                    scorer, scorer_sha = fit_head(cli, torch, np, method, seed, records, shas, cell)
                if method in ("CF_GATE", "HF2_CF_RANK"):
                    path = cli.output / "B" / "cells" / f"CF_RANK__s{seed}" / "HEAD.pt"
                    await_file(cli, path)
                    scorer, scorer_sha = read_head(torch, path, "CF_RANK", seed)
                    rank_contract = base.read(cli.output/"B"/"PROTOCOL.json")
                    if any(rank_contract.get(k) != v for k, v in common.items()):
                        raise ValueError("队列 B 排序头与当前合同不匹配")
                if method == "HF2_CF_RANK":
                    split = lane_root / "cells" / f"HF2__s{seed}"
                    policy = load_policy(torch, split, base.read(split/"JOB.json"), hf2=True)
                replay = Replay(env_type, cfg, policy, np, torch, scorer, full[1], gated=method=="CF_GATE")
                with torch.inference_mode():
                    if method in ("CF_DELTA", "CF_RANK"):
                        holdout, holdout_sha = rank_validation(cli, reference_replay, bank, seed,
                                        label_key, args["gamma"], generate=method == "CF_RANK")
                        v = validate_head(torch, scorer, holdout)
                        base.save(cell/"RANK_VALIDATION.json", dict(head_sha=scorer_sha,
                                                                   labels_sha=holdout_sha, **v))
                    if method == "CF_GATE":
                        gate_file = cell/"GATE.json"
                        if not gate_file.is_file():
                            base.save(gate_file, dict(head_sha=scorer_sha, **fit_gate(replay, bank, records)))
                        gate = base.read(gate_file)
                        if gate["head_sha"] != scorer_sha:
                            raise ValueError("门槛与当前排序头不匹配")
                        threshold = replay.gate = gate["threshold"]
                        gate_sha = base.digest(gate_file)
                    sig = dict(job=job, policy=policy[3]["model_sha"], norm=policy[3]["norm_sha"],
                               head=scorer_sha, head_uses_norm=full[3]["norm_sha"], gate=gate_sha,
                               threshold=threshold)
                    scores = evaluation(cli, replay, bank, cell, sig)
                base.save(status_path, dict(job=job, evaluated_through_final=True, real_steps=job["steps"],
                                            evaluation_sha=base.digest(cell/"EVALUATION.json"), rates=scores))
                results[method][str(seed)] = scores
            except (KeyboardInterrupt, InterruptedError):
                raise
            except Exception:
                failure = dict(method=method, seed=seed, error=traceback.format_exc())
                failures.append(failure)
                base.save(cell / "ERROR.json", failure)
                print(failure["error"], flush=True)
    base.save(lane_root / "SUMMARY.json", dict(methods=results, failures=failures,
                                             completed=sum(map(len, results.values())), expected=12))
    lane_lock.close()
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
