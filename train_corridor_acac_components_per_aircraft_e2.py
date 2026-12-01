"""逐架 ACAC 更新组件消融：四个新方法，分两个等真实步数的训练进程。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean, stdev
from types import FunctionType
import traceback

import train_corridor_per_aircraft_e2 as per


base, acac = per.base, per.acac
BASELINE = "ACAC_FULL_PER_AIRCRAFT"


@dataclass(frozen=True)
class MethodSpec:
    use_happo_factor: bool
    agent_order: str


SPECS = {
    "MAPPO_P2A": MethodSpec(False, "P2A"),
    "MAPPO_A2P": MethodSpec(False, "A2P"),
    "MAPPO_RANDOM": MethodSpec(False, "random"),
    "HAPPO_P2A": MethodSpec(True, "P2A"),
    "HAPPO_A2P": MethodSpec(True, "A2P"),
    "HAPPO_RANDOM": MethodSpec(True, "random"),
}
LANES = {"A": ("MAPPO_A2P", "HAPPO_P2A"), "B": ("MAPPO_RANDOM", "HAPPO_A2P")}
HISTORICAL = {
    "MAPPO_P2A": "逐架 ACAC Full；原先交错更新两侧并共享小批次，不与新合同混算。",
    "HAPPO_RANDOM": "旧逐架 ACAC+HAPPO 版本；采用飞机自身分钟联合 PPO 裁剪，单列历史结果。",
}


def batch_plan(np, size, epochs, batches, seed, rollout, stream):
    # 用可重建的独立随机流；角色遍历次序、暂停和复跑不改变小批次计划。
    rng = np.random.default_rng(np.random.SeedSequence([seed, rollout, stream]))
    return [part for _ in range(epochs)
            for part in np.array_split(rng.permutation(size), batches) if len(part)]


def update_order(np, spec, seed, rollout):
    if spec.agent_order == "random":
        rng = np.random.default_rng(np.random.SeedSequence([seed, rollout, 307]))
        return rng.permutation(2).tolist()
    return [0, 1] if spec.agent_order == "P2A" else [1, 0]


def update_acac_componentized(torch, np, args, actors, critic, opts, vc, vn, data, air, audit,
                              *, spec, seed, rollout):
    """保留 ACAC 的分钟优势和历史重建；只替换 Actor 的优化规则。"""
    device = next(critic.parameters()).device
    t = lambda x: torch.as_tensor(x, device=device)
    values = vn.denormalize(data["value"].reshape(-1, 1)).reshape(data["value"].shape)
    offsets = air["offsets"]
    counts = np.diff(offsets, axis=0)
    p_valid = data["p_valid"]
    adv, keep = acac.advantages(np, data["reward"], values, data["done"], data["truncated"],
                                p_valid | (counts > 0), args["gamma"], args["gae_lambda"], True)
    ret = adv + values[:-1]
    block = int(args["data_chunk_length"])
    chunks = acac.segments(np, data["done"], block)
    minute_ids = np.arange(adv.size, dtype=np.int64).reshape(adv.shape)
    # 飞机缓冲按通道再按分钟排列；同一物理分钟的有效原子最终归到同一角色动作。
    air_minutes = np.repeat(minute_ids.T.ravel(), counts.T.ravel())
    choice = air["legal"].sum(axis=1) > 1
    if len(air_minutes) != len(choice):
        raise AssertionError("飞机样本与物理分钟索引不一致")
    a_adv = adv.ravel()[air_minutes]
    norm_adv = lambda v: (v - v.mean()) / (v.std() + 1e-5) if len(v) else v
    p_adv = np.zeros_like(adv)
    p_adv[p_valid] = norm_adv(adv[p_valid])
    a_adv[choice] = norm_adv(a_adv[choice])
    metrics, n = Counter(), Counter()

    def geometry(ix):
        lane, left, right = np.asarray([chunks[i] for i in ix]).T
        grid = left[:, None] + np.arange(block)
        exists = grid < right[:, None]
        grid = np.minimum(grid, right[:, None] - 1)
        hit = p_valid[grid, lane[:, None]] & exists
        first, last = offsets[left, lane], offsets[right, lane]
        length = last - first
        width = int(length.max())
        rr, qq = np.nonzero(np.arange(width)[None] < length[:, None])
        idx = first[rr] + qq
        prev = offsets[grid, lane[:, None]] - first[:, None]
        return lane, left, grid, exists, hit, length, rr, qq, idx, width, prev

    def p_roll(net, state, geom, starts=None):
        lane, left, grid, _, hit, *_ = geom
        return net.sequence(t(data["p_obs"][grid, lane[:, None]]), t(data["clock"][grid, lane[:, None]]),
                            t(hit), t(data[state][left, lane, 0] if starts is None else starts[left, lane]),
                            t(np.argwhere(hit)), torch.as_tensor(hit.sum(1).clip(1)))

    def a_roll(net, state, geom, before_minute=False, starts=None, return_end=False):
        lane, left, _, _, _, length, rr, qq, idx, width, prev = geom
        h = t(data[state][left, lane, 1] if starts is None else starts[left, lane])
        if not width:
            if return_end:
                return h
            return h[:, None].expand(-1, block, -1) if before_minute else h[:0]
        obs = np.zeros((len(lane), width, air["obs"].shape[-1]), np.float32)
        clock = np.zeros((len(lane), width), np.int32)
        valid = np.arange(width)[None] < length[:, None]
        obs[rr, qq], clock[rr, qq] = air["obs"][idx], air["minute"][idx]
        history = net.sequence(t(obs), t(clock), t(valid), h,
                               t(np.column_stack((rr, qq))), torch.as_tensor(length.clip(1)))
        if return_end:
            return history[t(np.arange(len(lane))), t((length-1).clip(0))]
        if before_minute:
            memory = torch.cat((h[:, None], history), 1)
            return memory.gather(1, t(prev)[..., None].expand(-1, -1, h.shape[-1]))
        return history[t(rr), t(qq)]

    def distribution(geom, role, starts=None):
        lane, _, grid, _, hit, _, _, _, idx, _, _ = geom
        if role == 0:
            if not hit.any():
                return None
            i, j = grid[hit], np.broadcast_to(lane[:, None], grid.shape)[hit]
            h = p_roll(actors[0].history, "actor_h", geom, starts=starts)[t(hit)]
            logits = actors[0].head(h)
            return (torch.distributions.Categorical(logits=logits), data["p_action"][i, j],
                    data["p_logp"][i, j], p_adv[i, j], minute_ids[i, j])
        active = choice[idx]
        if not active.any():
            return None
        # 单合法目的地仍参与历史重建，但没有需要优化的策略选择。
        h = a_roll(actors[1].history, "actor_h", geom, starts=starts)[t(active)]
        idx = idx[active]
        logits = actors[1].head(h).masked_fill(~t(air["legal"][idx]), -torch.inf)
        return torch.distributions.Categorical(logits=logits), air["action"][idx], air["logp"][idx], a_adv[idx], air_minutes[idx]

    def checked_delta(output):
        dist, action, old, _, _ = output
        delta = dist.log_prob(t(action)) - t(old)
        if not torch.isfinite(delta).all():
            raise FloatingPointError("行为概率或当前策略概率非有限")
        return delta

    n_batch = args["actor_num_mini_batch"]
    # 同一方法预算下，两侧和 Critic 的样本计划均在更新之前生成。
    plans = [batch_plan(np, len(chunks), args["ppo_epoch"], n_batch, seed, rollout, 101 + role)
             for role in range(2)]
    critic_plan = batch_plan(np, len(chunks), args["critic_epoch"], args["critic_num_mini_batch"], seed, rollout, 203)
    ordered = [ii for ii in np.array_split(np.arange(len(chunks)), n_batch) if len(ii)]
    if audit:
        error = 0.0
        with torch.no_grad():
            for ii in ordered:
                geom = geometry(ii)
                for role in range(2):
                    output = distribution(geom, role)
                    if output is not None:
                        error = max(error, float(checked_delta(output).abs().max()))
        if error > 3e-4:
            raise RuntimeError(f"旧概率重建误差过大：{error:.6g}")
        metrics["first_logp_error"], n["first_logp_error"] = error, 1
        print(f"首 rollout 旧概率核对通过：{error:.3g}", flush=True)

    def updated_anchors(role):
        # 仅 rollout 初始记忆和真正的 episode 重置记忆作为边界。其余段首用新 GRU 贯序重算。
        starts = data["actor_h"][:, :, role].copy()
        by_lane = [[i for i, (lane, _, _) in enumerate(chunks) if lane == j]
                   for j in range(p_valid.shape[1])]
        h = t(starts[0]).clone()
        net = actors[role].history
        for pos in range(max(map(len, by_lane))):
            ids = [indices[pos] for indices in by_lane if pos < len(indices)]
            g = geometry(ids)
            lane, left = g[:2]
            reset = (left > 0) & data["done"][np.maximum(left-1, 0), lane]
            if reset.any():
                h[t(lane[reset])] = t(starts[left[reset], lane[reset]])
            starts[left, lane] = h[t(lane)].cpu().numpy()
            if role == 0:
                tail = p_roll(net, "actor_h", g, starts=starts)[:, -1]
            else:
                tail = a_roll(net, "actor_h", g, starts=starts, return_end=True)
            h[t(lane)] = tail
        return starts

    role_order = update_order(np, spec, seed, rollout)
    prefix = np.ones(adv.size, np.float32)
    overlap_nonunit = 0
    clip = args["clip_param"]
    for position, role in enumerate(role_order):
        for ii in plans[role]:
            output = distribution(geometry(ii), role)
            if output is None:
                continue
            dist, _, _, goal, ids = output
            log_ratio = checked_delta(output)
            ratio = log_ratio.exp()
            a = t(goal)
            weight = t(prefix[ids])
            # 当前角色仍逐原子裁剪；联合概率只进入另一角色的已更新策略权重。
            loss = -(weight*torch.minimum(ratio*a, ratio.clamp(1-clip, 1+clip)*a)).mean()
            entropy = dist.entropy().mean()
            total = loss - args["entropy_coef"]*entropy
            if not torch.isfinite(total) or not torch.isfinite(ratio).all():
                raise FloatingPointError("Actor 比率或损失非有限")
            opt, actor = opts[role], actors[role]
            opt.zero_grad(set_to_none=True)
            total.backward()
            maximum = args["max_grad_norm"] if args["use_max_grad_norm"] else float("inf")
            grad = torch.nn.utils.clip_grad_norm_(actor.parameters(), maximum, error_if_nonfinite=True)
            opt.step()
            for key, val in dict(policy_loss=loss, entropy=entropy, ratio=ratio.mean(), grad_norm=grad,
                                 clip_fraction=((ratio-1).abs() > clip).float().mean(),
                                 approx_kl=(ratio-1-log_ratio).mean()).items():
                k = f"actor_{role}_{key}"
                metrics[k] += float(val.detach())
                n[k] += 1
            if position == 1 and spec.use_happo_factor:
                overlap_nonunit += int(np.count_nonzero(np.abs(prefix[ids]-1) > 1e-6))
        if position == 0 and spec.use_happo_factor:
            with torch.no_grad():
                starts = updated_anchors(role)
                summed = np.zeros(adv.size, np.float64)
                seen = np.zeros(adv.size, np.int32)
                for ii in ordered:
                    output = distribution(geometry(ii), role, starts)
                    if output is None:
                        continue
                    ids = output[4]
                    np.add.at(summed, ids, checked_delta(output).cpu().numpy())
                    np.add.at(seen, ids, 1)
                expected = int(p_valid.sum()) if role == 0 else int(choice.sum())
                if seen.sum() != expected:
                    raise AssertionError("未覆盖前序角色的全部有效动作")
                with np.errstate(over="raise", invalid="raise"):
                    prefix = np.exp(summed).astype(np.float32)
                if not np.isfinite(prefix).all() or not (prefix[seen == 0] == 1).all():
                    raise FloatingPointError("跨角色修正因子异常")

    # Critic 更新直接沿用基线：读取当前乘客和之前的飞机历史，不读取未来动作。
    for ii in critic_plan:
        geom = geometry(ii)
        lane, _, grid, exists, *_ = geom
        hit = exists & keep[grid, lane[:, None]]
        if not hit.any():
            continue
        p = p_roll(critic.history[0], "critic_h", geom)
        a = a_roll(critic.history[1], "critic_h", geom, before_minute=True)
        pred, _ = critic(p[t(hit)], a[t(hit)])
        i, j = grid[hit], np.broadcast_to(lane[:, None], grid.shape)[hit]
        loss = vc.cal_value_loss(pred[:, None], t(data["value"][i, j, None]), t(ret[i, j, None]), vn)
        acac.optimize(torch, opts[2], critic, args["value_loss_coef"] * loss, args)
        metrics["critic"] += loss.item()
        n["critic"] += 1
    observed_var = float(np.var(ret[keep])) if keep.any() else 0.0
    ev = 1-float(np.var((ret-values[:-1])[keep]))/observed_var if observed_var > 0 else None
    return dict(agent_order=role_order, factor_mean=float(prefix.mean()), factor_std=float(prefix.std()),
                factor_min=float(prefix.min()), factor_max=float(prefix.max()), factor_p95=float(np.quantile(prefix, .95)),
                factor_nonunit_second_samples=overlap_nonunit, explained_variance=ev,
                **{k: v/n[k] for k, v in metrics.items()})


def baseline_refs(root, cfg, protocol, args, vendor, bank):
    src = base.read(root / "PROTOCOL.json")
    if (src.get("schema"), src.get("method"), src.get("source_protocol"), src.get("config"),
            src.get("harl_args"), src.get("harl_files"), src.get("real_steps_per_cell"),
            src.get("seeds"), src.get("pressure_rates")) != (
            "corridor_e2_per_aircraft_v1", BASELINE, protocol, acac.canonical(asdict(cfg)),
            acac.canonical(args), vendor, acac.STEPS, list(acac.SEEDS), list(acac.RATES)):
        raise ValueError("逐架 ACAC 基线的环境、训练或评估合同不匹配")
    per_path = Path(per.__file__)
    if not acac.same_source(per_path, src["code"][per_path.name]):
        raise ValueError("当前逐架训练入口与基线记录的源码不一致")
    protocol_sha = base.digest(root / "PROTOCOL.json")
    marker = base.read(root / "RUN_COMPLETE.json")
    if (marker.get("method"), marker.get("cells"), marker.get("protocol_sha")) != (BASELINE, 4, protocol_sha):
        raise ValueError("逐架 ACAC 四种子基线尚未完成或标记不匹配")
    traces = [name for name, role, _ in bank if role == "final"]
    refs, provenance = {}, {}
    for seed in acac.SEEDS:
        cell = root / "cells" / f"{BASELINE}__s{seed}"
        status = base.read(cell / "STATUS.json")
        evaluation = cell / "EVALUATION.json"
        digest = base.digest(evaluation)
        j = status["job"]
        if (j["method"], j["seed"], j["protocol_sha"], status["real_steps"],
                status["evaluated_through_final"], status["evaluation_sha"]) != (
                BASELINE, seed, protocol_sha, acac.STEPS, True, digest):
            raise ValueError(f"基线格未完成或文件校验失败：{cell.name}")
        by_rate = {}
        for entry in base.read(evaluation)["pressure"]:
            rate, pairs = entry["rate"], entry["pairs"]
            expected = {(rate, name, rng) for name in traces for rng in (123, 124, 125)}
            if rate in by_rate or len(pairs) != len(expected) or {tuple(p["key"]) for p in pairs} != expected:
                raise ValueError(f"逐架 ACAC 基线评估条件不齐：{cell.name}/{rate}")
            # 适配旧评估器的通用输入槽；读取的是逐架 ACAC 指标，不是原优先级指标。
            by_rate[rate] = dict(model=entry["per_aircraft"],
                                 pairs=[dict(key=p["key"], model=p["per_aircraft"]) for p in pairs])
        if set(by_rate) != set(acac.RATES):
            raise ValueError(f"逐架 ACAC 基线五档压力不齐：{cell.name}")
        refs[seed] = by_rate
        provenance[str(seed)] = dict(evaluation_sha=digest, cell=cell.name)
    return refs, dict(protocol_sha=protocol_sha, cells=provenance)


def evaluate(folder, cli, job, cfg, bank, refs, args, gym, np, torch):
    status = per.eval_cell(folder, cli, job, cfg, bank, refs, args, gym, np, torch)
    path = folder / "EVALUATION.json"
    payload = base.read(path)
    # 旧评估器的中性比较槽原名 priority；本实验改成准确的实际对照名。
    for r in payload["pressure"]:
        r["baseline_acac_per_aircraft"] = r.pop("priority")
        for p in r["pairs"]:
            p["baseline_acac_per_aircraft"] = p.pop("priority")
    base.save(path, payload)
    status["evaluation_sha"] = base.digest(path)
    status["rates"] = [{k: v for k, v in r.items() if k != "pairs"} for r in payload["pressure"]]
    return status


def make_trainer(folder, spec, seed):
    resume = folder / "RESUME.json"
    index = int(base.read(resume)["real_steps"]) // base.ROLLOUT if resume.is_file() else 0

    def update(*args):
        nonlocal index
        result = update_acac_componentized(*args, spec=spec, seed=seed, rollout=index)
        result["rollout_index"] = index
        index += 1
        return result

    entry = per.train_cell
    if "acac_update" not in entry.__code__.co_names:
        raise RuntimeError("逐架基线的更新入口已变；拒绝启动")
    return FunctionType(entry.__code__, dict(entry.__globals__, acac_update=update), "train_componentized_cell")


def write_csv(path, rows):
    import csv

    if not rows:
        return
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def historical_happo(root, source_protocol):
    # 旧端点只用于历史参照；即使没有归档也不阻塞四组新训练或汇总。
    if root is None or not (root / "RUN_COMPLETE.json").is_file():
        return {}, dict(available=False, reason="旧 ACAC+HAPPO 尚未提供完整归档")
    method = "ACAC_HAPPO_PER_AIRCRAFT"
    protocol = root / "PROTOCOL.json"
    marker = base.read(root / "RUN_COMPLETE.json")
    if (marker["method"], marker["cells"], marker["protocol_sha"], base.read(protocol)["source_protocol"]) != (
            method, len(acac.SEEDS), base.digest(protocol), source_protocol):
        raise ValueError("旧 ACAC+HAPPO 归档的环境或完成记录不匹配")
    scores, hashes = {}, {}
    for seed in acac.SEEDS:
        folder = root / "cells" / f"{method}__s{seed}"
        status = base.read(folder / "STATUS.json")
        path = folder / "EVALUATION.json"
        sha = base.digest(path)
        if (status["job"]["seed"], status["real_steps"], status["evaluation_sha"]) != (seed, acac.STEPS, sha):
            raise ValueError(f"旧 ACAC+HAPPO 评估不匹配：{seed}")
        hashes[str(seed)] = sha
        for group in base.read(path)["pressure"]:
            for pair in group["pairs"]:
                key = (seed, *pair["key"])
                if key in scores:
                    raise ValueError(f"旧 ACAC+HAPPO 评估键重复：{key}")
                scores[key] = pair["per_aircraft"]["mean_att_min"]
    return scores, dict(available=True, same_training_contract=False, evaluation_sha=hashes)


def merge_summaries(root, lane_names, write_final=False, old_happo=None):
    rows, pair_rows, training = [], [], []
    for lane in lane_names:
        for method in LANES[lane]:
            for seed in acac.SEEDS:
                name = f"{method}__s{seed}"
                folder = root / lane / "cells" / name
                if not (folder / "STATUS.json").is_file():
                    if write_final:
                        raise ValueError(f"训练格未完成：{name}")
                    continue
                status = base.read(folder / "STATUS.json")
                if (status["job"]["method"], status["job"]["seed"], status["real_steps"],
                    status["evaluated_through_final"]) != (method, seed, acac.STEPS, True):
                    raise ValueError(f"训练格身份或预算不符：{name}")
                path = folder / "EVALUATION.json"
                if status["evaluation_sha"] != base.digest(path):
                    raise ValueError(f"评估文件哈希不符：{name}")
                ptr = base.read(folder / "checkpoints" / f"{acac.STEPS:09d}.json")
                training.append(dict(method=method, seed=seed, real_steps=status["real_steps"],
                                     factor_nonunit_second_samples=status["factor_nonunit_second_samples"],
                                     model_sha=ptr["model_sha"], norm_sha=ptr["norm_sha"]))
                for group in base.read(path)["pressure"]:
                    obs = group["per_aircraft"]
                    rows.append(dict(method=method, seed=seed, rate=group["rate"], att_min=obs["mean_att_min"],
                                     completion=obs["completion"],
                                     baseline_att_min=group["baseline_acac_per_aircraft"]["mean_att_min"]))
                    for pair in group["pairs"]:
                        rate, trace, rng = pair["key"]
                        pair_rows.append(dict(method=method, seed=seed, rate=rate, trace=trace, policy_rng=rng,
                                              att_min=pair["per_aircraft"]["mean_att_min"],
                                              historical_acac_delta_att_min=pair["delta"]["mean_att_min"]))
    report_dir = root if write_final else root / lane_names[0]
    write_csv(report_dir / "TRAINING_SUMMARY.csv", training)
    write_csv(report_dir / "EVALUATION_SEEDS.csv", rows)
    by_pair = {(r["method"], r["seed"], r["rate"], r["trace"], r["policy_rng"]): r["att_min"] for r in pair_rows}
    old_scores, old_info = ({}, dict(available=False)) if old_happo is None else old_happo
    if old_scores and old_scores.keys() != {key[1:] for key in by_pair}:
        raise ValueError("旧 ACAC+HAPPO 和新矩阵的压力条件不完全配对")
    for row in pair_rows:
        key = (row["seed"], row["rate"], row["trace"], row["policy_rng"])
        val = row["att_min"]
        for method in ("MAPPO_A2P", "HAPPO_A2P", "HAPPO_P2A"):
            ref = by_pair.get((method, *key))
            row[f"delta_vs_{method}"] = val-ref if None not in (val, ref) else None
        historical = old_scores.get(key)
        row["delta_vs_historical_happo"] = val-historical if None not in (val, historical) else None
    base.save(report_dir / "EVALUATION.json", dict(seeds=rows, pairs=pair_rows, historical=HISTORICAL,
                                                  historical_happo=old_info))
    rates = []
    for method in (m for lane in lane_names for m in LANES[lane]):
        for rate in acac.RATES:
            matches = [r for r in rows if r["method"] == method and r["rate"] == rate]
            vals = [r["att_min"] for r in matches]
            if not matches:
                continue
            all_complete = None not in vals
            reference = [r["baseline_att_min"] for r in matches]
            rates.append(dict(method=method, rate=rate, seeds=len(vals), att_mean=mean(vals) if all_complete else None,
                              att_sd=stdev(vals) if all_complete and len(vals) > 1 else None,
                              completion=mean(r["completion"] for r in matches),
                              baseline_delta=mean(vals)-mean(reference) if all_complete and None not in reference else None))
    report = dict(cells=len(training), real_steps=sum(r["real_steps"] for r in training), rates=rates,
                  historical_context=HISTORICAL, historical_happo=old_info)
    base.save(report_dir / "SUMMARY.json", report)
    return report


def run(cli):
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("正式训练需要可见 CUDA 设备")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    versions = dict(torch=str(torch.__version__), numpy=np.__version__, sb3=sb3.__version__, gymnasium=gym.__version__)
    cfg, rows, bank, protocol = acac.bank_for(cli, versions)
    args, _, vendor = base.harl_vendor(cli.harl_dir, np, torch)
    refs, provenance = baseline_refs(cli.baseline_per_aircraft, cfg, protocol, args, vendor, bank)
    src = {Path(p).name: base.digest(Path(p)) for p in
           (__file__, per.__file__, acac.__file__, base.__file__)}
    methods = {m: asdict(s) for m, s in SPECS.items()}
    scope = acac.canonical(dict(schema="e2_acac_componentized_per_aircraft_v1", code=src, versions=versions,
        lane=cli.lane, methods=methods, new_lanes=LANES, historical=HISTORICAL, baseline=provenance,
        config=asdict(cfg), source_protocol=protocol, args=args, harl_files=vendor, seeds=acac.SEEDS,
        steps_per_cell=acac.STEPS, marks=acac.MARKS, rates=acac.RATES,
        rng="SeedSequence([seed,rollout_index,stream])：角色 101/102、Critic 203、排序 307",
        contract="逐架 ACAC 原接口；Atom PPO、冻结的本分钟优势；只变更新顺序及跨角色修正因子。"))
    manifest = cli.output / "PROTOCOL.json"
    if manifest.is_file() and base.read(manifest) != scope:
        raise ValueError("实验合同不同，不能混用历史断点")
    base.save(manifest, scope)
    base.save(cli.output / "METHODS.json", dict(methods=methods, new_lanes=LANES, historical=HISTORICAL))
    base.save(cli.output / "DEMAND_BANK.json", dict(train=[asdict(x) for x in rows],
              **{name: [asdict(x) for x in trace] for name, _, trace in bank}))
    old_att = mean(refs[s][1.4]["model"]["mean_att_min"] for s in acac.SEEDS)
    audit = cli.output / "SOURCE_AUDIT.md"
    audit.write_text(
        "# 逐架 ACAC 源码核对\n\n"
        f"- 逐架 ACAC Full 四种子 1.4× 归档均值：{old_att:.6f} 分钟，逐格校验 EVALUATION.json 哈希。\n"
        "- 原入口：train_corridor_per_aircraft_e2.py 的 make_lane、train_cell、acac_update；保持乘客先、飞机逐架。\n"
        "- 旧 MAPPO 交错更新并共用小批次；旧 HAPPO 随机顺序且飞机以分钟联合比率做自身 PPO 裁剪。旧端点不重训，也不声称与本批同合同。\n"
        f"- HARL 对照版本：{base.HARL_COMMIT}。on_policy_ha_runner.py 更新顺序及乘积因子；happo.py 的因子乘在裁剪目标之外。\n"
        "- 本批乘客和飞机各有独立优化器；共享固定 Macro-GAE；飞机分钟联合概率仅用于传递权重，仍逐原子 PPO 裁剪。\n"
        "- 两个 Actor 更新结束才更新 Critic。前序角色更新后，用新 GRU 从 rollout/episode 边界重算历史，再生成 detached 因子。\n"
        + "".join(f"- {name}: {digest}\n" for name, digest in src.items()), encoding="utf-8")
    sha = base.digest(manifest)
    errs = {}
    groups = LANES[cli.lane]
    print(f"训练线 {cli.lane}：{groups}；预算 {len(groups)*len(acac.SEEDS)*acac.STEPS:,} 真实步", flush=True)
    for method in groups:
        for seed in acac.SEEDS:
            folder = cli.output / "cells" / f"{method}__s{seed}"
            job = dict(method=method, seed=seed, steps=acac.STEPS, layer="E2", protocol_sha=sha,
                       update_spec=methods[method])
            jp, sp = folder / "JOB.json", folder / "STATUS.json"
            try:
                per.guard(cli.output)
                if jp.is_file() and base.read(jp) != job:
                    raise ValueError("已有训练格身份不同")
                base.save(jp, job)
                if sp.is_file():
                    status = base.read(sp)
                    if (status["job"], status["real_steps"], status["evaluated_through_final"],
                        status["evaluation_sha"]) != (job, acac.STEPS, True, base.digest(folder / "EVALUATION.json")):
                        raise ValueError("已有完成记录不一致")
                    print(f"{folder.name}：已完成，跳过", flush=True)
                else:
                    print(f"{folder.name}：开始或继续", flush=True)
                    train = make_trainer(folder, SPECS[method], seed)
                    train(folder, cli, job, seed, cfg, rows, args, gym, np, torch)
                    touched = sum(base.read(p)["update"].get("factor_nonunit_second_samples", 0)
                                  for p in (folder / "updates").glob("*.json"))
                    if SPECS[method].use_happo_factor and touched <= 0:
                        raise RuntimeError("训练全程没有读到有效的跨角色修正；拒绝登记结果")
                    if not SPECS[method].use_happo_factor and touched:
                        raise RuntimeError("禁用修正的对照出现修正权重")
                    status = evaluate(folder, cli, job, cfg, bank, refs[seed], args, gym, np, torch)
                    base.save(sp, dict(status, factor_nonunit_second_samples=touched))
                    print(f"{folder.name}：完成", flush=True)
            except (KeyboardInterrupt, InterruptedError) as exc:
                print(f"暂停，原命令可续跑：{exc}", flush=True)
                return 130
            except Exception:
                errs[folder.name] = traceback.format_exc()
                base.save(folder / "ERROR.json", dict(job=job, error=errs[folder.name]))
                print(errs[folder.name], flush=True)
            base.save(cli.output / "PROGRESS.json", dict(
                lane=cli.lane, complete=len(list((cli.output / "cells").glob("*/STATUS.json"))),
                expected=len(groups)*len(acac.SEEDS), errors=errs))
    report = merge_summaries(cli.output.parent, (cli.lane,))
    if errs or report["cells"] != len(groups)*len(acac.SEEDS):
        return 1
    base.save(cli.output / "RUN_COMPLETE.json", dict(report, lane=cli.lane, protocol_sha=sha))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ("config", "train-trace", "harl-dir", "base-output", "baseline-per-aircraft"):
        p.add_argument("--"+opt, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--lane", choices=tuple(LANES))
    p.add_argument("--aggregate", action="store_true")
    p.add_argument("--historical-happo", type=Path)
    p.add_argument("--allow-trusted-checkpoints", action="store_true")
    cli = p.parse_args()
    for k, v in vars(cli).items():
        if isinstance(v, Path):
            setattr(cli, k, v.resolve())
    if cli.aggregate:
        if cli.lane:
            p.error("--aggregate 只接受矩阵根目录，不能指定训练线")
        scope = []
        for lane in LANES:
            folder = cli.output / lane
            marker = base.read(folder / "RUN_COMPLETE.json")
            protocol = folder / "PROTOCOL.json"
            if marker["protocol_sha"] != base.digest(protocol):
                raise ValueError(f"{lane} 训练合同哈希不一致")
            data = base.read(protocol)
            data.pop("lane")
            scope.append(data)
        if scope[0] != scope[1]:
            raise ValueError("两条线的共同训练合同不一致")
        old = historical_happo(cli.historical_happo, scope[0]["source_protocol"])
        report = merge_summaries(cli.output, tuple(LANES), write_final=True, old_happo=old)
        base.save(cli.output / "RUN_COMPLETE.json", report)
        print(f"汇总：{report['cells']} 格 / {report['real_steps']:,} 真实步", flush=True)
        return 0
    required = ("config", "train_trace", "harl_dir", "base_output", "baseline_per_aircraft")
    if not cli.lane or not cli.allow_trusted_checkpoints or not all(getattr(cli, k) for k in required):
        p.error("训练必须指定训练线、全套输入与 --allow-trusted-checkpoints")
    cli.output = cli.output / cli.lane
    for source in (cli.base_output, cli.baseline_per_aircraft):
        if cli.output == source or cli.output in source.parents or source in cli.output.parents:
            p.error("输出不得与旧模型目录重叠")
    cli.device, cli.method = "cuda", "ACAC_FULL"
    with base.lock_run(cli.output):
        return run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
