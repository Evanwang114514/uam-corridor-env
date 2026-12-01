"""逐架 ACAC Full 的 HAPPO 优化消融；不改变部署时的角色执行顺序。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from types import FunctionType
import traceback

import train_corridor_per_aircraft_e2 as per


base, acac = per.base, per.acac
METHOD = "ACAC_HAPPO_PER_AIRCRAFT"
BASELINE = "ACAC_FULL_PER_AIRCRAFT"


def happo_update(torch, np, args, actors, critic, opts, vc, vn, data, air, audit):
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

    def p_roll(net, state, geom):
        lane, left, grid, _, hit, *_ = geom
        return net.sequence(t(data["p_obs"][grid, lane[:, None]]), t(data["clock"][grid, lane[:, None]]),
                            t(hit), t(data[state][left, lane, 0]),
                            t(np.argwhere(hit)), torch.as_tensor(hit.sum(1).clip(1)))

    def a_roll(net, state, geom, before_minute=False):
        lane, left, _, _, _, length, rr, qq, idx, width, prev = geom
        h = t(data[state][left, lane, 1])
        if not width:
            return h[:, None].expand(-1, block, -1) if before_minute else h[:0]
        obs = np.zeros((len(lane), width, air["obs"].shape[-1]), np.float32)
        clock = np.zeros((len(lane), width), np.int32)
        valid = np.arange(width)[None] < length[:, None]
        obs[rr, qq], clock[rr, qq] = air["obs"][idx], air["minute"][idx]
        history = net.sequence(t(obs), t(clock), t(valid), h,
                               t(np.column_stack((rr, qq))), torch.as_tensor(length.clip(1)))
        if before_minute:
            memory = torch.cat((h[:, None], history), 1)
            return memory.gather(1, t(prev)[..., None].expand(-1, -1, h.shape[-1]))
        return history[t(rr), t(qq)]

    def distribution(geom, role):
        lane, _, grid, _, hit, _, _, _, idx, _, _ = geom
        if role == 0:
            if not hit.any():
                return None
            i, j = grid[hit], np.broadcast_to(lane[:, None], grid.shape)[hit]
            h = p_roll(actors[0].history, "actor_h", geom)[t(hit)]
            logits = actors[0].head(h)
            return (torch.distributions.Categorical(logits=logits), data["p_action"][i, j],
                    data["p_logp"][i, j], p_adv[i, j], minute_ids[i, j])
        active = choice[idx]
        if not active.any():
            return None
        # 单合法目的地仍参与历史重建，但没有需要优化的策略选择。
        h = a_roll(actors[1].history, "actor_h", geom)[t(active)]
        idx = idx[active]
        logits = actors[1].head(h).masked_fill(~t(air["legal"][idx]), -torch.inf)
        return torch.distributions.Categorical(logits=logits), air["action"][idx], air["logp"][idx], a_adv[idx], air_minutes[idx]

    def minibatches(epochs, number, shuffle=True):
        for _ in range(epochs):
            order = np.random.permutation(len(chunks)) if shuffle else np.arange(len(chunks))
            for ii in np.array_split(order, number):
                if len(ii):
                    yield geometry(ii)

    def joint(role, output):
        dist, action, old, goal, ids = output
        delta = dist.log_prob(t(action)) - t(old)
        if not torch.isfinite(delta).all():
            raise FloatingPointError("旧/新行为概率非有限")
        if role == 0:
            return ids, delta, goal, dist.entropy().mean(), delta
        # 对同一分钟内的飞机条件概率连乘；分钟边界不会被截断历史分块拆开。
        keys, first, inverse = np.unique(ids, return_index=True, return_inverse=True)
        log_ratio = delta.new_zeros(len(keys)).index_add(0, t(inverse), delta)
        return keys, log_ratio, goal[first], dist.entropy().mean(), delta

    def checked_ratio(log_ratio):
        ratio = log_ratio.exp()
        if not torch.isfinite(ratio).all():
            raise FloatingPointError("HAPPO 分钟联合比率非有限")
        return ratio

    n_batch = args["actor_num_mini_batch"]
    if audit:
        error = 0.0
        with torch.no_grad():
            for geom in minibatches(1, n_batch, shuffle=False):
                for role in range(2):
                    output = distribution(geom, role)
                    if output is not None:
                        error = max(error, float(joint(role, output)[4].abs().max()))
        if error > 3e-4:
            raise RuntimeError(f"逐架 ACAC 旧概率重建误差过大：{error:.6g}")
        metrics["first_logp_error"], n["first_logp_error"] = error, 1
        print(f"首 rollout 旧概率核对通过：{error:.3g}", flush=True)

    role_order = torch.randperm(2).tolist()
    prefix = np.ones(adv.size, np.float32)
    clip = args["clip_param"]
    for position, role in enumerate(role_order):
        for geom in minibatches(args["ppo_epoch"], n_batch):
            output = distribution(geom, role)
            if output is None:
                continue
            ids, log_ratio, goal, entropy, _ = joint(role, output)
            ratio = checked_ratio(log_ratio)
            a = t(goal)
            loss = -(t(prefix[ids])*torch.minimum(ratio*a, ratio.clamp(1-clip, 1+clip)*a)).mean()
            if not torch.isfinite(loss) or not torch.isfinite(entropy):
                raise FloatingPointError("HAPPO Actor 损失非有限")
            acac.optimize(torch, opts[role], actors[role], loss - args["entropy_coef"]*entropy, args)
            metrics[f"actor_{role}"] += loss.item()
            n[f"actor_{role}"] += 1
        if position == 0:
            # 完成第一角色全部轮次后重算其相对行为策略的概率比，作为后续角色的固定权重。
            seen = np.zeros(adv.size, bool)
            with torch.no_grad():
                for geom in minibatches(1, n_batch, shuffle=False):
                    output = distribution(geom, role)
                    if output is None:
                        continue
                    ids, log_ratio, _, _, _ = joint(role, output)
                    if len(np.unique(ids)) != len(ids) or seen[ids].any():
                        raise AssertionError("第一角色的同分钟权重被重复计算")
                    prefix[ids] = checked_ratio(log_ratio).cpu().numpy()
                    seen[ids] = True
            expected = int(p_valid.sum()) if role == 0 else len(np.unique(air_minutes[choice]))
            if int(seen.sum()) != expected:
                raise AssertionError("第一角色的分钟概率比未覆盖全部有效动作")
            metrics["prefix_minutes"], n["prefix_minutes"] = expected, 1
            metrics["prefix_ratio_max"], n["prefix_ratio_max"] = float(prefix.max()), 1

    # Critic 更新直接沿用基线：读取当前乘客和之前的飞机历史，不读取未来动作。
    for geom in minibatches(args["critic_epoch"], args["critic_num_mini_batch"]):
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
    return dict(role_order=role_order, **{k: v / n[k] for k, v in metrics.items()})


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


def run(cli):
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但没有可见 GPU")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    versions = dict(torch=str(torch.__version__), numpy=np.__version__, sb3=sb3.__version__, gymnasium=gym.__version__)
    cfg, rows, bank, orig = acac.bank_for(cli, versions)
    args, _, vendor = base.harl_vendor(cli.harl_dir, np, torch)
    refs, provenance = baseline_refs(cli.baseline_per_aircraft, cfg, orig, args, vendor, bank)
    manifest = acac.canonical(dict(schema="corridor_e2_acac_happo_per_aircraft_v1", method=METHOD,
        code={Path(f).name: base.digest(Path(f)) for f in (__file__, per.__file__, acac.__file__, base.__file__)},
        source_protocol=orig, baseline=provenance, baseline_method=BASELINE, config=asdict(cfg),
        versions=versions, harl_args=args, harl_files=vendor, device=cli.device, seeds=acac.SEEDS,
        marks=acac.MARKS, pressure_rates=acac.RATES, real_steps_per_cell=acac.STEPS, rollout=base.ROLLOUT,
        dispatch="沿用逐架 ACAC：乘客先，飞机逐架，物理分钟不变",
        optimization="HAPPO 式角色顺序更新；飞机分钟联合比率；继承 ACAC 的历史、Critic、优势、样本掩码和归一化",
        init="四种子从零训练；只恢复本试验同格 checkpoint"))
    path = cli.output / "PROTOCOL.json"
    if path.is_file() and base.read(path) != manifest:
        raise ValueError("已有合同不同；不允许串用断点")
    base.save(path, manifest)
    base.save(cli.output / "DEMAND_BANK.json", dict(train=[asdict(x) for x in rows],
              **{name: [asdict(x) for x in trace] for name, _, trace in bank}))
    sha = base.digest(path)
    # 复用原训练器的逐分钟采样和保存路径，只在本函数副本中替换更新，原模块不变。
    source = per.train_cell
    if source.__code__.co_names.count("acac_update") != 1:
        raise ValueError("旧训练器更新入口已变，禁止悄悄回退到旧优化器")
    train = FunctionType(source.__code__, dict(source.__globals__, acac_update=happo_update), "train_happo_cell")

    completed, errors = {}, {}
    for seed in acac.SEEDS:
        folder = cli.output / "cells" / f"{METHOD}__s{seed}"
        job = dict(method=METHOD, seed=seed, layer="E2", steps=acac.STEPS, protocol_sha=sha)
        sp, jp = folder / "STATUS.json", folder / "JOB.json"
        try:
            per.guard(cli.output)
            if jp.is_file() and base.read(jp) != job:
                raise ValueError("已有训练格身份不同")
            base.save(jp, job)
            if sp.is_file():
                status = base.read(sp)
                if (status["job"], status["real_steps"], status["evaluated_through_final"],
                        status["evaluation_sha"]) != (job, acac.STEPS, True, base.digest(folder / "EVALUATION.json")):
                    raise ValueError("已有完成标记与评估数据不一致")
            else:
                print(f"{folder.name}：开始或续训", flush=True)
                train(folder, cli, job, seed, cfg, rows, args, gym, np, torch)
                status = evaluate(folder, cli, job, cfg, bank, refs[seed], args, gym, np, torch)
                base.save(sp, status)
            completed[str(seed)] = status
            print(f"{folder.name}：完成", flush=True)
        except (KeyboardInterrupt, InterruptedError) as exc:
            print(f"暂停，原命令可续跑：{exc}", flush=True)
            return 130
        except Exception:
            errors[str(seed)] = traceback.format_exc()
            base.save(folder / "ERROR.json", dict(job=job, error=errors[str(seed)]))
            print(errors[str(seed)], flush=True)
        base.save(cli.output / "SUMMARY.json", dict(method=METHOD, baseline=BASELINE, completed=completed, errors=errors))
    if len(completed) != len(acac.SEEDS) or errors:
        return 1

    def average(vals):
        return mean(vals) if None not in vals else None

    rates = []
    for rate in acac.RATES:
        cluster = [next(row for row in s["rates"] if row["rate"] == rate) for s in completed.values()]
        new = average([r["per_aircraft"]["mean_att_min"] for r in cluster])
        ref = average([r["baseline_acac_per_aircraft"]["mean_att_min"] for r in cluster])
        rates.append(dict(rate=rate, att_min=new, baseline_att_min=ref,
                          delta_att_min=None if None in (new, ref) else new-ref,
                          completion=average([r["per_aircraft"]["completion"] for r in cluster])))
    base.save(cli.output / "RUN_COMPLETE.json", dict(method=METHOD, baseline=BASELINE, cells=len(completed),
              real_steps=len(completed)*acac.STEPS, protocol_sha=sha, rates=rates))
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("config", "train-trace", "harl-dir", "base-output", "baseline-per-aircraft", "output"):
        p.add_argument("--"+option, required=True, type=Path)
    p.add_argument("--allow-trusted-checkpoints", action="store_true", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli = p.parse_args()
    cli.method = "ACAC_FULL"  # 选择原训练器与评估器的 ACAC 网络、优势和采样分支。
    for k, v in vars(cli).items():
        if isinstance(v, Path):
            setattr(cli, k, v.resolve())
    for src in (cli.base_output, cli.baseline_per_aircraft):
        if src == cli.output or src in cli.output.parents or cli.output in src.parents:
            p.error("输出不得与基线档案重叠")
    with base.lock_run(cli.output):
        return run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
