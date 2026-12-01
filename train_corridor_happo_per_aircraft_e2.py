"""E2 逐架 HAPPO：同原逐架 MAPPO/ACAC 的执行接口，保留 HAPPO 顺序比率传递。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import time
import traceback

import replay_corridor_density_wave_e2 as replay
import train_corridor_acac_mappo_e2 as acac
import train_corridor_per_aircraft_e2 as per
import train_eval_corridor_uagmc_happo_mappo as base


METHOD = "HAPPO_PER_AIRCRAFT"


def aircraft_groups(np, events, dim):
    air = per.packed_air(np, events, dim)
    # 每一个数组单元的编号与 HARL 的时间 × 环境展平顺序一致。
    length, lanes = len(events), len(events[0])
    groups = np.asarray([k*lanes+j for j in range(lanes) for k in range(length)
                         for _ in events[k][j]], dtype=np.int64)
    chosen = air["legal"].sum(1) >= 2
    bins = [[] for _ in range(length*lanes)]
    for i in np.flatnonzero(chosen):
        bins[groups[i]].append(int(i))
    return air, bins


def happo_minute_update(np, torch, args, actors, critic, pbuf, cbuf, vn, air, bins, audit):
    device = next(actors[1].actor.parameters()).device
    adv = cbuf.returns[:-1] - vn.denormalize(cbuf.value_preds[:-1])
    raw_adv = adv.reshape(-1)
    factor = np.ones(raw_adv.size, dtype=np.float32)
    p_obs = pbuf.obs[:-1].reshape(len(factor), -1)
    p_actions = pbuf.actions.reshape(len(factor), -1)
    p_masks = pbuf.masks[:-1].reshape(len(factor), 1)
    p_active = pbuf.active_masks[:-1].reshape(len(factor), 1)
    p_old = pbuf.action_log_probs.reshape(len(factor), -1)
    live = np.asarray([i for i, rows in enumerate(bins) if rows], np.int64)
    normalized = ((raw_adv - raw_adv[live].mean()) / (raw_adv[live].std() + 1e-5)
                  if len(live) else raw_adv)
    tabs = int(args["actor_num_mini_batch"])

    def rnn(n):
        return np.zeros((n, args["recurrent_n"], args["hidden_sizes"][-1]), np.float32)

    def passenger(ix):
        lp, _, _ = actors[0].evaluate_actions(p_obs[ix], rnn(len(ix)), p_actions[ix],
                                               p_masks[ix], None, p_active[ix])
        return lp - torch.as_tensor(p_old[ix], device=device)

    def aircraft(minutes):
        rows = [bins[m] for m in minutes]
        ix = np.asarray([i for bucket in rows for i in bucket], np.int64)
        index = torch.as_tensor(np.repeat(np.arange(len(rows)), [len(r) for r in rows]), device=device)
        ones = np.ones((len(ix), 1), np.float32)
        lp, ent, _ = actors[1].evaluate_actions(air["obs"][ix], rnn(len(ix)), air["action"][ix, None],
                                              ones, air["legal"][ix].astype(np.float32), ones)
        delta = lp.reshape(-1) - torch.as_tensor(air["logp"][ix], device=device)
        # 同一分钟的条件概率连乘，即先把 log-ratio 相加，再由 HAPPO 裁剪整分钟比率。
        joint = delta.new_zeros(len(minutes)).index_add(0, index, delta)
        return joint, ent, delta

    def checked_ratio(delta):
        ratio = torch.exp(delta)
        if not torch.isfinite(ratio).all():
            raise FloatingPointError("HAPPO 分钟联合比率非有限")
        return ratio

    def blocks(indices):
        return (b for b in np.array_split(indices, tabs) if len(b))

    if audit:
        with torch.no_grad():
            value = max(float(passenger(b).abs().max()) for b in blocks(np.arange(len(factor))))
            plane = max((float(aircraft(b)[2].abs().max()) for b in blocks(live)), default=0.)
        if not max(value, plane) <= 3e-4:
            raise ValueError(f"HAPPO 旧 log-prob 重建误差：乘客={value:.3g}，飞机={plane:.3g}")
        print(f"首 rollout 行为概率核对通过：乘客={value:.3g}，飞机={plane:.3g}", flush=True)

    order = torch.randperm(2).tolist()
    for position, role in enumerate(order):
        actor = actors[role]
        if role == 0:
            # 乘客侧调用原 HAPPO 训练器，输入来自先更新的角色比率（若有）。
            pbuf.update_factor(factor.reshape(*adv.shape))
            actor.train(pbuf, adv.copy(), "EP")
            if position == 0:
                with torch.no_grad():
                    for b in blocks(np.arange(len(factor))):
                        factor[b] *= checked_ratio(passenger(b).sum(-1)).cpu().numpy()
        elif len(live):
            for _ in range(actor.ppo_epoch):
                for b in blocks(np.random.permutation(live)):
                    log_ratio, entropy, _ = aircraft(b)
                    ratio = checked_ratio(log_ratio)
                    a = torch.as_tensor(normalized[b], device=device)
                    f = torch.as_tensor(factor[b], device=device)
                    clip = torch.clamp(ratio, 1-actor.clip_param, 1+actor.clip_param)
                    loss = -(f*torch.minimum(ratio*a, clip*a)).mean() - actor.entropy_coef*entropy
                    if not torch.isfinite(loss):
                        raise FloatingPointError("逐架 HAPPO 损失非有限")
                    actor.actor_optimizer.zero_grad()
                    loss.backward()
                    if actor.use_max_grad_norm:
                        torch.nn.utils.clip_grad_norm_(actor.actor.parameters(), actor.max_grad_norm,
                                                       error_if_nonfinite=True)
                    actor.actor_optimizer.step()
            if position == 0:
                with torch.no_grad():
                    for b in blocks(live):
                        factor[b] *= checked_ratio(aircraft(b)[0]).cpu().numpy()
        if not np.isfinite(factor).all():
            raise FloatingPointError("跨角色更新因子非有限")
    critic.train(cbuf, vn)
    return order


def train(folder, cli, job, cfg, rows, args, gym, np, torch):
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
    from harl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP

    resume = folder / "RESUME.json"
    ptr = base.read(resume) if resume.is_file() else None
    initial = int(ptr["real_steps"]) if ptr else 0
    if initial % base.ROLLOUT or not 0 <= initial <= acac.STEPS:
        raise ValueError("断点不是完整物理 rollout")
    files = acac.checked_pointer(folder, ptr, initial) if ptr else None
    if initial == acac.STEPS:
        return
    base.set_seed(job["seed"], np, torch)
    lanes, length = base.LANES, base.LENGTH
    vec = SubprocVecEnv([lambda: per.make_lane(gym, np, cfg, rows)
                         for _ in range(lanes)], start_method="spawn")
    norm, failed = None, True
    try:
        norm = VecNormalize.load(str(files[1]), vec) if files else VecNormalize(
            vec, norm_obs=True, norm_reward=False, gamma=args["gamma"])
        if not norm.norm_obs or norm.norm_reward:
            raise ValueError("必须继承原观测归一化开关，不能归一化奖励")
        norm.training = True
        device = torch.device(cli.device)
        actors, critic, vn = base.build_pair("HAPPO", args, norm.observation_space, norm.action_space, device)
        total = Counter()
        if files:
            state = torch.load(files[0], map_location="cpu", weights_only=False)
            if (state["job"], state["real_steps"]) != (job, initial):
                raise ValueError("断点属于不同训练格")
            for actor, weights, opt in zip(actors, state["actors"], state["optimizers"], strict=True):
                actor.actor.load_state_dict(weights)
                actor.actor_optimizer.load_state_dict(opt)
            critic.critic.load_state_dict(state["critic"])
            critic.critic_optimizer.load_state_dict(state["critic_optimizer"])
            for k in acac.VALUE_KEYS:
                getattr(vn, k).copy_(state["value_statistics"][k])
            base.rng_restore(state["rng"], device, np, torch)
            total.update(state["audit"])
        space = norm.observation_space
        pbuf = OnPolicyActorBuffer(args, space, norm.action_space)
        cbuf = OnPolicyCriticBufferEP(args, space)
        zeros = np.zeros((lanes, args["recurrent_n"], args["hidden_sizes"][-1]), np.float32)
        ones = np.ones((lanes, 1), np.float32)
        mask = ones.copy()
        obs = per.normalize(norm, vec.reset(), update=True)
        real, began = initial, time.monotonic()

        def live(phase, counts):
            base.save(folder / "LIVE.json", dict(phase=phase, real_steps=real,
                real_fps=(real-initial)/max(1., time.monotonic()-began), **dict(counts)))

        while real < acac.STEPS:
            per.guard(cli.output)
            at = real
            pbuf.step = cbuf.step = 0
            events = [[[] for _ in range(lanes)] for _ in range(length)]
            counts = Counter()
            for net in (*actors, critic):
                net.prep_rollout()
                net.lr_decay(real, acac.STEPS)
            for k in range(length):
                with torch.no_grad():
                    vp, _ = critic.get_values(obs, zeros, mask)
                    ap, lp, _ = actors[0].get_actions(obs, zeros, mask)
                    pbuf.obs[k], pbuf.masks[k], cbuf.share_obs[k] = obs, mask, obs
                    raw, reward, done, infos = vec.step(ap.cpu().numpy().ravel())
                    if np.any(done) or np.any(reward):
                        raise AssertionError("乘客阶段不得推进分钟或计奖")
                    legal = np.asarray([i["legal"] for i in infos], bool)
                    # 每分钟只更新一次飞机阶段的归一化统计，和既有逐架训练一致。
                    norm.obs_rms.update(raw)
                    while legal.any():
                        ix = np.flatnonzero(legal.any(1))
                        xo, lm = per.normalize(norm, raw[ix]), legal[ix]
                        aa, la, _ = actors[1].get_actions(xo, zeros[ix], mask[ix],
                                                          available_actions=lm.astype(np.float32))
                        a, l = aa.cpu().numpy().ravel(), la.cpu().numpy().ravel()
                        if not lm[np.arange(len(ix)), a].all() or not np.isfinite(l).all():
                            raise AssertionError("逐架动作不合法或概率异常")
                        commands = np.full(lanes, per.WAIT, np.int64)
                        commands[ix] = a
                        for j, env in enumerate(ix):
                            events[k][env].append((xo[j], lm[j], a[j], l[j], k))
                        raw, reward, done, infos = vec.step(commands)
                        if np.any(done) or np.any(reward):
                            raise AssertionError("逐架预约不得推进分钟或计奖")
                        legal = np.asarray([i["legal"] for i in infos], bool)
                    raw, reward, done, infos = vec.step(np.full(lanes, per.FINISH, np.int64))
                    if any(i["physical_increment"] != 1 for i in infos):
                        raise AssertionError("每个环境每分钟只计一个真实步")
                    nxt = per.normalize(norm, raw, update=True)
                    nxt_mask = (~done).astype(np.float32)[:, None]
                    bad = np.asarray([[0. if i.get("TimeLimit.truncated") else 1.] for i in infos], np.float32)
                    pbuf.insert(nxt, zeros, ap.cpu().numpy(), lp.cpu().numpy(), nxt_mask, ones)
                    cbuf.insert(nxt, zeros, vp.cpu().numpy(), reward[:, None], nxt_mask, bad)
                    for j, info in enumerate(infos):
                        if len(events[k][j]) != info["aircraft_atoms"]:
                            raise AssertionError("动作缓冲和实际执行不一致")
                        counts["aircraft_atoms"] += info["aircraft_atoms"]
                        counts["aircraft_choice_atoms"] += info["aircraft_choice_atoms"]
                        counts["multi_aircraft_minutes"] += info["aircraft_atoms"] >= 2
                        counts["air_reserved"] += info["air_reserved"]
                    obs, mask = nxt, nxt_mask
                    real += lanes
                if (k+1) % 256 == 0:
                    live("collect_real", total+counts)
            live("update", total+counts)
            with torch.no_grad():
                tail, _ = critic.get_values(obs, zeros, mask)
            cbuf.compute_returns(tail.cpu().numpy(), vn)
            for net in (*actors, critic):
                net.prep_training()
            air, bins = aircraft_groups(np, events, space.shape[0])
            del events
            order = happo_minute_update(np, torch, args, actors, critic, pbuf, cbuf, vn, air, bins, at == initial)
            del air, bins
            pbuf.after_update()
            cbuf.after_update()
            total.update(counts)
            state = dict(job=job, real_steps=real, actors=[x.actor.state_dict() for x in actors],
                optimizers=[x.actor_optimizer.state_dict() for x in actors], critic=critic.critic.state_dict(),
                critic_optimizer=critic.critic_optimizer.state_dict(),
                value_statistics={k: getattr(vn, k).detach().cpu() for k in acac.VALUE_KEYS},
                rng=base.rng_snapshot(np, torch), audit=dict(total))
            base.save_generation(folder, real, acac.STEPS, acac.MARKS, norm,
                                 lambda p: torch.save(state, p), ".pt")
            base.save(folder / "updates" / f"{real:09d}.json", dict(order=order, **dict(counts)))
            live("trained_rollout", total)
        failed = False
    finally:
        acac.close_vector(norm if norm is not None else vec, failed)


def evaluate(folder, cli, job, cfg, bank, args, gym, np, torch):
    data, final = [], [r for r in bank if r[1] == "final"]
    seed = job["seed"]
    priority = cli.transfer_output / "pressure" / f"E2__HAPPO__s{seed}"
    with replay.bundle(cli, cfg, final[0][2], METHOD, folder, args, gym, np, torch) as (model, ptr):
        signature = [job["protocol_sha"], ptr["model_sha"], ptr["norm_sha"]]
        for rate in acac.RATES:
            for name, _, rows in final:
                t0 = rows[0].time_min
                dense = [replace(r, time_min=t0+(r.time_min-t0)/rate) for r in rows]
                _, bounds = replay.wave(dense)
                for rng in replay.POLICY_SEEDS:
                    per.guard(cli.output)
                    path = folder / "pressure" / f"{rate:.1f}" / f"{name}_{rng}.json"
                    if path.is_file():
                        row = base.read(path)
                        if row["signature"] != signature:
                            raise ValueError("回放合同已改变")
                    else:
                        result = replay.play(cfg, dense, bounds, METHOD, rng, model, args, np, torch)
                        row = dict(signature=signature, rate=rate, trace=name, policy_seed=rng,
                                   metrics=result["metrics"], aircraft_atoms=sum(m["aircraft_atoms"] for m in result["minutes"]),
                                   aircraft_choice_atoms=sum(m["aircraft_choice_atoms"] for m in result["minutes"]))
                        base.save(path, row)
                    ref = priority / f"{rate:.1f}" / f"{name}_{rng}.json"
                    ref_row = base.read(ref) if ref.is_file() else None
                    if ref_row and (ref_row["rate"], ref_row["trace"], ref_row["policy_seed"]) != (rate, name, rng):
                        raise ValueError("旧 HAPPO 回放键不匹配")
                    data.append(dict(**row, priority_metrics=ref_row["metrics"] if ref_row else None))
            print(f"{folder.name}：压力 {rate:.1f}× 完成", flush=True)
    out = folder / "EVALUATION.json"
    rates = []
    for rate in acac.RATES:
        group = [r for r in data if r["rate"] == rate]
        refs = [{"metrics": r["priority_metrics"]} for r in group if r["priority_metrics"] is not None]
        if len(group) != 12:
            raise ValueError("每档必须有 12 条逐架评估")
        new = acac.summarize(group)
        old = acac.summarize(refs) if len(refs) == len(group) else None
        rates.append(dict(rate=rate, per_aircraft=new, priority=old, priority_matches=len(refs)))
    base.save(out, dict(rows=data, rates=rates))
    return dict(job=job, real_steps=acac.STEPS, evaluated_through_final=True,
                evaluation_sha=base.digest(out), episodes=len(data),
                rates=rates, priority_matches=sum(r["priority_metrics"] is not None for r in data))


def run(cli):
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定 CUDA，但当前不可用")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    versions = dict(torch=str(torch.__version__), numpy=np.__version__, sb3=sb3.__version__, gymnasium=gym.__version__)
    cfg, rows, bank, original = acac.bank_for(cli, versions)
    args, _, vendor = base.harl_vendor(cli.harl_dir, np, torch)
    if base.read(cli.transfer_output / "PROTOCOL.json")["source_protocol"] != original:
        raise ValueError("优先级 HAPPO 参考与本次 E2 合同不匹配")
    if args["use_recurrent_policy"] or args["use_naive_recurrent_policy"] or not args["use_policy_active_masks"]:
        raise ValueError("逐架训练要求已有 HAPPO 前馈/掩码合同")
    path = cli.output / "PROTOCOL.json"
    manifest = acac.canonical(dict(method=METHOD, base_protocol=original, config=asdict(cfg),
        runtime=versions, device=cli.device, seeds=acac.SEEDS, steps=acac.STEPS, eval_rates=acac.RATES,
        harl_args=args, harl_files=vendor, code={Path(f).name: base.digest(Path(f)) for f in
        (__file__, replay.__file__, per.__file__, acac.__file__, base.__file__)},
        update="随机角色顺序；飞机合法动作形成分钟联合比率；先更新角色的分钟比率传给后更新角色",
        resume="恢复权重、优化器、归一化、RNG；环境从新回合开始"))
    if path.exists() and base.read(path) != manifest:
        raise ValueError("输出目录已有不同训练合同")
    base.save(path, manifest)
    base.save(cli.output / "DEMAND_BANK.json", dict(train=[asdict(r) for r in rows],
        **{n: [asdict(r) for r in trace] for n, _, trace in bank}))
    sha = base.digest(path)
    completed, errors = [], {}
    for seed in acac.SEEDS:
        folder = cli.output / "cells" / f"{METHOD}__s{seed}"
        job = dict(seed=seed, method=METHOD, steps=acac.STEPS, layer="E2", protocol_sha=sha)
        jp, status = folder / "JOB.json", folder / "STATUS.json"
        try:
            per.guard(cli.output)
            if jp.exists() and base.read(jp) != job:
                raise ValueError("训练格身份不一致")
            base.save(jp, job)
            if status.exists():
                result = base.read(status)
                if (result["job"], result["real_steps"], result["evaluation_sha"]) != (
                        job, acac.STEPS, base.digest(folder / "EVALUATION.json")):
                    raise ValueError("完成记录不符")
            else:
                print(f"{folder.name}：开始或继续", flush=True)
                train(folder, cli, job, cfg, rows, args, gym, np, torch)
                base.save(status, evaluate(folder, cli, job, cfg, bank, args, gym, np, torch))
            completed.append(seed)
            print(f"{folder.name}：训练与评估完成", flush=True)
        except (KeyboardInterrupt, InterruptedError) as exc:
            print(f"{folder.name}：暂停，原命令可续跑：{exc}", flush=True)
            return 130
        except Exception:
            errors[str(seed)] = traceback.format_exc()
            base.save(folder / "ERROR.json", dict(job=job, error=errors[str(seed)]))
            print(errors[str(seed)], flush=True)
        base.save(cli.output / "PROGRESS.json", dict(completed=completed, expected=4, errors=errors))
    if not errors and len(completed) == 4:
        base.save(cli.output / "RUN_COMPLETE.json", dict(method=METHOD, cells=4, real_steps=4*acac.STEPS))
        return 0
    return 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "train-trace", "harl-dir", "base-output", "transfer-output", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--allow-trusted-checkpoints", action="store_true", required=True)
    cli = p.parse_args()
    for key, val in vars(cli).items():
        if isinstance(val, Path):
            setattr(cli, key, val.resolve())
    cli.output = cli.output / METHOD
    if any(src == cli.output or src in cli.output.parents or cli.output in src.parents
           for src in (cli.base_output, cli.transfer_output)):
        p.error("实验输出不能覆盖旧结果")
    with base.lock_run(cli.output):
        return run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
