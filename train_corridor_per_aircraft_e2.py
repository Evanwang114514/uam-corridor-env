"""E2 逐架重定位：独立入口，从零训练 ACAC Full 或原版 MAPPO。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import shutil
import time
import traceback

import train_corridor_acac_mappo_e2 as acac
import train_eval_corridor_uagmc_happo_mappo as base


STATIONS = base.STATIONS
METHODS = {"ACAC_FULL": "ACAC_FULL_PER_AIRCRAFT", "MAPPO": "MAPPO_PER_AIRCRAFT"}
WAIT, FINISH = -1, -2


def make_lane(gym, np, cfg, rows):
    """只替换飞机阶段；原环境、原优先级执行器和乘客接口都不修改。"""
    original = base.build_gym(gym, np)

    class Lane(gym.Env):
        def __init__(self):
            self.view = original(cfg, rows, "MAPPO")
            self.observation_space = self.view.observation_space
            self.action_space = self.view.action_space

        def reset(self, *, seed=None, options=None):
            obs, info = self.view.reset(seed=seed, options=options)
            self.plane = None
            return obs, dict(info, passenger_legal=self.view.focal() is not None)

        def close(self):
            return self.view.close()

        def _offer(self, first=None):
            e = self.view.env
            self.plane = None
            for p in self.remaining_planes:
                legal = tuple(s in e.dep and self.remaining.get(s, 0) > 0 and e._can_return(p, s)
                              for s in STATIONS)
                if any(legal):
                    self.plane, self.legal = p, legal
                    return (self.view.observation(post=True, focal=self.focal)
                            if first is None else first), 0., False, False, {"legal": legal}
            # 无动作的通道占位，不更新归一化、GRU 或训练缓冲。
            return self.mid, 0., False, False, {"legal": (False,) * len(STATIONS)}

        def step(self, action):
            action = int(action)
            e = self.view.env
            if self.view.phase == 0:
                if not 0 <= action < len(STATIONS):
                    raise ValueError("乘客阶段需选择合法的站点编号")
                self.focal = self.view.focal()
                self.mid, r, done, trunc, info = self.view.step(action)
                if r != 0 or done or trunc or info["physical_increment"] != 0:
                    raise AssertionError("乘客阶段不得推进分钟或产生奖励")
                self.tick = e.now
                if self.tick % e._ticks(cfg.decision_min):
                    raise AssertionError("调机发生在非原生分钟边界")
                self.remaining = {s: len(e.queue[s]) for s in e.dep}
                self.remaining_planes = iter(e._return_planes())
                self.atom_count = self.choice_count = self.reserved = 0
                return self._offer(first=self.mid)
            if action == WAIT and self.plane is None:
                return self.mid, 0., False, False, {"legal": (False,) * len(STATIONS)}
            if action == FINISH and self.plane is None:
                s = self.view.stat
                s["air_minutes"] += 1
                s["air_no_opportunity"] += self.atom_count == 0
                s["aircraft_atoms"] += self.atom_count
                s["aircraft_choice_atoms"] += self.choice_count
                s["multi_aircraft_minutes"] += self.atom_count >= 2
                s["multi_dispatch_minutes"] += self.reserved >= 2
                obs, reward, done, trunc, info = self.view.advance()
                if info["physical_increment"] != 1:
                    raise AssertionError("飞机批次必须且只能推进一次原生物理分钟")
                return obs, reward, done, trunc, dict(
                    info, passenger_legal=self.view.focal() is not None,
                    aircraft_atoms=self.atom_count, aircraft_choice_atoms=self.choice_count,
                    air_reserved=self.reserved)
            if self.plane is None or not 0 <= action < len(STATIONS) or not self.legal[action]:
                raise AssertionError("不得派发掩码外目的站，或跳过未处理的飞机")
            dest = STATIONS[action]
            self.atom_count += 1
            self.choice_count += sum(self.legal) > 1
            self.view.stat["requested_" + dest] += 1
            result = e._dispatch(self.plane, dest)
            if result == "charging":
                self.view.stat["air_charge_only"] += 1
            elif result == "reserved":
                self.remaining[dest] = max(0, self.remaining[dest] - cfg.seats)
                self.reserved += 1
                self.view.stat["air_dispatched"] += 1
                self.view.stat["executed_" + dest] += 1
            else:
                raise AssertionError(f"合法检查后出现未预期的派机结果：{result}")
            if e.now != self.tick:
                raise AssertionError("逐架预约不得推进物理时钟")
            return self._offer()

    return Lane()


def normalize(norm, obs, update=False):
    # 不更新奖励统计；继续使用原 VecNormalize 和原归一化采样频率。
    if update:
        norm.obs_rms.update(obs)
    return norm.normalize_obs(obs)


def packed_air(np, events, dim):
    # 按通道、物理分钟和实际派机顺序存储，不分配全机队宽度的稠密数组。
    length, lanes = len(events), len(events[0])
    offsets = np.empty((length + 1, lanes), np.int64)
    flat = []
    for lane in range(lanes):
        for k in range(length):
            offsets[k, lane] = len(flat)
            flat.extend(events[k][lane])
        offsets[length, lane] = len(flat)
    if not flat:
        return dict(offsets=offsets, obs=np.empty((0, dim), np.float32),
                    legal=np.empty((0, 3), bool), action=np.empty(0, np.int64),
                    logp=np.empty(0, np.float32), minute=np.empty(0, np.int32))
    x, mask, actions, logp, minute = zip(*flat, strict=True)
    return dict(offsets=offsets, obs=np.stack(x), legal=np.asarray(mask, dtype=bool),
                action=np.asarray(actions, dtype=np.int64), logp=np.asarray(logp, dtype=np.float32),
                minute=np.asarray(minute, dtype=np.int32))


def acac_update(torch, np, args, actors, critic, opts, vc, vn, data, air, audit):
    """沿用物理分钟 Macro-GAE；多个飞机动作共用本分钟优势，各自做 PPO 裁剪。"""
    device = next(critic.parameters()).device
    t = lambda x: torch.as_tensor(x, device=device)
    values = vn.denormalize(data["value"].reshape(-1, 1)).reshape(data["value"].shape)
    offsets = air["offsets"]
    counts = np.diff(offsets, axis=0)
    p_valid = data["p_valid"]
    adv, keep = acac.advantages(np, data["reward"], values, data["done"], data["truncated"],
                                p_valid | (counts > 0), args["gamma"], args["gae_lambda"], True)
    ret = adv + values[:-1]
    a_adv = np.concatenate([np.repeat(adv[:, j], counts[:, j]) for j in range(base.LANES)])
    choice = air["legal"].sum(axis=1) > 1
    norm_adv = lambda v: (v - v.mean()) / (v.std() + 1e-5) if len(v) else v
    p_adv = np.zeros_like(adv)
    p_adv[p_valid] = norm_adv(adv[p_valid])
    a_adv[choice] = norm_adv(a_adv[choice])
    block = int(args["data_chunk_length"])
    chunks = acac.segments(np, data["done"], block)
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
            # 当分钟 Critic 不得读取当前分钟任何一个飞机动作之后的历史。
            memory = torch.cat((h[:, None], history), 1)
            return memory.gather(1, t(prev)[..., None].expand(-1, -1, h.shape[-1]))
        return history[t(rr), t(qq)]

    def distributions(geom, role):
        lane, _, grid, _, hit, _, _, _, idx, _, _ = geom
        if role == 0:
            if not hit.any():
                return None
            i, j = grid[hit], np.broadcast_to(lane[:, None], grid.shape)[hit]
            h = p_roll(actors[0].history, "actor_h", geom)[t(hit)]
            logits = actors[0].head(h)
            return torch.distributions.Categorical(logits=logits), data["p_action"][i, j], data["p_logp"][i, j], p_adv[i, j]
        active = choice[idx]
        if not active.any():
            return None
        h = a_roll(actors[1].history, "actor_h", geom)[t(active)]
        idx = idx[active]
        logits = actors[1].head(h).masked_fill(~t(air["legal"][idx]), -torch.inf)
        return torch.distributions.Categorical(logits=logits), air["action"][idx], air["logp"][idx], a_adv[idx]

    def minibatches(epochs, number):
        for _ in range(epochs):
            for ii in np.array_split(np.random.permutation(len(chunks)), number):
                if len(ii):
                    yield geometry(ii)

    if audit:
        error = 0.
        with torch.no_grad():
            for geom in minibatches(1, args["actor_num_mini_batch"]):
                for role in range(2):
                    out = distributions(geom, role)
                    if out is not None:
                        dist, action, old, _ = out
                        delta = (dist.log_prob(t(action)) - t(old)).abs()
                        if not torch.isfinite(delta).all():
                            raise FloatingPointError("ACAC 旧概率重建出现非有限值")
                        error = max(error, float(delta.max()))
        if not error <= 3e-4:
            raise RuntimeError(f"ACAC 逐架旧 log-prob 重建误差过大：{error}")
        metrics["first_logp_error"] = error
        n["first_logp_error"] = 1

    for geom in minibatches(args["ppo_epoch"], args["actor_num_mini_batch"]):
        for role in range(2):
            out = distributions(geom, role)
            if out is None:
                continue
            dist, action, old, goal = out
            ratio = (dist.log_prob(t(action)) - t(old)).exp()
            clip = args["clip_param"]
            loss = -torch.minimum(ratio * t(goal), ratio.clamp(1 - clip, 1 + clip) * t(goal)).mean()
            acac.optimize(torch, opts[role], actors[role], loss - args["entropy_coef"] * dist.entropy().mean(), args)
            metrics[f"actor_{role}"] += loss.item()
            n[f"actor_{role}"] += 1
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
    return {k: v / n[k] for k, v in metrics.items()}


def mappo_air_update(np, torch, actor, args, adv, air, audit):
    """以真实逐架样本调用原 HARL MAPPO.update，不把占位当作动作。"""
    selected = np.flatnonzero(air["legal"].sum(1) > 1)
    if not len(selected):
        return {}
    counts = np.diff(air["offsets"], axis=0)
    a = np.concatenate([np.repeat(adv[:, j, 0], counts[:, j]) for j in range(base.LANES)])[selected]
    a = ((a - a.mean()) / (a.std() + 1e-5))[:, None]
    obs, actions, logp = air["obs"], air["action"][:, None], air["logp"][:, None]
    mask = air["legal"].astype(np.float32)
    rnn = np.zeros((len(selected), args["recurrent_n"], args["hidden_sizes"][-1]), np.float32)
    ones = np.ones((len(selected), 1), np.float32)
    stats = Counter()
    if audit:
        error = 0.
        with torch.no_grad():
            for ix in np.array_split(np.arange(len(selected)), args["actor_num_mini_batch"]):
                if not len(ix):
                    continue
                src = selected[ix]
                lp, _, _ = actor.evaluate_actions(obs[src], rnn[ix], actions[src], ones[ix], mask[src], ones[ix])
                delta = np.abs(lp.cpu().numpy() - logp[src])
                if not np.isfinite(delta).all():
                    raise FloatingPointError("MAPPO 旧概率重建出现非有限值")
                error = max(error, float(delta.max()))
        if not error <= 3e-4:
            raise RuntimeError(f"MAPPO 逐架旧 log-prob 重建误差过大：{error}")
        stats["first_logp_error"] = error
    count = 0
    for _ in range(args["ppo_epoch"]):
        for ix in np.array_split(np.random.permutation(len(selected)), args["actor_num_mini_batch"]):
            if not len(ix):
                continue
            src = selected[ix]
            loss, entropy, _, _ = actor.update(
                (obs[src], rnn[ix], actions[src], ones[ix], ones[ix], logp[src], a[ix], mask[src]))
            stats["air_policy_loss"] += loss.item()
            stats["air_entropy"] += entropy.item()
            count += 1
    return {k: (v if k == "first_logp_error" else v / count) for k, v in stats.items()}


def build_models(torch, args, norm, use_acac, device):
    from harl.algorithms.critics.v_critic import VCritic
    from harl.common.valuenorm import ValueNorm

    space = norm.observation_space
    if not use_acac:
        actors, critic, vn = base.build_pair("MAPPO", args, space, norm.action_space, device)
        return actors, critic, vn, None, None
    Actor, Critic, width = acac.model_types(torch)
    dim = space.shape[0]
    actors = [Actor(dim, True).to(device) for _ in range(2)]
    critic = Critic(dim, True, True).to(device)
    vn = ValueNorm(1, device=device)
    vc = VCritic(args, space, device=device)
    opts = [torch.optim.Adam(net.parameters(), lr=args["lr" if i < 2 else "critic_lr"],
                             eps=args["opti_eps"], weight_decay=args["weight_decay"])
            for i, net in enumerate([*actors, critic])]
    return actors, critic, vn, (vc, opts), width


def save_weights(actors, critic, extra, use_acac):
    if use_acac:
        return dict(weights=[n.state_dict() for n in [*actors, critic]],
                    optimizers=[o.state_dict() for o in extra[1]])
    return dict(weights=[a.actor.state_dict() for a in actors] + [critic.critic.state_dict()],
                optimizers=[a.actor_optimizer.state_dict() for a in actors] +
                           [critic.critic_optimizer.state_dict()])


def load_weights(state, actors, critic, extra, vn, use_acac, optimizers=False):
    if use_acac:
        nets, opts = [*actors, critic], extra[1]
    else:
        nets = [a.actor for a in actors] + [critic.critic]
        opts = [a.actor_optimizer for a in actors] + [critic.critic_optimizer]
    for net, w in zip(nets, state["weights"], strict=True):
        net.load_state_dict(w, strict=True)
    for k in acac.VALUE_KEYS:
        getattr(vn, k).copy_(state["value_statistics"][k])
    if optimizers:
        for opt, src in zip(opts, state["optimizers"], strict=True):
            opt.load_state_dict(src)


def guard(out):
    if (out / "STOP_REQUESTED").exists() or shutil.disk_usage(out).free < 5 * 2**30:
        raise InterruptedError("发现暂停标记或剩余磁盘不足 5 GiB；保留最近恢复点")


def train_cell(folder, cli, job, seed, cfg, rows, args, gym, np, torch):
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
    from harl.common.buffers.on_policy_actor_buffer import OnPolicyActorBuffer
    from harl.common.buffers.on_policy_critic_buffer_ep import OnPolicyCriticBufferEP

    use_acac = cli.method == "ACAC_FULL"
    lane, length = base.LANES, base.LENGTH
    device = torch.device(cli.device)
    t = lambda x: torch.as_tensor(x, device=device)
    meta = base.read(folder / "RESUME.json") if (folder / "RESUME.json").exists() else None
    start = int(meta["real_steps"]) if meta else 0
    if start % base.ROLLOUT or not 0 <= start <= acac.STEPS:
        raise ValueError("恢复点不在合法物理 rollout 边界")
    if meta:
        model_file, norm_file = acac.checked_pointer(folder, meta, start)
    if start == acac.STEPS:
        return

    base.set_seed(seed, np, torch)
    vector = SubprocVecEnv([lambda: make_lane(gym, np, cfg, rows) for _ in range(lane)], start_method="spawn")
    norm = None
    failed = True
    try:
        norm = (VecNormalize.load(str(norm_file), vector) if meta else
                VecNormalize(vector, norm_obs=True, norm_reward=False, gamma=args["gamma"]))
        if not norm.norm_obs or norm.norm_reward:
            raise ValueError("观测/奖励归一化开关与原合同不符")
        norm.training = True
        actors, critic, vn, extra, width = build_models(torch, args, norm, use_acac, device)
        total = Counter()
        if meta:
            state = torch.load(model_file, map_location="cpu", weights_only=False)
            if (state["real_steps"], state["job"]) != (start, job):
                raise ValueError("恢复的训练状态不属于当前格")
            load_weights(state, actors, critic, extra, vn, use_acac, optimizers=True)
            base.rng_restore(state["rng"], device, np, torch)
            total.update(state["audit"])

        dim = norm.observation_space.shape[0]
        clock = np.ones(lane, np.int32)
        mask = np.ones((lane, 1), np.float32)
        ones = mask.copy()
        zeros = np.zeros((lane, args["recurrent_n"], args["hidden_sizes"][-1]), np.float32)
        if use_acac:
            ah = [torch.zeros((lane, width), device=device) for _ in range(2)]
            ch = [torch.zeros_like(ah[0]) for _ in range(2)]
        else:
            pbuf = OnPolicyActorBuffer(args, norm.observation_space, norm.action_space)
            cbuf = OnPolicyCriticBufferEP(args, norm.observation_space)
        # 与原入口一致，断点恢复网络、优化器、统计和 RNG，物理环境从新 episode 开始。
        obs = normalize(norm, vector.reset(), update=True)
        p_valid = np.asarray([x["passenger_legal"] for x in vector.reset_infos], bool)
        real, began = start, time.monotonic()

        def live(phase, counts):
            base.save(folder / "LIVE.json", dict(phase=phase, real_steps=real,
                real_fps=(real - start) / max(1., time.monotonic() - began),
                aircraft_atoms=counts["aircraft_atoms"],
                aircraft_choice_atoms=counts["aircraft_choice_atoms"],
                multi_aircraft_minutes=counts["multi_aircraft_minutes"]))

        while real < acac.STEPS:
            guard(cli.output)
            at = real
            counts = Counter()
            events = [[[] for _ in range(lane)] for _ in range(length)]
            if use_acac:
                vc, opts = extra
                for i, opt in enumerate(opts):
                    opt.param_groups[0]["lr"] = args["lr" if i < 2 else "critic_lr"] * (1. - real / acac.STEPS)
                dims = (length, lane)
                data = dict(p_obs=np.empty((*dims, dim), np.float32),
                            p_action=np.empty(dims, np.int64), p_logp=np.empty(dims, np.float32),
                            p_valid=np.empty(dims, bool), clock=np.empty(dims, np.int32),
                            actor_h=np.empty((*dims, 2, width), np.float32),
                            critic_h=np.empty((*dims, 2, width), np.float32),
                            value=np.empty((length + 1, lane), np.float32),
                            reward=np.empty(dims, np.float32), done=np.empty(dims, bool),
                            truncated=np.empty(dims, bool))
            else:
                for a in actors:
                    a.prep_rollout()
                    a.lr_decay(real, acac.STEPS)
                critic.prep_rollout()
                critic.lr_decay(real, acac.STEPS)
                pbuf.step = cbuf.step = 0

            for k in range(length):
                with torch.no_grad():
                    if use_acac:
                        data["p_obs"][k], data["p_valid"][k], data["clock"][k] = obs, p_valid, clock
                        data["actor_h"][k] = torch.stack(ah, 1).cpu().numpy()
                        data["critic_h"][k] = torch.stack(ch, 1).cpu().numpy()
                        ah[0] = actors[0].history.one(t(obs), t(clock), t(p_valid), ah[0])
                        ch[0] = critic.history[0].one(t(obs), t(clock), t(p_valid), ch[0])
                        dist = torch.distributions.Categorical(logits=actors[0].head(ah[0]))
                        ap = dist.sample()
                        lp = dist.log_prob(ap)
                        data["p_action"][k], data["p_logp"][k] = ap.cpu().numpy(), lp.cpu().numpy()
                        data["value"][k] = critic(ch[0], ch[1])[0].cpu().numpy()
                    else:
                        vp, _ = critic.get_values(obs, zeros, mask)
                        ap, lp, _ = actors[0].get_actions(obs, zeros, mask)
                        pbuf.obs[k], pbuf.masks[k], cbuf.share_obs[k] = obs, mask, obs
                    raw, reward, done, infos = vector.step(ap.cpu().numpy().ravel())
                    if np.any(reward) or np.any(done):
                        raise AssertionError("乘客提交不应计奖或结束分钟")
                    legal = np.asarray([x["legal"] for x in infos], bool)
                    first = True
                    while legal.any():
                        active = np.flatnonzero(legal.any(1))
                        # 与原入口一样，每分钟仅更新一次 post 观测统计；后续飞机只读当前统计。
                        if first:
                            norm.obs_rms.update(raw)
                            first = False
                            xo = normalize(norm, raw)[active]
                        else:
                            xo = normalize(norm, raw[active])
                        lm = legal[active]
                        if use_acac:
                            ix = t(active)
                            at_clock = t(clock[active])
                            valid = torch.ones(len(active), dtype=torch.bool, device=device)
                            new_h = actors[1].history.one(t(xo), at_clock, valid, ah[1][ix])
                            ah[1][ix] = new_h
                            ch[1][ix] = critic.history[1].one(t(xo), at_clock, valid, ch[1][ix])
                            dist = torch.distributions.Categorical(
                                logits=actors[1].head(new_h).masked_fill(~t(lm), -torch.inf))
                            aa = dist.sample()
                            la = dist.log_prob(aa)
                        else:
                            aa, la, _ = actors[1].get_actions(
                                xo, zeros[active], mask[active], available_actions=lm.astype(np.float32))
                        a, l = aa.cpu().numpy().ravel(), la.cpu().numpy().ravel()
                        if not lm[np.arange(len(active)), a].all() or not np.isfinite(l).all():
                            raise AssertionError("飞机动作不合法或 log-prob 不是有限值")
                        command = np.full(lane, WAIT, np.int64)
                        command[active] = a
                        for j, slot in enumerate(active):
                            events[k][slot].append((xo[j], lm[j], a[j], l[j], clock[slot]))
                        raw, reward, done, infos = vector.step(command)
                        if np.any(reward) or np.any(done):
                            raise AssertionError("逐架预约不应计奖或结束分钟")
                        legal = np.asarray([x["legal"] for x in infos], bool)
                    if first:
                        # 没有飞机时仍保留原 post 观测的统计更新；不创建训练动作。
                        norm.obs_rms.update(raw)
                    raw, reward, done, infos = vector.step(np.full(lane, FINISH, np.int64))
                    if any(i["physical_increment"] != 1 for i in infos):
                        raise AssertionError("不能把飞机动作计成真实物理步")
                    nxt = normalize(norm, raw, update=True)
                    truncated = np.asarray([i["TimeLimit.truncated"] for i in infos], bool)
                    next_mask = (~done).astype(np.float32)[:, None]
                    if use_acac:
                        data["reward"][k], data["done"][k], data["truncated"][k] = reward, done, truncated
                        ah = [h * t(next_mask) for h in ah]
                        ch = [h * t(next_mask) for h in ch]
                    else:
                        pbuf.insert(nxt, zeros, ap.cpu().numpy(), lp.cpu().numpy(), next_mask, ones)
                        cbuf.insert(nxt, zeros, vp.cpu().numpy(), reward[:, None], next_mask,
                                    (~truncated).astype(np.float32)[:, None])
                    for j, info in enumerate(infos):
                        n_atoms = info["aircraft_atoms"]
                        if n_atoms != len(events[k][j]):
                            raise AssertionError("真实逐架执行与 buffer 样本数不一致")
                        counts["aircraft_atoms"] += n_atoms
                        counts["aircraft_choice_atoms"] += info["aircraft_choice_atoms"]
                        counts["multi_aircraft_minutes"] += n_atoms >= 2
                        counts["dispatch_reserved"] += info["air_reserved"]
                        counts["multi_dispatch_minutes"] += info["air_reserved"] >= 2
                        counts["passenger_decisions"] += int(p_valid[j])
                    p_valid = np.asarray([(vector.reset_infos[j] if d else i)["passenger_legal"]
                                          for j, (i, d) in enumerate(zip(infos, done, strict=True))], bool)
                    obs, mask = nxt, next_mask
                    clock = np.where(done, 1, clock + 1)
                    real += lane
                if (k + 1) % 256 == 0:
                    live("collect_real", total + counts)

            air = packed_air(np, events, dim)
            del events
            if real - at != base.ROLLOUT or len(air["action"]) != counts["aircraft_atoms"]:
                raise AssertionError("每个 rollout 的预算或动作计数与合同不一致")
            live("update", total + counts)
            if use_acac:
                with torch.no_grad():
                    p = critic.history[0].one(t(obs), t(clock), t(p_valid), ch[0])
                    data["value"][-1] = critic(p, ch[1])[0].cpu().numpy()
                stats = acac_update(torch, np, args, actors, critic, opts, vc, vn, data, air, at == start)
                del data
            else:
                with torch.no_grad():
                    tail, _ = critic.get_values(obs, zeros, mask)
                cbuf.compute_returns(tail.cpu().numpy(), vn)
                for actor in actors:
                    actor.prep_training()
                critic.prep_training()
                advantages = cbuf.returns[:-1] - vn.denormalize(cbuf.value_preds[:-1])
                stats = mappo_air_update(np, torch, actors[1], args, advantages, air, at == start)
                stats["passenger"] = actors[0].train(pbuf, advantages.copy(), "EP")
                stats["critic"] = critic.train(cbuf, vn)
                number = lambda x: float(x.detach() if torch.is_tensor(x) else x)
                stats = {k: ({n: number(x) for n, x in v.items()} if isinstance(v, dict)
                             else float(v)) for k, v in stats.items()}
                pbuf.after_update()
                cbuf.after_update()
            del air
            total.update(counts)
            state = dict(job=job, real_steps=real, **save_weights(actors, critic, extra, use_acac),
                         value_statistics={k: getattr(vn, k).detach().cpu() for k in acac.VALUE_KEYS},
                         rng=base.rng_snapshot(np, torch), audit=dict(total))
            base.save_generation(folder, real, acac.STEPS, acac.MARKS, norm,
                                 lambda p: torch.save(state, p), ".pt")
            base.save(folder / "updates" / f"{real:09d}.json", dict(real_steps=real, audit=dict(counts),
                      real_fps=(real - start) / max(1., time.monotonic() - began), update=stats))
            live("trained_rollout", total)
        failed = False
    finally:
        acac.close_vector(norm if norm is not None else vector, failed)


def reference_rows(root, protocol, args, vendor, bank):
    """只读取原优先级的压力评估结果，不把旧模型当成新训练的初始化。"""
    source = base.read(root / "PROTOCOL.json")
    if (source.get("schema"), source.get("base_protocol"), source.get("harl_args"),
            source.get("harl_files"), source.get("rates"), source.get("seeds")) != (
            "acac_e2_legal_decision_event_mappo_v1", protocol, acac.canonical(args),
            vendor, list(acac.RATES), list(acac.SEEDS)):
        raise ValueError("原优先级对照的物理、需求、评估或 HARL 合同不匹配")
    names = [name for name, role, _ in bank if role == "final"]
    by_seed, provenance = {}, {}
    for seed in acac.SEEDS:
        cell = root / "cells" / f"ACAC_FULL__s{seed}"
        p = cell / "EVALUATION.json"
        status = base.read(cell / "STATUS.json")
        digest = base.digest(p)
        if not status["evaluated_through_final"] or status["real_steps"] != acac.STEPS:
            raise ValueError(f"原优先级参考没有完成：{cell.name}")
        if status.get("evaluation_sha") != digest:
            raise ValueError(f"原优先级参考评估 SHA 不符：{cell.name}")
        rows = {}
        for entry in base.read(p)["pressure"]:
            rate = entry["rate"]
            pairs = entry["pairs"]
            expected = {(rate, name, s) for name in names for s in (123, 124, 125)}
            if len(pairs) != len(expected) or {tuple(r["key"]) for r in pairs} != expected or rate in rows:
                raise ValueError(f"原优先级参考的压力回放键不完整：{cell.name}/{rate}")
            rows[rate] = entry
        if set(rows) != set(acac.RATES):
            raise ValueError("原优先级五档压力不齐全")
        by_seed[seed] = rows
        provenance[str(seed)] = dict(evaluation_sha=digest, source_cell=cell.name)
    return by_seed, provenance


def eval_cell(folder, cli, job, cfg, bank, refs, args, gym, np, torch):
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    use_acac = cli.method == "ACAC_FULL"
    root = "model" if use_acac else "mappo"
    device = torch.device("cpu")
    native, pressure = [], []
    factory = lambda rows: make_lane(gym, np, cfg, rows)

    @torch.no_grad()
    def episode(norm, actors, width, rows, seed, dense):
        # 沿用原评估种子和实验轨迹；动作调用次数不同，不声称两个接口抽样流逐动作相同。
        base.set_seed(seed, np, torch)
        lane = factory(rows)
        zeros = np.zeros((1, args["recurrent_n"], args["hidden_sizes"][-1]), np.float32)
        ones = np.ones((1, 1), np.float32)
        hidden = [torch.zeros((1, width)) for _ in range(2)] if use_acac else None

        def pick(role, ob, legal=None):
            obs = normalize(norm, ob[None])
            if use_acac:
                env = lane.view.env
                minute = env.now // env._ticks(cfg.decision_min) + 1
                valid = role == 1 or lane.view.focal() is not None
                hidden[role] = actors[role].history.one(torch.from_numpy(obs), torch.tensor([minute]),
                                                        torch.tensor([valid]), hidden[role])
                logits = actors[role].head(hidden[role])
                if legal is not None:
                    logits = logits.masked_fill(~torch.tensor(legal, dtype=torch.bool)[None], -torch.inf)
                return int(torch.distributions.Categorical(logits=logits).sample().item())
            mask = None if legal is None else np.asarray([legal], np.float32)
            return int(actors[role].get_actions(obs, zeros, ones, available_actions=mask)[0].item())

        try:
            ob, _ = lane.reset(seed=123)
            while not lane.view.env.done:
                if dense:
                    # 与原五档回放一致；实验只改变调机侧，不改乘客的逐人选站。
                    v = lane.view
                    pending = sum(p.state == "route" for p in v.env.passengers.values())
                    for _ in range(max(0, pending - 1)):
                        dest = STATIONS[pick(0, ob)]
                        v.env._route(v.focal(), dest)
                        v.stat["route_" + dest] += 1
                        ob = v.observation()
                ob, _, _, _, info = lane.step(pick(0, ob))
                while any(info["legal"]):
                    ob, _, _, _, info = lane.step(pick(1, ob, legal=info["legal"]))
                ob, _, done, trunc, _ = lane.step(FINISH)
                if done or trunc:
                    break
            return dict(metrics=lane.view.env.metrics(), control=dict(lane.view.stat))
        finally:
            lane.close()

    def cached(path, signature, make):
        guard(cli.output)
        if path.is_file():
            old = base.read(path)
            if old["signature"] != signature:
                raise ValueError(f"评估缓存签名不符：{path}")
            return old["result"]
        result = make()
        base.save(path, dict(signature=signature, result=result))
        return result

    for mark in acac.MARKS:
        ptr = base.read(folder / "checkpoints" / f"{mark:09d}.json")
        model, norm_file = acac.checked_pointer(folder, ptr, mark)
        state = torch.load(model, map_location="cpu", weights_only=False)
        if (state["job"], state["real_steps"]) != (job, mark):
            raise ValueError("评估读取了不属于当前 cell 的模型")
        nv = DummyVecEnv([lambda: factory(bank[0][2])])
        norm = None
        try:
            norm = VecNormalize.load(str(norm_file), nv)
            norm.training = norm.norm_reward = False
            actors, critic, vn, extra, width = build_models(torch, args, norm, use_acac, device)
            load_weights(state, actors, critic, extra, vn, use_acac)
            for a in actors:
                a.eval() if use_acac else a.prep_rollout()
            signature = [job["protocol_sha"], ptr["model_sha"], ptr["norm_sha"]]
            for name, role, rows in bank:
                if role == "final" and mark != acac.STEPS:
                    continue
                for seed in ((123, 124, 125) if role == "final" else (123, 124)):
                    native.append(cached(folder / "eval" / f"{mark}_{name}_{seed}.json", signature,
                        lambda: dict(trace=name, role=role, step=mark, policy_seed=seed,
                                     **episode(norm, actors, width, rows, seed, False))))
            if mark == acac.STEPS:
                for rate in acac.RATES:
                    val = []
                    for name, role, rows in bank:
                        if role != "final":
                            continue
                        first = min(r.time_min for r in rows)
                        dense = base.validate_requests(
                            [replace(r, time_min=first + (r.time_min - first) / rate) for r in rows])
                        for seed in (123, 124, 125):
                            val.append(cached(folder / "pressure" / f"{rate:.1f}_{name}_{seed}.json", signature,
                                lambda: dict(trace=name, policy_seed=seed, rate=rate,
                                             **episode(norm, actors, width, dense, seed, True))))
                    lookup = {tuple(p["key"]): p[root] for p in refs[rate]["pairs"]}
                    if len(val) != 12 or {(v["rate"], v["trace"], v["policy_seed"]) for v in val} != set(lookup):
                        raise ValueError("逐架与原优先级压力回放键不匹配")
                    pairs = []
                    for row in val:
                        key = row["rate"], row["trace"], row["policy_seed"]
                        new = acac.scalar_metrics(row["metrics"])
                        old = lookup[key]
                        diff = {k: new[k] - old[k] if None not in (new[k], old[k]) else None
                                for k in acac.METRICS}
                        pairs.append(dict(key=key, per_aircraft=new, priority=old, delta=diff))
                    pressure.append(dict(rate=rate, per_aircraft=acac.summarize(val),
                        priority=refs[rate][root], pairs=pairs,
                        aircraft_atoms=sum(r["control"]["aircraft_atoms"] for r in val),
                        aircraft_choice_atoms=sum(r["control"]["aircraft_choice_atoms"] for r in val),
                        multi_aircraft_minutes=sum(r["control"]["multi_aircraft_minutes"] for r in val),
                        multi_dispatch_minutes=sum(r["control"]["multi_dispatch_minutes"] for r in val)))
                    print(f"{folder.name}：压力 {rate:.1f}× 完成", flush=True)
        finally:
            (norm if norm is not None else nv).close()
    if {acac.native_key(r) for r in native} != acac.expected_native(bank) or len(pressure) != 5:
        raise ValueError("验证或压力评估矩阵不齐全")
    ep = folder / "EVALUATION.json"
    base.save(ep, dict(rows=native, pressure=pressure))
    return dict(job=job, evaluated_through_final=True, real_steps=acac.STEPS,
                training_audit=state["audit"], evaluation_sha=base.digest(ep),
                rates=[{k: v for k, v in r.items() if k != "pairs"} for r in pressure])


def run(cli):
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求 CUDA，但没有可见 GPU")
    # 关闭 TF32，确保 ACAC 打包 GRU 的旧概率一致性检查不依赖近似精度。
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    versions = dict(torch=str(torch.__version__), numpy=np.__version__, sb3=sb3.__version__, gymnasium=gym.__version__)
    cfg, rows, bank, orig = acac.bank_for(cli, versions)
    args, _, vendor = base.harl_vendor(cli.harl_dir, np, torch)
    if (args["use_recurrent_policy"] or args["use_naive_recurrent_policy"] or
            not all(args[k] for k in ("use_policy_active_masks", "use_proper_time_limits", "use_gae", "use_valuenorm"))):
        raise RuntimeError("MAPPO 模型或 HARL 参数不是冻结合同")
    refs, provenance = reference_rows(cli.reference_acac, orig, args, vendor, bank)
    method = METHODS[cli.method]
    path = cli.output / "PROTOCOL.json"
    manifest = acac.canonical(dict(schema="corridor_e2_per_aircraft_v1",
        code={Path(f).name: base.digest(Path(f)) for f in (__file__, acac.__file__, base.__file__)},
        source_protocol=orig, config=asdict(cfg), versions=versions, harl_args=args, harl_files=vendor,
        method=method, device=cli.device, seeds=acac.SEEDS, real_steps_per_cell=acac.STEPS,
        rollout=base.ROLLOUT, marks=acac.MARKS, pressure_rates=acac.RATES, priority_reference=provenance,
        init="不加载旧模型；从零训练。已有该格的本实验断点除外。",
        dispatch="保留原飞机遍历和物理预约。对当前飞机从合法站点选一个，成功才扣本批缺口。",
        obs="沿用原观测、维数、VecNormalize 与每分钟的归一化统计更新频率。下一架读取提交后的原观测。",
        ppo="沿用各自的分钟 GAE / Critic；逐架共享分钟优势，独立 PPO ratio。单合法动作只更新 ACAC 历史，不进入策略损失。",
        resume="恢复最近完整 rollout 的权重、优化器、ValueNorm、ObsNorm、RNG；环境从新回合起步。",
        comparison="原优先级来自匹配的历史评估；匹配训练种子、需求和评估种子，不声明 RNG 逐动作相同。"))
    if path.is_file() and base.read(path) != manifest:
        raise ValueError("已有输出目录的训练合同不同；不得覆盖或串用断点")
    base.save(path, manifest)
    base.save(cli.output / "DEMAND_BANK.json", dict(train=[asdict(r) for r in rows],
              **{name: [asdict(r) for r in trace] for name, _, trace in bank}))
    sha = base.digest(path)
    completed, errors = {}, {}
    for seed in acac.SEEDS:
        folder = cli.output / "cells" / f"{method}__s{seed}"
        job = dict(method=method, seed=seed, layer="E2", steps=acac.STEPS, protocol_sha=sha)
        try:
            guard(cli.output)
            jp, sp = folder / "JOB.json", folder / "STATUS.json"
            if jp.is_file() and base.read(jp) != job:
                raise ValueError("已有训练格合同不一致")
            base.save(jp, job)
            if sp.is_file():
                result = base.read(sp)
                if ((result["job"], result["real_steps"], result["evaluated_through_final"]) != (job, acac.STEPS, True)
                        or base.digest(folder / "EVALUATION.json") != result["evaluation_sha"]):
                    raise ValueError("训练格完成标记与评估不符")
            else:
                print(f"{folder.name}：开始或续训", flush=True)
                train_cell(folder, cli, job, seed, cfg, rows, args, gym, np, torch)
                result = eval_cell(folder, cli, job, cfg, bank, refs[seed], args, gym, np, torch)
                base.save(sp, result)
            completed[str(seed)] = result
            print(f"{folder.name}：完成", flush=True)
        except (KeyboardInterrupt, InterruptedError) as exc:
            print(f"{folder.name}：暂停 {exc}", flush=True)
            return 130
        except Exception:
            errors[str(seed)] = traceback.format_exc()
            base.save(folder / "ERROR.json", dict(job=job, error=errors[str(seed)]))
            print(errors[str(seed)], flush=True)
        base.save(cli.output / "SUMMARY.json", dict(method=method, completed=completed, errors=errors))
    if errors:
        return 1
    base.save(cli.output / "RUN_COMPLETE.json", dict(method=method, cells=len(completed),
              real_steps=len(completed) * acac.STEPS, pressure_rates=list(acac.RATES), protocol_sha=sha))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "train-trace", "harl-dir", "base-output", "reference-acac", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--method", choices=tuple(METHODS), required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli = p.parse_args(argv)
    for k in ("config", "train_trace", "harl_dir", "base_output", "reference_acac", "output"):
        setattr(cli, k, getattr(cli, k).resolve())
    cli.output = cli.output / METHODS[cli.method]
    for source in (cli.base_output, cli.reference_acac):
        if cli.output == source or source in cli.output.parents or cli.output in source.parents:
            p.error("实验目录与历史档案重叠")
    with base.lock_run(cli.output):
        return run(cli)


if __name__ == "__main__":
    raise SystemExit(main())
