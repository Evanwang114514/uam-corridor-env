"""A7：将 RLPNet 指针排序迁入 E2，复用既有 ACAC 批次与 PPO 合同。"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
from statistics import mean

import train_corridor_acac_batch_e2 as b


A7 = "A7_RLPNET"
A5 = "A5_HAPPO_ORDER"
FIFO = "A0_ORIGINAL"


@dataclass
class Permutation:
    ids: tuple
    obs: object
    indices: tuple
    logps: tuple


def pointer_type(torch):
    nn = torch.nn

    class Pointer(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.embed = nn.Linear(dim, 64)
            self.encoder = nn.LSTM(64, 64, batch_first=True)
            self.decoder = nn.LSTMCell(64, 64)
            self.keys = nn.Linear(64, 64, bias=False)
            self.query = nn.Linear(64, 64, bias=False)
            self.pointer = nn.Linear(64, 1, bias=False)
            self.start = nn.Parameter(torch.zeros(64))
            self.value = nn.Sequential(nn.Linear(129, 64), nn.LeakyReLU(), nn.Linear(64, 1))
            nn.init.zeros_(self.value[-1].weight)
            nn.init.zeros_(self.value[-1].bias)

        def set_value(self, obs, mask):
            # 值基线保持 A 线集合汇聚结构，与排序动作无关。
            x = self.embed(obs).tanh()
            n = mask.sum(-1, keepdim=True)
            avg = (x * mask[..., None]).sum(1) / n.clamp_min(1)
            high = x.masked_fill(~mask[..., None], -torch.inf).amax(1)
            return self.value(torch.cat((avg, torch.where(n > 0, high, 0.), n.to(x.dtype)), -1)).squeeze(-1)

        def decode(self, obs, forced=None, uniforms=None):
            # 整批只编码一次；解码器接收上一位乘客，并从剩余候选中指向下一位。
            x = self.embed(obs).tanh()
            encoded, (hs, cs) = self.encoder(x)
            keys, h, c = self.keys(encoded), hs[-1], cs[-1]
            inp = self.start.expand(len(x), -1)
            mask = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
            row = torch.arange(len(x), device=x.device)
            picks, logps, entropies, distributions = [], [], [], []
            for j in range(x.shape[1]):
                h, c = self.decoder(inp, (h, c))
                logits = self.pointer((keys + self.query(h)[:, None]).tanh()).squeeze(-1)
                dist = torch.distributions.Categorical(logits=logits.masked_fill(~mask, -torch.inf))
                if forced is not None:
                    idx = forced[:, j]
                elif uniforms is None:
                    idx = dist.probs.argmax(-1)
                else:
                    idx = (dist.probs.double().cumsum(-1) <= uniforms[:, j, None]).sum(-1)
                    last = torch.where(mask, torch.arange(mask.shape[1], device=x.device), -1).amax(-1)
                    idx = torch.where(idx < mask.shape[1], idx, last)
                    idx = torch.where(mask[row, idx], idx, last)
                picks.append(idx)
                logps.append(dist.log_prob(idx))
                entropies.append(dist.entropy())
                distributions.append(dist.probs)
                # 不原地改写掩码，保留教师强制解码的反向传播图。
                mask = mask.scatter(1, idx[:, None], False)
                inp = x[row, idx]
            return (torch.stack(picks, 1), torch.stack(logps, 1),
                    torch.stack(entropies, 1), torch.stack(distributions, 1))

    return Pointer


def choose(torch, net, lane, t, obs_for, method, seed, static):
    # 首次选择之前生成完整排列；后续实际选站只能消费缓存，不能反馈给指针网络。
    if len(lane.remaining) == len(lane.pending):
        ids = tuple(lane.pending)
        obs = obs_for(ids)
        x = t(obs)[None]
        uniforms = torch.tensor([[b.uniform("order", seed, lane.index, lane.episode, lane.now, j)
                                  for j in range(len(ids))]], device=x.device, dtype=torch.float64)
        order, lp, _, _ = net.decode(x, uniforms=uniforms)
        indices = tuple(order[0].tolist())
        if sorted(indices) != list(range(len(ids))):
            raise AssertionError("指针排列有遗漏或重复")
        lane.a7_plan = tuple(ids[i] for i in indices)
        rec = Permutation(ids, obs, indices, tuple(lp[0].tolist())) if len(ids) > 1 else None
        return lane.a7_plan[0], rec
    return lane.a7_plan[len(lane.pending) - len(lane.remaining)], None


def structural_audit(torch, net, t, np, rec):
    # 不启动额外训练；在正式格第一次更新前验证归一化与解码器前缀依赖。
    x = rec.obs
    with torch.no_grad():
        for n in (1, 2, 3):
            item = t(np.stack([x[i % len(x)] for i in range(n)]))
            orders = t(np.array(list(permutations(range(n))), dtype=np.int64))
            _, logs, _, _ = net.decode(item[None].expand(len(orders), -1, -1), orders)
            if abs(float(logs.sum(1).exp().sum()) - 1) > 3e-5:
                raise AssertionError("指针排列概率未归一化")
        # 用可区分的四项检查同一剩余集合是否因已选顺序不同而改变分布。
        item = t(np.zeros((4, x.shape[1]), np.float32))
        item[:, :4] = t(4 * np.eye(4, dtype=np.float32))
        orders = t(np.array([[0, 1, 2, 3], [1, 0, 2, 3]], dtype=np.int64))
        _, _, _, prob = net.decode(item[None].expand(2, -1, -1), orders)
        if float((prob[0, 2] - prob[1, 2]).abs().max()) <= 1e-7:
            raise AssertionError("不同已选顺序未改变同一剩余候选集的指针分布")
    _, lp, _, _ = net.decode(item[None], orders[:1])
    for name, grad in zip(("编码器", "解码器", "指针层"), torch.autograd.grad(
            lp.sum(), (net.encoder.weight_ih_l0, net.decoder.weight_ih, net.pointer.weight)), strict=True):
        if not bool(grad.isfinite().all()) or not bool(grad.abs().max() > 0):
            raise AssertionError(f"A7 {name}没有有效的排列梯度")


def update(torch, np, t, net, opt, ticks, vn, vc, args, audit):
    group = [m for lane in ticks for m in lane if m.order_choices]
    if not group or any(len(m.order_choices) != 1 for m in group):
        raise AssertionError("每个合法多人分钟必须对应一个完整排列")
    records = [m.order_choices[0] for m in group]
    oldv = np.array([m.order_value for m in group], np.float32)
    target = np.array([m.target for m in group], np.float32)
    adv = target - vn.denormalize(oldv[:, None]).ravel()
    adv = (adv - adv.mean()) / (adv.std() + 1e-5)
    metrics = b.Metrics()

    def rebuild(ix):
        by_n = defaultdict(list)
        for row, j in enumerate(ix):
            by_n[len(records[j].ids)].append((row, records[j]))
        rows, diffs, ents, errors = [], [], [], []
        for entries in by_n.values():
            rows.extend(row for row, _ in entries)
            data = [r for _, r in entries]
            obs = t(np.stack([r.obs for r in data]))
            forced = t(np.asarray([r.indices for r in data], dtype=np.int64))
            old = t(np.asarray([r.logps for r in data], dtype=np.float32))
            _, lp, ent, _ = net.decode(obs, forced=forced)
            d = lp - old
            diffs.append(d.sum(1))
            ents.append(ent.sum(1))
            errors.append(torch.maximum(d.abs().max(), d.sum(1).abs().max()))
        back = t(np.argsort(rows))
        return torch.cat(diffs)[back], torch.cat(ents)[back], torch.stack(errors).max()

    with torch.no_grad():
        error = max(float(rebuild(range(i, min(i + 128, len(group))))[2])
                    for i in range(0, len(group), 128))
        if not error <= 3e-4:
            raise AssertionError(f"A7 排列旧概率重建失败：{error}")
    metrics.add(order_logp_max_error=error)
    if audit:
        structural_audit(torch, net, t, np, records[0])
        print(f"A7 排列验收通过：{len(records)} 批，旧 logp 最大差 {error:.3g}", flush=True)
    for ix in b.batches(np, len(group), args["ppo_epoch"], args["actor_num_mini_batch"]):
        delta, ent, _ = rebuild(ix)
        b.update_policy(torch, net, opt, delta, t(adv[ix]), ent, args, metrics, "order")
    for ix in b.batches(np, len(group), args["critic_epoch"], args["critic_num_mini_batch"]):
        obs, mask = b.pad_sets(np, [records[i].obs for i in ix])
        pred = net.set_value(t(obs), t(mask))[:, None]
        loss = vc.cal_value_loss(pred, t(oldv[ix])[:, None], t(target[ix])[:, None], vn)
        b.old.optimize(torch, opt, net, args["value_loss_coef"] * loss, args)
        metrics.add(order_value_loss=float(loss.detach()))
    return dict(order_minutes=len(group), **metrics.report())


def load_a5(torch, dim, root, seed, base_source):
    # 只为共用评估加载既有 A5 的排序头；冻结演员仍来自同一 ACAC Full。
    folder = root / "order" / "cells" / f"{A5}__s{seed}"
    audit = b.base.read(folder / "LOAD_AUDIT.json")
    if any(audit["provenance"]["pointer"][k] != base_source["pointer"][k]
           for k in ("model_sha", "norm_sha")):
        raise ValueError("A5 与 A7 没有使用同一冻结 ACAC 权重")
    ptr = b.base.read(folder / "checkpoints" / f"{b.STEPS:09d}.json")
    mf, _ = b.old.checked_pointer(folder, ptr, b.STEPS)
    state = torch.load(mf, map_location="cpu", weights_only=False)
    if state["job"] != b.base.read(folder / "STATUS.json")["job"] or state["real_steps"] != b.STEPS:
        raise ValueError("A5 权重与完成记录不一致")
    st = state["models"]["order"]
    if not bool(st["enabled"]):
        raise ValueError("A5 排序头未启用")
    nn = torch.nn
    q = nn.Sequential(nn.Linear(2 * dim + 130, 64), nn.LeakyReLU(),
                      nn.Linear(64, 64), nn.LeakyReLU(), nn.Linear(64, 3)).eval()
    q.load_state_dict({k[4:]: v for k, v in st.items() if k.startswith("net.")}, strict=True)
    return q, ptr["model_sha"]


def paired_replay(torch, np, env_type, cfg, rows, bundle, q, ps, method, rate, trace, seed,
                  probe=False, only_tick=None, forced=None):
    actors, norm, width, pointer, _ = bundle
    lane = b.MinuteBatchLane(env_type(cfg, rows, "MAPPO"), 0)
    h = [torch.zeros((1, width)) for _ in actors]
    t = torch.as_tensor
    changes = multi = 0
    root = None
    applied = False

    def hidden(role, obs, valid):
        minute = lane.env.now // lane.env._ticks(cfg.decision_min) + 1
        return actors[role].history.one(t(obs), t([minute]), t([valid]), h[role])

    def action(role, obs, valid, pid=None):
        h[role] = hidden(role, norm.normalize_obs(obs[None]), valid)
        logits = actors[role].head(h[role]).reshape(-1)
        if role == 0 and not valid:
            return int(logits.argmax())
        # 同一乘客使用相同随机数，不因改换排列位置而换随机流。
        u = b.uniform("passenger" if role == 0 else "aircraft", ps, lane.now, pid)
        cum = logits.softmax(0).double().cumsum(0).cpu().numpy()
        return min(len(logits) - 1, int(cum.searchsorted(u, side="right")))

    try:
        with torch.no_grad():
            while not lane.env.done:
                lane.begin_tick()
                ids = lane.pending
                if probe and root is None and len(ids) == (3 if rate == "burst" else 2):
                    root = (lane.now, ids)
                arm = method if only_tick is None or lane.now == only_tick else FIFO
                ob = lambda people: t(norm.normalize_obs(np.stack([lane.observation(p) for p in people])))
                plan = ids
                if len(ids) > 1:
                    multi += 1
                    if forced is not None and lane.now == only_tick:
                        if sorted(forced) != sorted(ids):
                            raise ValueError("单分钟分支的候选身份不一致")
                        plan = forced
                        applied = True
                    elif arm == A7:
                        ix, _, _, _ = pointer.decode(ob(ids)[None])
                        plan = tuple(ids[i] for i in ix[0].tolist())
                    elif isinstance(arm, int):
                        plan = tuple(lane.rule_order("A1_RANDOM", arm))
                    if only_tick == lane.now and forced is None:
                        applied = True
                if not ids:
                    lane.commit(None, action(0, lane.observation(), False))
                while lane.remaining:
                    j = len(ids) - len(lane.remaining)
                    pid = plan[j]
                    if arm == A5:
                        # 动态选过的乘客可能占据 FIFO 的最后一位，收尾必须取剩余集合。
                        pid = lane.remaining[0]
                    if arm == A5 and len(lane.remaining) > 1:
                        x = ob(lane.remaining)
                        n = len(x)
                        minute = lane.clock
                        ph, ah = (z.expand(n, -1) for z in h)
                        cand = actors[0].history.one(x, t([minute] * n), t([True] * n), ph.clone())
                        p = actors[0].head(cand).softmax(-1)
                        f = torch.cat((x, x.mean(0).expand_as(x), ph, ah,
                                       x.new_tensor([j, n]).expand(n, -1)), -1)
                        pid = lane.remaining[int((q(f) * p).sum(-1).argmax())]
                    if j == 0 and pid != ids[0]:
                        changes += 1
                    lane.commit(pid, action(0, lane.observation(pid), True, pid))
                lane.advance(action(1, lane.mid, lane.view.eligible()))
        if only_tick is not None and not applied:
            raise ValueError("未到达指定的单分钟排序干预")
        return dict(train_seed=seed, trace=trace, rate=rate, policy_seed=ps,
                    metrics=lane.env.metrics(), multi=multi, first_changed=changes, probe=root)
    finally:
        lane.view.close()


def paired(cli, cfg, bank, env, src, np, torch, a5_root):
    results = []
    for seed in b.SEEDS:
        cell = cli.output / "cells" / f"{A7}__s{seed}"
        status = b.base.read(cell / "STATUS.json")
        dense = b.pressure_trace(next(rows for _, role, rows in bank if role == "final"), 1.4)
        bundle = b.eval_bundle(cli, env, cfg, dense, src[seed], cell, status["job"], b.STEPS, A7, torch)
        q, a5_sha = load_a5(torch, bundle[3].embed.in_features, a5_root, seed, src[seed])
        signature = dict(a5=a5_sha, a7=bundle[-1], protocol=status["job"]["protocol_sha"],
                         sampling="keyed_passenger_aircraft_v1")
        for trace, role, original in bank:
            if role != "final":
                continue
            for rate in (1.4, "burst"):
                rows = (b.burst_trace(original, cli.burst_pairs, cli.burst_triples)
                        if rate == "burst" else b.pressure_trace(original, rate))
                for ps in b.POLICY_SEEDS:
                    path = cli.output / "paired_v2" / str(seed) / trace / str(rate) / f"{ps}.json"
                    if path.is_file():
                        record = b.base.read(path)
                        if record["signature"] != signature:
                            raise ValueError("配对回放与当前权重不一致")
                    else:
                        arms = (FIFO, A5, A7, *range(71001, 71005))
                        def replay(arm, **kw):
                            return paired_replay(torch, np, env, cfg, rows, bundle, q, ps,
                                                 arm, rate, trace, seed, **kw)
                        record = dict(signature=signature, arms={
                            str(arm): replay(arm, probe=arm == FIFO and ps == b.POLICY_SEEDS[0])
                            for arm in arms})
                        probe = record["arms"][FIFO]["probe"]
                        if probe is not None:
                            tick, ids = probe
                            # 同一 FIFO 起点与后续，只干预一个分钟；枚举值是事后诊断，不是在线成绩。
                            choices = [{"order": order, "metrics": replay(
                                FIFO, only_tick=tick, forced=order)["metrics"]}
                                for order in permutations(ids)]
                            record["local_order"] = dict(tick=tick, options=choices, picked={
                                arm: replay(arm, only_tick=tick)["metrics"] for arm in (A5, A7)})
                        b.base.save(path, record)
                        print(f"A7 配对：s{seed} {trace} {rate} {ps} 完成", flush=True)
                    results.append(record["arms"])
    grouped = defaultdict(list)
    for row in results:
        anchor = row[FIFO]
        grouped[str(anchor["rate"]), anchor["train_seed"]].append(row)
    data = {}
    for (rate, seed), group in sorted(grouped.items()):
        arms = {}
        for arm in group[0]:
            mm = [x[arm]["metrics"] for x in group]
            arms[arm] = dict(n=len(mm), completion=mean(m["completion"] for m in mm),
                             att_min=mean(m["mean_att_min"] for m in mm)
                             if all(m["completion"] == 1 for m in mm) else None)
        data.setdefault(rate, {})[str(seed)] = arms
    b.base.save(cli.output / "PAIRED_A7.json", dict(conditions=len(results), by_rate_seed=data))
    print(f"A7 配对评估完成：{len(results)} 条件，FIFO/A5/A7/4 个随机排序", flush=True)


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--a5-output", type=Path, required=True)
    p.add_argument("--resume-legacy-code")
    opts, args = p.parse_known_args()
    original_models, original_contract = b.model_types, b.contract
    original_run, original_alignment, original_train = b.run, b.alignment, b.train
    context = {}

    def models(torch):
        return pointer_type(torch), original_models(torch)[1]

    def contract(path, value):
        if path.name == "PROTOCOL.json":
            value = dict(value, a7=dict(code_sha=b.base.digest(Path(__file__)),
                         rule="先编码和生成整个合法排列，再由冻结 ACAC 逐人选站；整排列 PPO",
                         paired="1.4x 和突发；同一身份键采样；A7 贪心与 A5/FIFO/四组随机配对"))
            if opts.resume_legacy_code and path.is_file():
                prior = b.base.read(path)
                value["a7"]["code_sha"] = opts.resume_legacy_code
                if prior != b.old.canonical(value):
                    raise ValueError("A7 原训练合同不符，拒绝续跑")
                b.base.save(path.parent/"REPLAY_PATCH.json",dict(old=opts.resume_legacy_code,
                            new=b.base.digest(Path(__file__)),paired_cache="paired_v2"))
        return original_contract(path, value)

    def alignment(cli, cfg, bank, env, src, np, torch):
        original_alignment(cli, cfg, bank, env, src, np, torch)
        context.update(cfg=cfg, bank=bank, env=env, src=src, np=np, torch=torch)

    def train(*a):
        # 全精度重建旧概率，避免 TF32 导致门槛误报。
        b.credit_precision(a[-1])
        return original_train(*a)

    def run(cli):
        a5 = opts.a5_output.resolve()
        if cli.output == a5 or a5 in cli.output.parents or cli.output in a5.parents:
            raise ValueError("A5 存档与 A7 输出目录重叠")
        for seed in b.SEEDS:
            a5cell = a5 / "order" / "cells" / f"{A5}__s{seed}"
            if not (a5cell / "checkpoints" / f"{b.STEPS:09d}.json").is_file():
                raise FileNotFoundError(f"A5 终点指针不存在：s{seed}")
        rc = original_run(cli)
        if rc == 0:
            paired(cli, a5_root=a5, **context)
        return rc

    b.ORDER, b.CREDIT, b.TRAIN = (FIFO, A7), (), (A7,)
    b.model_types, b.choose_order, b.order_update = models, choose, update
    b.contract, b.alignment, b.train, b.run = contract, alignment, train, run
    return b.main(["--line", "order", *args])


if __name__ == "__main__":
    raise SystemExit(main())
