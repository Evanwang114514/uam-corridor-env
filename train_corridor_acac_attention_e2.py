"""分钟级 ACAC Full：只替换指定角色的 GRU 历史，A1/A2/A3 单队列。"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import inspect
import math
from pathlib import Path
import time
import traceback
from types import FunctionType

import train_corridor_acac_mappo_e2 as old
import train_eval_corridor_uagmc_happo_mappo as base


BASE_COMMIT = "bcc63255ca5f4a203e7df24ff6bc73025e95c07c"
BASE_BLOB = "b1947acff13cceda7fc8b2840de79f71b40d45a5"
ARMS = {"A0_GRU": (False, False), "A1_ACTOR_ATTN": (True, False),
        "A2_CRITIC_ATTN": (False, True), "A3_FULL_ATTN": (True, True)}
STEPS, SEEDS, MARKS, RATES = old.STEPS, old.SEEDS, old.MARKS, old.RATES
WIDTH, HEADS = 64, 4
KEYS = ("mean_att_min", "awt_min", "completion", "fixed_cutoff_cost_min", "p90_att_min", "p95_att_min")


def model_types(torch, method):
    import numpy as np

    Actor, Critic, width = old.model_types(torch)
    nn, F = torch.nn, torch.nn.functional
    actor_temporal, critic_temporal = ARMS[method]
    if width != WIDTH:
        raise ValueError("原 Full 历史宽度改变")

    class Temporal(nn.Module):
        # 原输入 MLP 与正弦物理时间编码照用，只换 GRU。
        temporal = True

        def __init__(self, source):
            super().__init__()
            self.body, self.te = source.body, source.te
            self.register_buffer("freq", source.freq.detach().clone())
            self.register_buffer("pos_freq", torch.exp(-math.log(10000.) *
                torch.arange(0, WIDTH, 2, dtype=torch.float32)/WIDTH), persistent=False)
            self.attn = nn.MultiheadAttention(WIDTH, HEADS, batch_first=True, dropout=0.)
            self.ln1, self.ln2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
            self.ff = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
            self.clear()

        def clear(self):
            self.live = self.size = self.bank = self.origin = self.write = None
            self.left = self.right = None
            self.index = 0
            self.peak = 0

        def reserve(self, x, needed):
            if self.live is None:
                self.size = np.zeros(x.shape[0], dtype=np.int64)
            if len(self.size) != x.shape[0]:
                raise ValueError("历史缓存的环境 Lane 数发生改变")
            if self.live is None or self.live.shape[1] < needed:
                n = max(32, needed, 0 if self.live is None else self.live.shape[1]*2)
                enlarged = x.new_zeros((x.shape[0], n, WIDTH*2))
                if self.live is not None:
                    enlarged[:, :self.live.shape[1]].copy_(self.live)
                self.live = enlarged

        def start_rollout(self, h, length):
            self.reserve(h, 1)
            prefix_n = int(self.size.max())
            self.bank = h.new_zeros((len(h), prefix_n+length, WIDTH*2))
            self.bank[:, :prefix_n].copy_(self.live[:, :prefix_n])
            self.origin = np.zeros_like(self.size)
            self.write = self.size.copy()
            self.left = np.empty((length, len(h)), dtype=np.int64)
            self.right = np.empty_like(self.left)
            self.index = 0

        def reset_lanes(self, done):
            self.size[done] = 0
            if self.bank is not None:
                self.origin[done] = self.write[done]

        def tokens(self, x, clock, pos):
            if self.te:
                p = clock[..., None]*self.freq
                x = torch.cat((x, torch.stack((p.sin(), p.cos()), dim=-1).flatten(-2)), dim=-1)
            angle = pos[..., None]*self.pos_freq
            return self.body(x)+torch.stack((angle.sin(), angle.cos()), dim=-1).flatten(-2)

        def project(self, token):
            return F.linear(self.ln1(token), self.attn.in_proj_weight, self.attn.in_proj_bias).split(WIDTH, -1)

        def attend(self, token, q, k, v, allowed):
            def heads(x):
                return x.reshape(x.shape[0], x.shape[1], HEADS, WIDTH//HEADS).transpose(1, 2)
            z = F.scaled_dot_product_attention(heads(q), heads(k), heads(v), attn_mask=allowed[:, None])
            z = z.transpose(1, 2).reshape(token.shape)
            z = token+self.attn.out_proj(z)
            return z+self.ff(self.ln2(z))

        def one(self, x, clock, active, h, *, cpu_mask=None, commit=True):
            # 无机会不追加，不更新持久状态。rollout 末的 bootstrap 只探测，不提交。
            if cpu_mask is None:
                cpu_mask = active.detach().cpu().numpy()
            self.reserve(h, 1)
            record = self.bank is not None and commit
            if record:
                self.left[self.index] = self.origin
                self.right[self.index] = self.write
                self.index += 1
            ids = np.flatnonzero(cpu_mask)
            if not len(ids):
                return h
            pos_cpu = self.size[ids]
            n = int(pos_cpu.max())+1
            self.reserve(h, n)
            vi = torch.as_tensor(ids, device=x.device)
            pos = torch.as_tensor(pos_cpu, device=x.device)
            token = self.tokens(x[vi], clock[vi], pos)[:, None]
            q, k, v = self.project(token)
            kv = torch.cat((k[:, 0], v[:, 0]), dim=-1)
            self.live[vi, pos] = kv.detach()
            memory = self.live[vi, :n]
            m = torch.arange(n, device=x.device)[None] <= pos[:, None]
            out = self.attend(token, q, *memory.split(WIDTH, -1), m[:, None])[:, 0]
            if commit:
                self.size[ids] += 1
                self.peak = max(self.peak, n)
                if record:
                    self.bank[vi, torch.as_tensor(self.write[ids], device=x.device)] = kv.detach()
                    self.write[ids] += 1
            return h.index_copy(0, vi, out)

        def sequence_with_prefix(self, x, clock, active, h, lane, start):
            # 每段前缀来自行为策略，K/V 完全 detach；只有段内合法事件重新编码并反传。
            if self.bank is None:
                raise RuntimeError("训练段缺少行为前缀")
            b, ticks = active.shape
            i_cpu, j_cpu = np.nonzero(active)
            if not len(i_cpu):
                return h[:, None].expand(b, ticks, WIDTH)
            lo, hi = self.left[start, lane], self.right[start, lane]
            counts = hi-lo
            n = int(counts.max())
            t = int(active.sum(1).max())
            device = x.device

            def idx(a):
                return torch.as_tensor(a, device=device)

            i, j = idx(i_cpu), idx(j_cpu)
            map_tick = idx(active.cumsum(1))
            col = map_tick[i, j]-1
            sizes = idx(counts)
            tok = self.tokens(x[i, j], clock[i, j], sizes[i]+col)
            current = x.new_zeros((b, t, WIDTH)).index_put((i, col), tok)
            q, k, v = self.project(current)
            if n:
                offset = torch.arange(n, device=device)
                source = idx(lo)[:, None]+offset[None]
                source = source.clamp_max(self.bank.shape[1]-1)
                prefix = self.bank[idx(lane)[:, None], source].detach()
                pk, pv = prefix.split(WIDTH, -1)
                k, v = torch.cat((pk,k), 1), torch.cat((pv,v), 1)
                allowed_p = (offset[None] < sizes[:, None])[:, None].expand(-1,t,-1)
            time_idx = torch.arange(t, device=device)
            causal = (time_idx[None] <= time_idx[:, None])[None].expand(b,-1,-1)
            allowed = torch.cat((allowed_p,causal), -1) if n else causal
            encoded = self.attend(current,q,k,v,allowed)
            memory = torch.cat((h[:, None], encoded), 1)
            return memory.gather(1, map_tick[..., None].expand(b,ticks,WIDTH))

    def swap(history, offset):
        # 不让替换层消耗其他角色的初始化 RNG；同一位置跨实验用同一个初始化种子。
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed((torch.initial_seed()+71_000+offset) % (2**63))
            return Temporal(history)

    n_actor = 0

    def actor(dim, te):
        nonlocal n_actor
        model = Actor(dim, te)
        if actor_temporal:
            model.history = swap(model.history, n_actor)
        n_actor += 1
        return model

    def critic(dim, te, attention):
        model = Critic(dim, te, attention)
        if critic_temporal:
            for role in range(2):
                model.history[role] = swap(model.history[role], 2+role)
        return model

    return actor, critic, width


def temporal(net):
    return getattr(net, "temporal", False)


def online(net, x, clock, mask, h, cpu_mask, *, commit=True):
    if temporal(net):
        return net.one(x, clock, mask, h, cpu_mask=cpu_mask, commit=commit)
    return net.one(x, clock, mask, h)


def tail_metrics(env, np):
    m = env.metrics()
    value = None
    if m["all_requests_finished"] and m["door_to_door"]:
        times = [sum(p.phases.values())*env.cfg.tick_min for p in env.passengers.values()]
        value = np.percentile(times, [90,95]).tolist()
    m.update(p90_att_min=None if value is None else value[0], p95_att_min=None if value is None else value[1])
    return m


def scalar_metrics(m):
    return dict(old.scalar_metrics(m), p90_att_min=m.get("p90_att_min"), p95_att_min=m.get("p95_att_min"))


def source_blob(path):
    # Windows 本地的 CRLF 不改变所锁定的 Git 源码口径。
    data = path.read_bytes().replace(b"\r\n",b"\n")
    return hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()


def adapted(method, steps=STEPS, stop_at=None, probe=False):
    # 从已核对的原函数接入缓存，不复制/改写奖励、PPO 更新或 GAE 内核。
    # 每处接入点必须在锁定的源码中恰好出现一次。
    orig = Path(old.__file__)
    if source_blob(orig) != BASE_BLOB:
        raise ValueError("原 ACAC 训练入口与冻结的 Git Blob 不匹配")
    scope = dict(vars(old), STEPS=steps, MARKS=MARKS if not probe else (base.ROLLOUT,steps),
                 STOP_AT=steps if stop_at is None else stop_at,
                 model_types=lambda torch: model_types(torch,method),
                 temporal=temporal, online=online, tail_metrics=tail_metrics,
                 scalar_metrics=scalar_metrics, METRICS=KEYS, grad_hits={})
    for fn in (old.summarize, old.pair_rows):
        scope[fn.__name__] = FunctionType(fn.__code__, scope)

    def compile_fn(fn, changes, must_keep=None):
        text = inspect.getsource(fn)
        if must_keep is not None and text.count(must_keep) != 1:
            raise ValueError("原 Critic 飞机历史错位逻辑不符合预期")
        for a,b in changes:
            if text.count(a) != 1:
                raise ValueError(f"冻结源码的适配位置不唯一：{fn.__name__}: {a}")
            text = text.replace(a,b,1)
        if must_keep is not None and text.count(must_keep) != 1:
            raise ValueError("适配过程破坏了飞机时序错位")
        exec(compile(text, str(orig)+":"+fn.__name__, "exec"), scope)

    def optimize(torch, opt, net, loss, args):
        old.optimize(torch, opt, net, loss, args)
        for name, p in net.named_parameters():
            if ".attn.in_proj_weight" in name and name.startswith("history") and p.grad is not None:
                hit = bool(torch.isfinite(p.grad).all() and p.grad.abs().max() > 0)
                label = ("critic_" if isinstance(net.history, torch.nn.ModuleList)
                         else "actor_")+str(id(net))+"_"+name
                scope["grad_hits"][label] = scope["grad_hits"].get(label,False) or hit
    if probe:
        scope["optimize"] = optimize
    compile_fn(old.update, [
        ('        return net.sequence(tensor(data["obs"][t, n, role]), tensor(data["clock"][t, n]),',
         '        if temporal(net):\n'
         '            return net.sequence_with_prefix(tensor(data["obs"][t, n, role]), tensor(data["clock"][t, n]),\n'
         '                hit, tensor(data[key][start, lane, role]), lane, start)\n'
         '        return net.sequence(tensor(data["obs"][t, n, role]), tensor(data["clock"][t, n]),'),
    ], must_keep='a = torch.cat((tensor(data["critic_h"][start, lane, 1])[:, None], a[:, :-1]), dim=1)')

    compile_fn(old.train, [
        ('        while real < STEPS:', '        while real < STOP_AT:'),
        ('            ah = actors[role].history.one(t(obs), t(clock), t(valid), actor_h[role])',
         '            ah = online(actors[role].history, t(obs), t(clock), t(valid), actor_h[role], valid)'),
        ('            ch = critic.history[role].one(t(obs), t(clock), t(valid), critic_h[role])',
         '            ch = online(critic.history[role], t(obs), t(clock), t(valid), critic_h[role], valid)'),
        ('        @torch.no_grad()\n        def sample(role, obs, valid):',
         '        histories = [a.history for a in actors] + list(critic.history)\n'
         '        cache = [h for h in histories if temporal(h)]\n'
         '        @torch.no_grad()\n        def sample(role, obs, valid):'),
        ('            for k in range(length):',
         '            for h in cache:\n'
         '                h.start_rollout(actor_h[0], length)\n'
         '            for k in range(length):'),
        ('                critic_h = [h * mask for h in critic_h]',
         '                critic_h = [h * mask for h in critic_h]\n'
         '                for h in cache:\n'
         '                    h.reset_lanes(done)'),
        ('                p = critic.history[0].one(t(obs), t(clock), t(p_ok), critic_h[0])',
         '                p = online(critic.history[0], t(obs), t(clock), t(p_ok), critic_h[0], p_ok, commit=False)'),
        ('            metrics = update(torch, np, actors, critic, opts, vc_loss, vn, data, args, macro, block)',
         '            started_update = time.monotonic()\n'
         '            metrics = update(torch, np, actors, critic, opts, vc_loss, vn, data, args, macro, block)\n'
         '            metrics["update_seconds"] = time.monotonic()-started_update\n'
         '            metrics["peak_cuda_mib"] = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None\n'
         '            metrics["peak_history_tokens"] = [h.peak if temporal(h) else None for h in histories]\n'
         '            metrics["temporal_grad_hits"] = sum(grad_hits.values())'),
        ('            record()\n            base.save(folder / "updates"',
         '            base.save(folder / "updates"'),
        ('            live("trained_rollout")', '            record()\n            live("trained_rollout")'),
    ], must_keep='data["value"][k] = critic(critic_h[0], critic_h[1])[0].cpu().numpy()')

    if not probe:
        compile_fn(old.evaluate, [
            ('reference, args, np, torch):', 'reference, args, np, torch, source_folder=None):'),
            ('        model = load(folder, mark, True)', '        model = load(source_folder or folder, mark, True)'),
            ('        base.set_seed(seed, np, torch)\n        env =', 
             '        base.set_seed(seed, np, torch)\n'
             '        if own:\n'
             '            for actor in actors:\n'
             '                if temporal(actor.history):\n'
             '                    actor.history.clear()\n'
             '        env ='),
            ('return dict(metrics=env.env.metrics(), control=dict(env.stat))',
             'return dict(metrics=tail_metrics(env.env, np), control=dict(env.stat))'),
            ('    for mark in MARKS:', '    for mark in ((STEPS,) if source_folder else MARKS):'),
            ('if {native_key(r) for r in native} != expected_native(bank) or len(pressure_all) != len(RATES):',
             'expected = {k for k in expected_native(bank) if not source_folder or k[0] == STEPS}\n'
             '    if {native_key(r) for r in native} != expected or len(pressure_all) != len(RATES):'),
            ('paired_native=pair_rows(native, reference_native, native_key)))',
             'paired_native=pair_rows(native, [r for r in reference_native if native_key(r) in expected], native_key)))'),
        ])
    return scope["train"], scope.get("evaluate")


def describe(torch, dim):
    results = {}
    for method,(a,c) in ARMS.items():
        make_a,make_c,_ = model_types(torch,method)
        actors = [make_a(dim,True) for _ in range(2)]
        critic = make_c(dim,True,True)
        hs = [m.history for m in actors]+list(critic.history)
        if tuple(map(temporal,hs)) != (a,a,c,c) or critic.attn.num_heads != 2:
            raise RuntimeError("角色替换不符或原跨角色 Attention 不在")

        def num(m):
            return sum(p.numel() for p in m.parameters())

        result = dict(actor=[num(m) for m in actors], critic=num(critic),
                      history=[num(h) for h in hs],
                      temporal_core=[num(h)-num(h.body) for h in hs],
                      cross_role=num(critic.attn)+num(critic.ff)+num(critic.ln1)+num(critic.ln2)+num(critic.lnf)
                                 +critic.position.numel(), value_head=num(critic.value))
        results[method] = dict(result,total=sum(result["actor"])+result["critic"])
    return results


def verify_sequences(np, torch, device="cpu"):
    # 用少量含无效位置、前缀、同分钟和跨 rollout 的事件验证在线与段内计算。
    torch.manual_seed(73)
    maker,critic_maker,_ = model_types(torch,"A3_FULL_ATTN")
    h = maker(12,True).history.to(device)
    x = torch.randn((2,9,12),device=device)
    clock = torch.tensor([[1,2,2,3,3,5,6,7,8],[1,2,3,3,4,5,6,8,9]],device=device)
    valid = np.asarray([[1,0,1,1,0,1,1,0,1],[0,1,0,1,1,1,0,1,1]],dtype=bool)
    z = x.new_zeros((2,WIDTH))
    tol = 1e-5
    lane = np.arange(2)
    out, initials = [], []
    with torch.no_grad():
        for l,r in ((0,3),(3,9)):
            h.start_rollout(z,r-l)
            initials.append(z)
            for j in range(l,r):
                mask=torch.as_tensor(valid[:,j],device=device)
                z1=h.one(x[:,j],clock[:,j],mask,z,cpu_mask=valid[:,j])
                torch.testing.assert_close(z[~mask],z1[~mask],rtol=0.,atol=0.)
                z=z1
                out.append(z)
        starts=np.zeros(2,dtype=np.int64)
        expected=torch.stack(out[3:],dim=1)
        # 修改首个 rollout 之后的快照无关输入不能让首个事件读到未来。
        actual=h.sequence_with_prefix(x[:,3:],clock[:,3:],valid[:,3:],initials[1],lane,starts)
        torch.testing.assert_close(expected,actual,atol=tol,rtol=0.)
        altered=x[:,3:].clone()
        altered[:,-1]+=10
        other=h.sequence_with_prefix(altered,clock[:,3:],valid[:,3:],initials[1],lane,starts)
        torch.testing.assert_close(other[:,:-1],actual[:,:-1],atol=tol,rtol=0.)
        # 与原 PPO Value 输入同样：飞机当分钟新观测只影响下一分钟。
        ca = torch.cat((initials[1][:,None],actual[:,:-1]),dim=1)
        shift=x[:,3:].clone()
        shift[:,2]+=10
        future=h.sequence_with_prefix(shift,clock[:,3:],valid[:,3:],initials[1],lane,starts)
        cf=torch.cat((initials[1][:,None],future[:,:-1]),dim=1)
        c=critic_maker(12,True,True).to(device)
        torch.testing.assert_close(c(actual[:,:3],ca[:,:3])[0],c(actual[:,:3],cf[:,:3])[0],atol=tol,rtol=0.)
        before=h.size.copy()
        h.one(x[:,-1],clock[:,-1],torch.ones(2,dtype=torch.bool,device=device),z,commit=False)
        if not np.array_equal(before,h.size):
            raise RuntimeError("bootstrap 不得增加历史长度")
        h.reset_lanes(np.asarray([True,False]))
        if h.size.tolist() != [0,int(before[1])]:
            raise RuntimeError("回合结束应该只清空对应 Lane")
        h.clear()
        if h.size is not None:
            raise RuntimeError("回放未清空 Token 缓存")
    return dict(online_chunk_atol=tol, future_mask=True, critic_shift=True, rollout_prefix=True, reset=True)


def verify_checkpoint(folder, mark, job, torch, np):
    meta=base.read(folder/"checkpoints"/f"{mark:09d}.json")
    model,normpath=old.checked_pointer(folder,meta,mark)
    state=torch.load(model,map_location="cpu",weights_only=False)
    if state["job"] != job or state["real_steps"] != mark:
        raise ValueError("验收检查点身份不匹配")
    import pickle
    with normpath.open("rb") as f:
        normal=pickle.load(f)
    if not normal.norm_obs or normal.norm_reward or not np.isfinite(normal.obs_rms.var).all():
        raise ValueError("归一化统计无效")
    return state,float(normal.obs_rms.count)


def acceptance(cli, fingerprint, cfg, rows, env_type, args, gym, np, torch):
    root=cli.output/"acceptance"
    gate=root/"ACCEPTANCE.json"
    if gate.is_file():
        record=base.read(gate)
        if record["protocol_sha"] != fingerprint or not record["passed"]:
            raise ValueError("历史验收与当前合同不符")
        return
    invariants=verify_sequences(np,torch,cli.device)
    report=dict(protocol_sha=fingerprint,invariants=invariants,methods={},device=cli.device)
    goal=2*base.ROLLOUT
    for method in list(ARMS)[1:]:
        folder=root/method
        folder.mkdir(parents=True,exist_ok=True)
        job=dict(method=method,seed=2101,preflight=True,steps=goal,protocol_sha=fingerprint)
        resume=base.read(folder/"RESUME.json")["real_steps"] if (folder/"RESUME.json").is_file() else 0
        if resume not in (0,base.ROLLOUT,goal):
            raise ValueError("验收目录的断点不是两个预期节点之一")
        if not resume:
            trainer,_=adapted(method,goal,base.ROLLOUT,probe=True)
            trainer(folder,cli,job,"ACAC_FULL",2101,cfg,rows,env_type,args,gym,np,torch)
        first,count1=verify_checkpoint(folder,base.ROLLOUT,job,torch,np)
        trainer,_=adapted(method,goal,probe=True)
        trainer(folder,cli,job,"ACAC_FULL",2101,cfg,rows,env_type,args,gym,np,torch)
        second,count2=verify_checkpoint(folder,goal,job,torch,np)
        for m,n in zip(first["weights"],second["weights"],strict=True):
            if not any(not torch.equal(m[k],n[k]) for k in m):
                raise RuntimeError("恢复后的 PPO 未更新 Actor 或 Critic 参数")
        data=base.read(folder/"updates"/f"{goal:09d}.json")
        # 指标在恢复指针写出之前落盘，因此成功保存的第二轮必须有对应梯度记录。
        expected=2*sum(ARMS[method])
        if (data["temporal_grad_hits"] != expected or not all(math.isfinite(x) for x in data["loss"].values())
                or count2<=count1):
            raise RuntimeError("Attention 梯度、PPO loss 或 ObsNorm 恢复验收失败")
        report["methods"][method]=dict(data,obsnorm_samples=[count1,count2])
        print(f"{method}：验收通过，两个 rollout 含一次恢复；Attention 梯度 {expected} 个",flush=True)
    base.save(gate,dict(report,passed=True,acceptance_only_steps=goal*3))


def mean(xs):
    return sum(xs)/len(xs) if xs and all(x is not None for x in xs) else None


def report_results(output, results, failures):
    base.save(output/"SUMMARY.json",dict(methods=results, failures=failures))
    lines=["# ACAC 历史 Attention 对照", "",
           "A0 复用原 Full，A1 替换 Actor 历史，A2 替换 Critic 角色历史，A3 同时替换。",
           "P90/P95 为逐回合分位数再平均；有回合未完成则该种子该档不报告完整 ATT。",
           "参数和源码哈希见 PROTOCOL.json；逐 rollout 计量见各格 updates/。",
           "ATT 交互项为 A3 - A1 - A2 + A0；负值表示双侧组合相对两项独立效应额外降低 ATT。",
           "", "|方法|压力|种子数|ATT|AWT|完成率|P90|P95|配对 ATT 差（种子2101–2104）|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---|"]

    def fmt(x):
        return "—" if x is None else f"{x:.3f}"

    def values(method, rate, key):
        return {s:next(x["model"][key] for x in d["rates"] if x["rate"]==rate)
                for s,d in results.get(method,{}).items()}

    for method in ARMS:
        for rate in RATES:
            att=values(method,rate,"mean_att_min")
            ref=values("A0_GRU",rate,"mean_att_min")
            pair=[fmt(att[s]-ref[s]) if s in att and s in ref and None not in (att[s],ref[s]) else "—"
                  for s in map(str,SEEDS)]
            cols=[fmt(mean(list(values(method,rate,k).values()))) for k in
                  ("mean_att_min","awt_min","completion","p90_att_min","p95_att_min")]
            lines.append("|"+"|".join([method,str(rate),str(len(att)),*cols,", ".join(pair)])+"|")
    lines+=["", "ATT 交互项（四种子逐一配对后平均）："]
    for rate in RATES:
        v=[values(m,rate,"mean_att_min") for m in ARMS]
        scores=[x[3]-x[1]-x[2]+x[0] for s in map(str,SEEDS)
                if None not in (x:=[r.get(s) for r in v])]
        lines.append(f"- {rate:.1f}×：{fmt(mean(scores))} 分钟（{len(scores)} 个配对种子）")
    lines += ["", "## 训练完成与资源",
              "", "|方法|最终评估格|真实训练步|末次记录 FPS 中位数|平均更新秒|峰值 CUDA MiB|最长历史 Token|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    from statistics import median
    for method in ARMS:
        cells=results.get(method,{})
        speed,seconds,mem,context=[],[],[],[]
        for seed,d in cells.items():
            u=output/"cells"/f"{method}__s{seed}"/"updates"
            if method=="A0_GRU":
                u=Path(d["source_cell"])/"updates"
            files=sorted(u.glob("*.json"))
            if not files:
                continue
            end=base.read(files[-1])
            if end.get("real_fps") is not None:
                speed.append(end["real_fps"])
            for row in (base.read(f) for f in files):
                if row.get("update_seconds") is not None:
                    seconds.append(row["update_seconds"])
                if row.get("peak_cuda_mib") is not None:
                    mem.append(row["peak_cuda_mib"])
                context += [n for n in row.get("peak_history_tokens",[]) if n is not None]
        lines.append("|"+"|".join([method,str(len(cells)),f"{sum(d['real_steps'] for d in cells.values()):,}",
                      fmt(median(speed) if speed else None),fmt(mean(seconds)),fmt(max(mem,default=None)),
                      str(max(context,default="—"))])+"|")
    dest=output/"ACAC_ATTENTION_3METHODS_REPORT.md"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    tmp.replace(dest)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("config","train-trace","harl-dir","base-output","transfer-output","acac-source","output"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    p.add_argument("--self-test",action="store_true",help="只运行本地轻量网络与序列验证")
    p.add_argument("--phase",choices=("all","acceptance"),default="all")
    cli=p.parse_args(argv)
    if not cli.self_test and any(v is None for v in (cli.config,cli.train_trace,cli.harl_dir,
                                      cli.base_output,cli.transfer_output,cli.acac_source,cli.output)):
        p.error("正式入口需要配置、训练需求、HARL、两处基座、原 ACAC 与输出目录")
    import gymnasium as gym
    import numpy as np
    import stable_baselines3 as sb3
    import torch

    torch.set_num_threads(1)
    if cli.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定 CUDA 但没有可用设备")
    if cli.self_test:
        for m in ARMS:
            adapted(m)
        print(describe(torch,base.PACK+8),flush=True)
        print(verify_sequences(np,torch,cli.device),flush=True)
        return 0
    cli.output=cli.output.resolve()
    for historical in (cli.base_output,cli.transfer_output,cli.acac_source):
        h=historical.resolve()
        if cli.output==h or cli.output.is_relative_to(h) or h.is_relative_to(cli.output):
            raise ValueError("禁止覆盖或嵌套在历史实验目录")
    with base.lock_run(cli.output):
        return run(cli,gym,np,sb3,torch)


def run(cli,gym,np,sb3,torch):
    versions=dict(torch=str(torch.__version__),numpy=np.__version__,sb3=sb3.__version__,gymnasium=gym.__version__)
    cfg,rows,bank,prior=old.bank_for(cli,versions)
    args,_,vendor=base.harl_vendor(cli.harl_dir.resolve(),np,torch)
    refs,refs_index=old.references(cli,args,vendor,bank)
    src=cli.acac_source/"PROTOCOL.json"
    a0=base.read(src)
    source=Path(old.__file__)
    if (source_blob(source)!=BASE_BLOB or not old.same_source(source,a0["source_sha"])
            or a0["base_protocol"]!=prior or a0["harl_args"]!=old.canonical(args) or a0["harl_files"]!=vendor
            or a0["config_sha"]!=base.digest(cli.config) or a0["train_source_sha"]!=base.digest(cli.train_trace)):
        raise ValueError("当前运行代码、需求、物理、训练或 HARL 合同与原 Full 不一致")
    for k in ("use_policy_active_masks","use_proper_time_limits","use_gae","use_valuenorm"):
        if not args[k]:
            raise ValueError(f"冻结的原 Full 必须开启 {k}")
    env_type,baseline_make=old.observed_env(gym,np,cfg)
    param=describe(torch,base.PACK+8)
    manifest=old.canonical(dict(schema="acac_attention_e2_v1",source_git_commit=BASE_COMMIT,old_blob=BASE_BLOB,
        old_sha=base.digest(source),new_sha=base.digest(Path(__file__)),a0_protocol_sha=base.digest(src),
        base_protocol=prior,harl_args=args,harl_files=vendor,versions=versions,refs=refs_index,
        params=param,arms=ARMS,seeds=SEEDS,marks=MARKS,rates=RATES,formal_steps=12*STEPS,device=cli.device,
        context="完整同回合合法事件；rollout 间保留；训练段之前的行为 K/V 不反传",
        resume="原 Full 断点语义；恢复参数、优化器、ValueNorm、RNG、ObsNorm，环境和历史从新回合开始"))
    protocol=cli.output/"PROTOCOL.json"
    if protocol.exists() and base.read(protocol)!=manifest:
        raise ValueError("输出目录合同不同，禁止混用")
    if not protocol.exists():
        base.save(protocol,manifest)
    digest=base.digest(protocol)
    base.save(cli.output/"DEMAND_BANK.json",dict(train=[asdict(r) for r in rows],
        **{name:[asdict(r) for r in t] for name,_,t in bank}))
    for method,d in param.items():
        print(f"{method} 参数：{d}",flush=True)
    # 在启动验收前检查四种子 A0 的最终权重与原归一化，不重训。
    originals={}
    for s in SEEDS:
        path=cli.acac_source/"cells"/f"ACAC_FULL__s{s}"
        job=base.read(path/"JOB.json")
        if (job["method"],job["seed"],job["steps"],job["protocol_sha"]) != ("ACAC_FULL",s,STEPS,base.digest(src)):
            raise ValueError(f"A0 检查点合同不符：{path}")
        old.checked_pointer(path,base.read(path/"checkpoints"/f"{STEPS:09d}.json"),STEPS)
        originals[s]=path,job
    acceptance(cli,digest,cfg,rows,env_type,args,gym,np,torch)
    if cli.phase=="acceptance":
        return 0
    results,failures={},[]
    for method in ARMS:
        results[method]={}
        trainer,evaluator=adapted(method)
        for seed in SEEDS:
            cell=cli.output/"cells"/f"{method}__s{seed}"
            job=dict(method=method,seed=seed,layer="E2",steps=0 if method=="A0_GRU" else STEPS,protocol_sha=digest)
            try:
                if (cli.output/"STOP_REQUESTED").exists():
                    raise InterruptedError("已请求停止")
                jp=cell/"JOB.json"
                if jp.exists() and base.read(jp)!=job:
                    raise ValueError("训练格合同不符")
                base.save(jp,job)
                base.save(cell/"CONFIG.json",dict(job,params=param[method],harl_args=args,
                                                   temporal=ARMS[method],marks=list(MARKS)))
                status_path=cell/"STATUS.json"
                status=base.read(status_path) if status_path.is_file() else None
                if status is not None:
                    if status["job"]!=job or status["evaluation_sha"]!=base.digest(cell/"EVALUATION.json"):
                        raise ValueError("完成标记与评估记录不匹配")
                else:
                    if method=="A0_GRU":
                        source_folder,weight_job=originals[seed]
                    else:
                        source_folder,weight_job=None,job
                        if cli.device=="cuda":
                            torch.cuda.reset_peak_memory_stats()
                        trainer(cell,cli,job,"ACAC_FULL",seed,cfg,rows,env_type,args,gym,np,torch)
                    scores=evaluator(cell,cli,weight_job,"ACAC_FULL",cfg,bank,env_type,baseline_make,
                                     refs[seed],args,np,torch,source_folder=source_folder)
                    status=dict(scores,job=job,real_steps=job["steps"],evaluation_sha=base.digest(cell/"EVALUATION.json"))
                    if source_folder is not None:
                        status["source_checkpoint_steps"]=STEPS
                        status["source_cell"]=str(source_folder.resolve())
                        historical=source_folder/"EVALUATION.json"
                        if historical.is_file():
                            ref_by_rate={r["rate"]:r["model"] for r in base.read(historical)["pressure"]}
                            for rate in scores["rates"]:
                                for k in old.METRICS:
                                    a,b=rate["model"][k],ref_by_rate[rate["rate"]][k]
                                    if a!=b and (None in (a,b) or not math.isclose(a,b,abs_tol=1e-8)):
                                        raise RuntimeError(f"A0 在 {rate['rate']}× 的 {k} 未复现历史结果")
                    base.save(status_path,status)
                results[method][str(seed)]=status
                print(f"{method} s{seed}：完成",flush=True)
            except (KeyboardInterrupt,InterruptedError):
                report_results(cli.output,results,failures)
                raise
            except Exception:
                err=dict(method=method,seed=seed,error=traceback.format_exc())
                base.save(cell/"ERROR.json",err)
                failures.append(err)
                print(err["error"],flush=True)
            report_results(cli.output,results,failures)
    return int(bool(failures))


if __name__=="__main__":
    raise SystemExit(main())
