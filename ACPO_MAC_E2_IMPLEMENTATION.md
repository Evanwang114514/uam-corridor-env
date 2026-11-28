# E2：ACPO 与 Mac-IAICC-Event

统一入口 `train_corridor_acpo_mac_e2.py`，正式运行用 `--line acpo` 或 `--line mac`。每线依次跑三个方法，每个方法按 2101–2104 排队；每格 1,996,800 个实际物理分钟（195 个 10,240 步 rollout），每线 23,961,600，合计 47,923,200。六组重新初始化，原 ACAC Full 不重训。原环境脚本、优先级调机、P→A 和奖励未改。沿用现有 ACAC 的 HARL 有效配置（如 γ=0.99、λ=0.95、Actor/Critic 各 20 个小批次），实际参数写入 `PROTOCOL.json`，不会把通用配置表混当作 E2 的合同。

| 变体 | 改了什么 |
|---|---|
| `acpo_full` | 两个独立角色 Critic，飞机 Actor 和 Critic 都接收停梯度的乘客行为分布；逐合法阶段链式 GAE，各角色各自 PPO ratio。 |
| `acpo_no_chain` | 保留相同的 Belief 与独立 Critic，改为角色各自在分钟轴算 GAE，不用后续角色的阶段值递推。 |
| `acpo_no_belief` | 保留 ACPO 链式优势，去掉飞机 Actor 和 Critic 的前序分布输入。 |
| `mac_c2` | 共享两角色历史和 Attention，两个价值头，在同一乘客阶段读出，物理分钟 GAE。 |
| `mac_naive_iacc_event` | 单共享集中式 Critic，按 P→A 的合法联合节点序列学习。 |
| `mac_iaicc_event` | 两套独立历史编码、Attention、价值头、优化器和 ValueNorm；奖励窗口取各角色自己的合法节点。 |

## 文献对应及边界

- [ACPO 论文 §4.1 / Appendix I Algorithm 3](https://rlj.cs.umass.edu/2026/papers/Paper137.pdf) 与 [官方仓库](https://github.com/dematsunaga/agent-chained-policy-optimization)：复用阶段 TD 残差、链式优势和条件 PPO ratio。两个合法阶段各占半步的折扣距离；缺机会节点跳过，兼顾完整物理分钟间隔。P 与 A 同一分钟时不产生额外奖励，只在 A 阶段物理推进后记一份。Critic 拟合 λ-return，保留 E2 HARL 的 value loss。ACPO-UAM 在执行期直接交换任务已允许的概率，不预测或传送后续动作，不训练原文可选的 Belief 预测网络；原理论的单调改进保证不直接迁移到这个接口。
- [Mac-IAICC 论文](https://journals.sagepub.com/doi/full/10.1177/02783649241306124) 与 [MacroMARL 作者仓库](https://github.com/yuchen-x/MacroMARL)：借鉴共享/独立集中式 Critic 和联合/角色窗口。本环境没有持久宏动作终止账本，所以名称是 **Event**，不是宏动作复现。事件以分钟与真实阶段排序，联合 P→A 同时刻的 Δt=0；ρ 使用 γ^Δt，GAE 传播使用 (γλ)^Δt。每角色可各自读取重叠区间，但不会将两条奖励相加。正常终止引导为零；时间上限截断用终止观测的已知 P 阶段历史做边界引导，rollout 边界使用下一分钟已经可见的 P 阶段观测，不偷看下一次飞机动作。
- 训练轨迹保留原 1.0× 单乘客分钟合同，启动时核验，**不会漏掉多乘客而继续训练**。正式压力回放沿用旧逐人处理循环；每个乘客的动作分布都作为序列保留，飞机接收有效项，不做平均。角色机会掩码不改变原有飞机优先级动作语义和环境投影；无机会不进入 Actor loss，旧接口为推进物理时间仍有占位调用。M2/M3 的合法事件在内存 rollout 中由 `clock`、`valid` 和角色轴表示；每格按 rollout 保存窗口间隔、有效事件数、TD、优势、损失、行为概率核对等诊断，不写大型逐事件轨迹包。

## 续训、回放、结果

- 目录 `输出根/{acpo,mac}/cells/方法__s种子`。原子 checkpoint 保存模型、优化器、ValueNorm、ObsNorm、随机数等；续跑时恢复这些状态，仿真从新回合开始，不宣称位级恢复。每格失败有 `ERROR.json`，继续处理其它格；只有整线十二格完成才写 `RUN_COMPLETE.json`。不需要额外排队文件。
- 每个已登记检查点回放原验证集；终点在原五档压力各做 12 回合。逐需求、策略种子和训练种子对齐历史 ACAC Full。未全部服务则 ATT 不参与完整回合均值，保留完成率与固定截止成本。历史 MAPPO 仅复制已有同口径的评估记录，不使用替代模型伪造补跑结果。HAPPO 若需要汇报，从另有核验的历史结果补列，不额外启动训练。由于策略可能改变后续事件数，配对评估种子不等于逐动作随机数完全相同。
- 本地开发验收入口 `--self-test --device cpu`；用真实 E2 进行六个变体的短 rollout 前后向、保存、恢复和回放。正式启动不传 `--self-test`。本地检查不替代服务器 CUDA 上的首次正式 rollout 概率核对，也不等于完整矩阵已运行。
