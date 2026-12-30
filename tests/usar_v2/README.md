# Grid 5×5 六组独立实验

入口在 `tests/usar_v2`。代码名 f1、m1、m14、s123、e3、e6 均指本目录的新方法。V1 的 run.py、experiment.py、analyze.py 和特征基类只读复用。创建研究目录时复制原始 Unicorn 快照及运行时，附加本目录的特征、网络和训练钩子。旧框架、既有模型、根目录配置均不写入。运行依赖本机的 tests/usar_suite、tests/usar_diagnostics、tests/traffic_suite、tests/disppo_lab 和项目虚拟环境。

## 在项目根目录启动

使用项目 .venv 和已安装的 SUMO 1.16，无须手动 source。长任务建议先进入 `tmux new -s usar_v2`，按 Ctrl+B 后按 D 离开，使用 `tmux attach -t usar_v2` 返回。断开 SSH 后需保持服务器开机。

```bash
cd /root/autodl-tmp/Unicorn-main

# 正式训练，六组各 6 个 worker
.venv/bin/python -B -u tests/usar_v2/run.py train --study grid5_v2 --methods f1 m1 m14 s123 e3 e6 --until 1500 --parallel 6

# 中断后继续至累计 1500 轮
.venv/bin/python -B -u tests/usar_v2/run.py train --study grid5_v2 --resume --until 1500 --parallel 6

# 训练结束后评测最佳模型，自动汇总
.venv/bin/python -B -u tests/usar_v2/run.py evaluate --study grid5_v2 --until 1500 --parallel 6

# 只重新生成报表
.venv/bin/python -B -u tests/usar_v2/run.py analyze --study grid5_v2 --until 1500
```

- 默认全部六组。只跑部分方案时，对训练、恢复、评测、分析均使用同一份 `--methods`，例如 `--methods f1 m1`。想额外评测末轮权重，加 `--endpoint final`。已完成的评测会复用，中断的方案重新评测。
- `--parallel 6` 对应 36 个 CPU 采样进程，一张 GPU 内同一 study 串行执行 PPO 更新，验证组间可并行。当前服务器 16 个 CPU 核心，若资源紧张可改为 `--parallel 2` 或 3，每组仍为 6 个 worker。避免在同一张卡同时运行多个 study，GPU 互斥锁仅在同一 study 内生效。
- 终端显示方案、进度、worker 0 仿真秒数、更新与验证阶段、已提交轮次、奖励、最佳验证 ATT，长采样期间约 10 秒一次。案例目录 console.log、evaluation.log 保存详细输出。
- 每个 worker 运行 3600 仿真秒，每 15 秒选相位，切换含 5 秒黄灯。每轮保留 6 × 239 × 25 = 35850 个路口样本。每 50 轮使用 2000 至 2900 共 10 个种子验证，按平均 ATT 最低选模。正式评测用 1000 至 1900 共 10 个独立种子，间隔均为 100。训练种子 0，验证与评测策略种子分别为 2026 和 21。无早停。
- 每 10 轮、验证轮和手动阶段终点保存状态。保留两份滚动检查点及每 100 轮和手动阶段的归档。Ctrl+C 停止后，各组从各自最近提交的轮次恢复，未提交部分重算。恢复内容包括权重、优化器、worker 状态、随机数和验证选模历史。已完成组会跳过。普通 train 也会续跑，--resume 额外检查实验已存在。每个 study 归档代码和配置，后续研究更改代码要换新 study。
- 允许先使用 `--until 100`，后续在同一 study 将累计目标增至 1500。50 轮之前没有验证最佳权重。训练结束不自动启动正式评测。

## 六个研究假设及观测

五个 Actor 方案在原 Unicorn 的策略分数上加入新分支，E6 在最终归一化之前重新构造条件分布。S123 保留 Actor，用原生 PPO 裁剪目标和修改后的优势训练。六组均从头训练，不加载历史基线权重。独立方法有各自的编码和评分路径，不把五个 V1 输出相加。以下时间窗和容量先验是待实验检验的选择。

| 方案 | 表征、决策和训练信号 | 诊断指标 |
|---|---|---|
| F1 | 独立编码进口需求和出口供给，融合转向停车及行驶数、未知停车数、连续队尾比例、下游入口空闲比例，按候选相位加入连续许可前缀。读取下游路口最近三个决策的排队总量。先分配共享进口，再分配共享出口。预测首 15 秒原排队车辆放行量和未来 60 秒本路口及一跳邻居的累计停车车辆秒，两个预测和匹配特征一起评分。 | 放行与区域成本 MAE、完整窗口数、资源限制量、两个预测最优相位冲突率 |
| M1-V2 | 车道编码后融合真实转向需求与行驶需求，构建相位表示，逐个 Movement 与 Phase 匹配并评分。共享进口的许可权重和最多为 1。 | 匹配分数离散程度、动作分布变化、混合与未知转向 |
| M14-V2 | 用前三种可行流向的停车与行驶需求及前 8 辆车的候选许可序列，采用逐车 GRU 和条件概率连乘估计预期连续放行量。只监督到第一辆未通过的车，后续条件样本删失。 | 队首阻塞、有效样本数、首车 Brier 分数、截断至 8 辆的前缀 MAE |
| S123-V2 | 集中式 Critic 增加个体 5 动作、关联路口 5×5 联合动作、全网分解价值。按当前需求、下游负载、空间和阻塞选一个关联下游。旧策略对各级候选动作求精确期望，中心化的信用经尺度校准后加入 GAE，再进入原 PPO。 | 三级优势绝对值与标准差、各级拟合损失、信用校正幅度和权重、关联路口编号 |
| E3-V2 | 对三时刻的分段队列、队尾、密度和排队变化做车道 GRU 编码。按候选许可与保持状态预测下一周期队列变化 d，利用 Q×d + d²/2 及预测向量参与评分。 | 队列变化 MAE、不变预测 MAE、所选漂移量 |
| E6-V2 | 对三时刻的车道及车队状态做 GRU 编码，预测决策时在 50 m 外的行驶车辆在 5、10、15 秒内首次到达近端或通过的累计数量。先学习保持概率，再在非当前相位上计算条件切换分布。首次决策直接在全部相位中选择。 | 各时间窗的首达量与 MAE、保持概率、切换率、车队失绿与无效切换 |

## 结果与后续分析

以 `tests/usar_v2/results/grid5_v2/` 为根目录。每个 study 记录协议 `protocol.json`，各方法的源码、模型、指标都按方案隔离。新目录的 results 已被本地 .gitignore 排除。

| 相对路径 | 建议用途 |
|---|---|
| `cases/<方案>/training.jsonl` | 每轮一行，保留 6 个 worker 的交通种子、平均停车队列、未完成车辆秒、待入网车辆秒、完成量、传送、隐藏与混合排队、切换率、策略变化、各方法诊断。另含 PPO 损失、熵、KL、裁剪比例、VAE 与对比损失、梯度范数、更新耗时和显存峰值。更新耗时含 GPU 排队。 |
| `cases/<方案>/traces/*.npz` | 第 1 轮及每 100 轮抽取 worker 0。保存决策前上下文、车道统计、策略、动作、奖励、预测、实际标签、原始训练缓冲及 VAE 统计。回滚后只分析已提交的轮次。 |
| `cases/<方案>/train/validation/selection.json` 和 `train/convergence/` | 各验证轮的选择历史及收敛诊断。收敛估计与验证最优轮次是两个概念。 |
| `cases/<方案>/stages/1500/` | best_att.pkl 是最佳验证模型，final.pkl 是末轮权重，full.pkl 还保留恢复状态。 |
| `evaluations/1500/<方案>/best_att/` | data/metrics.json 含每个测试种子与汇总结果。traffic/seed_*.json 和 npz 含诊断、逐决策输入和输出。 |
| `reports/1500/best_att/f1_m1_m14_s123_e3_e6/` | summary.csv 和 summary.json 总表，training.csv、validation.csv 为训练与验证曲线，validation_seeds.csv、evaluation_seeds.csv 为按种子展开的交通和方法指标。 |

正式 1500 轮 CUDA 最佳模型评测还会输出 paired.csv（相对 Unicorn）、comparisons.csv 和 paired_all.csv（相对 Unicorn 与对应 V1，F1 以 V1 M1 为第二参照）。先核对历史协议、模型身份、种子和时长。缺少 V1 评测归档时跳过该参照。ATT 改善率为正表示更好，差值一律按新方法减参照计算。训练、验证和测试有独立用途，建议先看验证曲线，再看测试 ATT、AWT、AQL、完成车辆数及剩余车辆，最后按拥堵程度与各机制的有效样本数解释差距。10 个测试流量种子不能替代重复训练。

### 轨迹口径与限制

- 主轴依次为决策时刻、25 个路口。policy、base_policy 的末轴是 5 个候选相位。base_policy 表示同一个模型去掉当前分支分数时的分布，不能替代独立训练的 Unicorn。S123 只通过训练信用改变 Actor，两份分布相同。
- context 的后 3 轴依次为 5 个候选相位、12 个转向或 6 条进口车道、特征。每个转向的 F1、M1、S123 分别为 21、10、13 维，每条车道的 M14、E3、E6 分别为 20、24、41 维。lanes 的末轴是排队、近端排队、隐藏排队、队尾比例、可用空间比例、入口空距、阻塞、队列变化。lane_ids、tls_ids、movements、region 用于还原拓扑。
- targets 仅含实际轨迹测量。F1 为原停车车辆放行数、区域停车车辆秒、完整窗口掩码，最后三个不完整窗口不参加成本损失。60 秒成本包含未来三步策略的影响。M14 为连续通过数与原排队数，E3 为下一周期排队变化，E6 为累计首达数。S123 的轨迹存即时奖励，拟合时使用 PPO 回报。M1 无额外监督，忽略占位 targets。
- F1 假设平均 2 秒放一辆车，对预测量设置共享容量约束，实际放行仍由 SUMO 决定。S123 每个路口选择一个关联下游，在分解价值模型上计算期望，前 50 轮将信用权重线性增至 0.3。未选择的相位只有模型估计，没有逐一回放的仿真真值。原始车道快照和转向意图依赖 SUMO，分析时需说明感知条件。
- 只支持当前 Grid 5×5 拓扑。此实验比较整套方法，如需判断单个特征的贡献，应另做相同训练协议的消融。

## 可选自检

以下命令在项目根目录执行，与正式研究目录分开。check.py 实际运行两次短更新，中间退出并恢复，再检查独立评测。check_interrupt.py 在 E3 验证时发送中断信号并检查回滚。完整长度测试每组运行一轮，含一个验证种子和一个测试种子。

```bash
.venv/bin/python -B -m unittest discover -s tests/usar_v2 -p 'test_v2.py' -v
.venv/bin/python -B -u tests/usar_v2/check.py
.venv/bin/python -B -u tests/usar_v2/check_interrupt.py
.venv/bin/python -B -u tests/usar_v2/run.py train --mode fullcheck --study local_fullcheck
.venv/bin/python -B -u tests/usar_v2/run.py evaluate --mode fullcheck --study local_fullcheck
.venv/bin/python -B -u tests/usar_v2/check.py --existing tests/usar_v2/results/local_fullcheck
```
