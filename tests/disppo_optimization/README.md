# DisPPO 实现自检与固定数据诊断

只修改 `tests/disppo_optimization/`。已提供四组分阶段对照入口 `run.py`，
以及测试内混合机制 `variants.py`、训练入口 `entry.py`、报告 `analyze.py`。

## 四组策略训练，手动启动

四组为 baseline（当前修正公式的 Unicorn）、disppo（当前 DisPPO）、
hybrid_low、hybrid_high。混合方案使用：

`Lcritic = 0.5*MSE(V,G) + eta*QuantileHuber(q,G) + 2e-4*LVAE + 1e-5*LCL`。

其中 G 是原带末端自举的折扣回报样本。Actor 保持标量 GAE（λ=0.95）。
仅当前 DisPPO 对照保留原分布式 TD(λ) 目标。其余参数沿用当前源码，
κ=1、17 分位数、初始间距 0.1；KL2Clip、AES、联合机制关闭。
四组都从随机权重开始，公共权重和首批公共轨迹必须通过哈希配对。

前置 `hybrid_diagnostics.py` 已在 CPU 上运行，使用三个随机初始化及两条固定训练轨迹
校准辅助梯度，选出 eta_low=1.26987052、eta_high=5.07948209。
权重按共享骨干初始梯度约 5%/20% 的比例选择，不使用保留测试集或动态调节。
同一模型的实际训练梯度比例可能随数据和训练进度变化。

首次启动（默认单个训练种子 0，GPU 更新，六个 CPU 采样 Worker）：

```bash
cd /root/autodl-tmp/Unicorn-main
.venv/bin/python -B -u tests/disppo_optimization/run.py --until 100 --seeds 0
```

**上面的命令会真正训练。** 目前没有由本次开发启动默认 100 轮实验。
四组顺序运行，每轮六条完整 3600 秒轨迹，240 状态、239 有效转移，
Actor/Critic 各六 epoch。总预算首次固定为 400，先在第 100 轮保存阶段结果并暂停。
早停关闭，验证间隔 50，checkpoint 间隔 25，保留最近两个可恢复 checkpoint。
ILD 输出关闭；本实验成功提交后清理自己的仿真工作区。

终端实时显示组别编号、Worker 采样开始/完成、Actor/Critic 各 epoch、PPO 更新开始/完成、
`completed update N/400`、验证、逐种子评测、恢复跳过项。
子进程无新输出 30 秒时显示心跳和已运行时间。完整输出同步保存日志。

如果中断，或准备继续到 200/400 轮，使用同一个输出目录恢复：

```bash
.venv/bin/python -B -u tests/disppo_optimization/run.py --resume --until 100
.venv/bin/python -B -u tests/disppo_optimization/run.py --resume --until 200
.venv/bin/python -B -u tests/disppo_optimization/run.py --resume --until 400
```

恢复会读取冻结种子、设备、权重、配置和源码。已经完成的训练及与模型哈希匹配的
评测不会重跑。不要通过修改 max_episodes、eta 或源码来续训。
新的独立训练种子使用新输出目录，例如：

```bash
.venv/bin/python -B -u tests/disppo_optimization/run.py --until 100 --seeds 31 47 \
  --output tests/disppo_optimization/results/hybrid_repeat_31_47
```

### 验证集与保留测试集

验证种子 22001 至 22005，用于选模和阶段开发对照。
默认阶段评测 `final`、`best_att`、`best_queue` 全部在验证集运行。
best_queue 要求每个验证种子的完成流率达到同种子 MaxPressure，比例为 1.0；
无合格模型时明确缺失。两套选择规则都不改变训练梯度。

保留测试种子为 73001 至 73010，与程序自检所用的 72001 分开。**默认不会运行保留测试集。**
方案固定后，显式运行，例如：

```bash
.venv/bin/python -B -u tests/disppo_optimization/run.py --resume --until 400 --evaluate-test
```

将测试结果用于继续选择参数会失去保留集的意义。验证集对照也不等于独立测试结论。

### 输出位置

默认：`tests/disppo_optimization/results/hybrid_grid5x5_400/`。

- `protocol.json`、`calibration.json`：冻结实验预算、设备、配置、权重及文件哈希。
- `pairing.json`：公共初始权重和首批轨迹配对。
- `cases/<方法>_seed_0/train.log`：完整训练输出。
- `cases/.../hybrid_losses.jsonl`：混合方案 MSE、分位数辅助损失和权重。
- `cases/.../train/convergence/training_rewards.jsonl`：逐轮奖励。
- `cases/.../train/tensorboard/`：原训练器的损失、梯度等 TensorBoard 记录。
- `cases/.../stages/100/endpoints/`：独立保留的三个模型端点。
- `reports/stage_100/validation/report.md`：第 100 轮验证集对照。
- `reports/stage_100/validation/summary.json`：逐训练/交通种子结果及相对基线变化。
- `reports/stage_100/validation/training_history.csv`：逐轮奖励、PPO 更新耗时和混合损失。
- `summary.json` 内 `gradient_norms_summary_windows`：原 TensorBoard 汇总窗口的梯度范数，不是逐轮梯度。
- `reports/stage_400/test/`：显式运行保留测试后才会出现。

重新汇总已有输出，不进行训练：

```bash
.venv/bin/python -B tests/disppo_optimization/analyze.py \
  tests/disppo_optimization/results/hybrid_grid5x5_400 --until 100
```

### 新增训练自检

```bash
.venv/bin/python -B -u tests/disppo_optimization/check_training.py \
  --output tests/disppo_optimization/results/新的自检目录
```

自检目录必须不存在。自检禁用 GPU，启动独立地址/临时目录的 CPU Ray 集群，
不会连接当前训练集群。包含 η=0 的完整采样/GAE/Actor/Critic/Adam 等价检查、
四组真实六 Worker 更新、两种评测集合、两种混合方案的连续/恢复对照、
早期阶段保留、端点修复、冻结参数防篡改，以及一次六 Worker 3600 秒完整更新。
这些少量训练只用于检查代码，不能用于比较研究效果。

`check_reports.py` 另外覆盖逐 epoch 进度、已提交模型端点自动修复、
无合格 best_att/best_queue、无有效 ATT 的缺失统计，以及奖励/损失/梯度/耗时报告。
其中为了覆盖 best_queue 成功分支，明确使用一次零参考流率故障注入，
保存在 `results/report_checks/selector_fixture.json`；该夹具不代表真实 MaxPressure 指标，
也不会用于手动 100 轮实验。手动实验始终重新测量并冻结真实 MaxPressure 参考。

本次自检总记录为 `results/all_checks.json`。

校准需要重新运行时使用新的输出目录，并在首次启动 run.py 时传入对应
`--calibration <目录>/results.json`；现有实验恢复始终使用内部冻结副本。

下文原有的 `check.py` 与 `critic_diagnostics.py` 都启动自己的低优先级 CPU 子进程，PyTorch 单线程，禁用 CUDA，
不启动或连接 Ray 集群，也不操作其他进程或持久终端。SUMO 固定使用独立进程中的
libsumo 1.16.0，生成文件只写入本次输出目录，ILD 输出关闭。
会使用一个 CPU 核及额外内存，因此无法承诺对同时运行的训练完全没有资源竞争。

## 实现检查

```bash
cd /root/autodl-tmp/Unicorn-main
.venv/bin/python -B -u tests/disppo_optimization/check.py \
  --output tests/disppo_optimization/results/check_verified
```

输出目录必须尚不存在。默认读取旧对照实验的标量基线第 100 轮 `final.pkl`，
可以用 `--checkpoint <已完成的标量基线模型>` 更换。不会读取或修改正在训练的模型。

覆盖：

- 分位数有序、零均值偏移、初始跨度及偏移头更新。
- D-GAE 均值与标量 GAE 等价、λ=1 回报、真正终止与片段自举、目标停止梯度。
- 与参考 DisPPO 作者函数核对目标、损失、梯度和可选价值裁剪。
- 冻结策略真实采集四条 3600 秒 Grid5x5 轨迹，每条 240 状态、239 有效训练转移。
  训练种子 32341/32342，诊断种子 32343/32344，Actor 不更新。
- 两个正式 PPO 分支分别运行一次六 epoch 更新，使用真实轨迹的前八步。
  将测试辅助函数的 Critic 参数与 Adam 状态和正式训练函数逐位比较。
- η=0 的混合损失公共 Critic 参数及 Adam 与基线一致，η>0 能更新分位数头。
- 测试内 Critic 四步连续更新与两步保存/恢复再两步的参数、Adam、随机状态完全一致。
- 300 秒正式评测器/模型保存加载冒烟检查。短评测不作为效果证据。

`results.json` 记录检查结果；`trajectories.pt` 保存诊断用固定数据及其 SHA256。
`protocol.json` 保存原项目、冻结源码、模型和测试脚本的哈希。
`isolation.json` 核对正式源码、配置、地图、原模型及测试脚本未被改变。
输出中保留冻结源码和测试代码副本以供审阅。恢复检查只覆盖此处固定数据 Critic，
不代表尚未实现的 100 轮训练器已通过恢复验证。

## 固定数据诊断

实现检查通过后运行：

```bash
.venv/bin/python -B -u tests/disppo_optimization/critic_diagnostics.py \
  --dataset tests/disppo_optimization/results/check_verified/trajectories.pt \
  --output tests/disppo_optimization/results/diagnostics_verified
```

四组均从同一标量基线模型出发，使用相同冻结数据和公共参数。
新增分位数头使用生产实现，初始化不会改变公共权重。
各组 Adam 均重新初始化，没有恢复原 100 轮训练的优化器状态，因此不等同于原训练续跑。

| 组 | 结构 | 目标 | 损失 |
|---|---|---|---|
| C0 | 标量 | 原带末端自举的折扣回报 | MSE |
| C1 | 标量 | TD(λ=0.95) | MSE |
| C2 | 标量 | 原带末端自举的折扣回报 | Huber，κ=1 |
| C3 | 17 分位数 | 分布式 TD(λ=0.95) | 生产 Quantile Huber，κ=1 |

统一沿用生产价值/VAE/对比损失系数、Adam 学习率和梯度裁剪。
每组默认 **24 次 Critic 优化器更新**，不是 24 轮策略训练。
训练交替使用两条训练轨迹，默认每次使用完整 239 步序列，GRU 从零状态开始，
保持与完整轨迹评测相同的循环上下文。`--window 32` 可做短片段敏感性检查，
但中间片段从零重置 GRU 会改变其上下文，不应作为主要结论。
固定片段调度和随机种子，各组相同。全序列指标使用每条轨迹 239 步，
以固定的三次潜变量噪声采样计算平均预测和噪声相关误差。

参考回报和 TD(λ) 目标统一由同一个冻结 Critic 构造，此后不随各组训练改变。
RMSE、EV、平均偏差统一对公共折扣回报计算；另报各组自身目标均值的 RMSE。
训练/诊断按 SUMO 种子隔离，不随机拆分相邻时间步。

梯度探针使用一条完整的 239 步、25 路口轨迹，报告：

- 价值/VAE/对比任务对共享骨干的加权梯度范数、价值与辅助梯度夹角。
- 全网络裁剪前梯度范数、裁剪比例及缩放系数。
- 分位数或标量残差、Huber 线性区间比例、分位数跨度。
- C3 在相同参数/数据上 κ=1/5/10 的梯度探针，不额外训练调参。

共享骨干排除最终标量线性层与分位数偏移头，保留其余公共 Critic 参数。
测试损失的计算顺序通过正式训练函数的逐位参数/Adam 对照验证。
正式训练有六个 Worker，而探针仅一个；VAE KL 使用 sum，梯度比例随批量变化。

产物为 `results.json`、`metrics.csv`、`report.md`。脚本会校验数据来源为通过的自检、
数据哈希一致、模型一致、生产源码/配置快照一致，避免误用旧数据。
`--steps`、`--window`、`--draws` 可调，但应在比较前固定。

## 结果边界

这是一个冻结策略、一个已训练基线 Critic 的局部诊断，不能据此宣称 ATT 改善，
也不能把 TD(λ) 目标相对折扣回报的拟合差异直接解释为策略优劣。
测试没有更新 Actor，也没有训练 H1/H2 混合方案。
是否需要后续 100/200/400 轮对照，应结合诊断结果决定。

本次已运行的完整序列结果见 `results/diagnostics_full_sequence/`，
中文分析见 `results/analysis.md`。`results/diagnostics_verified/` 是额外的
32 步短片段敏感性检查，不能与完整序列结果混合排名。
