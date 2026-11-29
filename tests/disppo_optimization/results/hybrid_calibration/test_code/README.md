# DisPPO 实现自检与固定数据诊断

只修改 `tests/disppo_optimization/`。暂未实现 100 轮对照入口 `run.py`。

两个入口都启动自己的低优先级 CPU 子进程，PyTorch 单线程，禁用 CUDA，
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
