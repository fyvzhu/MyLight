# DisPPO 后续验证：同一历史状态续跑与成本预测

本目录接着 `risk_diagnostics_v1` 的 60 条结果工作；不修改旧测试、正式代码、奖励或 ATT
best_model 规则。训练候选由诊断结果决定，本阶段没有自动启动 PPO 训练。

## 已有数据的短检验

```bash
.venv/bin/python -B -u tests/disppo_suite/followup/check.py
.venv/bin/python -B -u tests/disppo_suite/followup/run.py --phase offline
```

`check.py` 做数学分解、无未来特征泄漏、训练折标准化、真实 SUMO 历史前缀/GRU 编码一致、
缓存恢复、拒绝不同前缀及拒绝更改恢复协议的检查。默认使用新目录，不接触其他终端。

`--phase offline` 复用 54 条分离随机数轨迹，不重新仿真。按整个交通种子留出，比较：
仅时钟、均值信息、额外分位数信息、当前物理积压信息及组合，对未来平均未完成车辆数的预测。
均值组已包含各路口均值的空间差异；分位数组只增加状态内分布形状，避免把空间统计的收益
误归于分位数。超参数固定，不在留出的交通种子上调参。
线性探针会拟合回归系数，但不会更新任何 Unicorn Actor/Critic，不是交通训练效果。

## 较长的条件续跑：手动命令

在项目根目录、自己的持久终端中运行：

```bash
.venv/bin/python -B -u tests/disppo_suite/followup/run.py --until-replicates 8
```

默认两份原模型 × 3 个开发交通种子 × 1200/2400 秒两个锚点 × 每状态 8 次续跑，
合计 **96 条仿真轨迹，PPO 更新数为 0**。不是再跑 96 轮训练。
每条轨迹从原策略种子 21 重放历史；到锚点后才独立重设未来 VAE/动作随机数，保留 Actor/Critic
GRU 历史。所有历史动作、奖励、物理状态必须与旧轨迹匹配，同组状态/编码指纹必须一致。
不把当前模型的回报当成另一个模型 Critic 的真值。

Critic 使用分支实际执行的邻居动作，每个分支再抽取 8 份 Critic 潜变量预测。混合分布使用
分位数原子构造，不把分位曲线平均误当混合分布的分位数；不把局部回报分布的平均当全网 CVaR。
每组报告未来回报样本方差、可重复的均值偏差、Critic 潜变量波动与探索性蒙特卡洛区间。

**交通生成与 SUMO 种子不变**，因此只重采样未来策略随机性，不能据此声称分离了全部交通噪声。
两模型由各自策略到达不同状态，因此组间不是“同一物理状态下谁的 Critic 更准”。
有限 40/80 步回报仍不是无限时域条件真值。

重复相同命令可恢复；逐条原子保存与校验。网络断开但 tmux 内仍在运行时不必重复启动。
需要更多条件样本时，可保持其他参数不变增加到预留的 16 次，不重跑已完成条目：

```bash
.venv/bin/python -B -u tests/disppo_suite/followup/run.py --until-replicates 16
```

CPU 单线程、低优先级、独立 libsumo，不启动 Ray/GPU。终端显示仿真秒数/分支计数；30 秒无输出
有心跳。完整保留源代码、模型、输入与输出校验；不生成 ild.out。
根 `config.yaml` 不是本阶段输入：外部 HeteroLight 修改该文件只记录，不再触发旧版那种最终报错。
生产 `.py` 或地图变化仍会报错。新输出路径必须位于 tests 且与旧实验分开。

## 输出

```text
tests/disppo_suite/results/disppo_followup_v1/
  offline_report.md / offline.json
  conditional_report.md / conditional_stage_8.json
  conditional_stage_16.json              # 如果延长到 16 次
  branches/*.json / *.npz
  protocol.json / isolation.json
  source/ / risk_runtime/ / test_code/ / inputs/
```

只有每组第一个续跑额外保存整段因果 Actor 编码、原观测摘要与成本目标，供按交通种子留出的
信息探针使用；后续重复保留紧凑的锚点数据。Actor 编码的全网池化属于集中式分析，并不说明
原分散式 Actor 可直接使用同样信息。原观测摘要有损，不能从探针误差证明原观测缺少信息。

判断顺序：先区分随机波动与重复偏差，再检查现有编码/额外物理信息是否改善成本预测。
在结果复核前不指定风险系数、不默认增加 Huber κ 或 Critic 权重，不把拟合提升当交通提升。
若证据支持，下一步只确定一个适配候选，并另行提供基线/完整 DisPPO/候选的同预算 100 轮
训练命令；不借本入口直接启动尚未确定的训练方案。
