# Unicorn＋DisPPO：交通失效归因与成本分布前置检验

本目录实现本轮约定的前置验证，所有代码和新输出都在 `tests/disppo_traffic_diagnostics/`。
不修改正式模型、奖励、Actor 输入、选模规则、根配置或旧实验；不自动训练风险Actor。
复用的正式模型SHA256与原评测一致：

- Unicorn：`206366883a795ac884350cdbe70ced2535ce4d72603a083ecfd4d2ef9ab3b7f1`，验证选中1400轮。
- DisPPO：`7f1cee16f499e934c6d4c87579cf57e5369e1bc4409e0a6e0000e0f14b1e0278`，验证选中2000轮。

当前正在运行的 DreamerV3＋TD-JEPA 测试无需停止。短测使用低优先级、CPU单线程，
不创建CUDA上下文、不启动或连接Ray、不操作其他终端/进程。没有安装或升级依赖。

## 本轮已经完成

- `results/checks_final/checks.json`：数值和真实SUMO检查；两个正式模型、两个短交通场景，
  探针开启/关闭的动作、奖励、概率完全一致；额外续跑与原截止点的历史前缀及策略RNG一致；
  缓存恢复、协议变化拒绝、零完成车辆、CPU无CUDA/Ray和正式源码/配置不变。
- `results/audit/report.md`、`report.json`：原10种子CSV的车辆守恒核算，不重新仿真。
- `results/offline_verified/report.md`、`report.json`：复用已有54条分离随机数轨迹，
  拟合小型成本预测头。不会更新任何Unicorn Actor/Critic。
- `results/offline_800/report.md`、`report.json`：同一折分下800步拟合敏感性检查，已完成。
  最终正确性检查约16.1秒，200步离线比较约17.7秒，800步约66.7秒。

当前旧数据上的发现：DisPPO的120秒全需求成本均值RMSE从当前状态输入的20.743降到
加入历史后的18.036；pending从17.420降到12.417。完整分布在主要全需求目标上的q80
pinball为5.598（200步）/5.261（800步），仍未超过“历史均值＋经验残差”的5.130。
pending分布的部分指标有小幅收益，但没有形成全面稳定优势。这里没有证明闭环交通收益，
也不据此否定所有分布方法；下一步仍是补采原退化场景的物理时序。

自检短轨迹只验证代码正确性，不是交通性能比较。开发时名字含`checks_v*`、
`offline_cached`的目录是较早检查版本；以上路径对应最终交付版本。

## 短测试命令

在 **Unicorn-main 根目录**执行：

```bash
.venv/bin/python -B -u tests/disppo_traffic_diagnostics/audit.py
.venv/bin/python -B -u tests/disppo_traffic_diagnostics/offline.py --output tests/disppo_traffic_diagnostics/results/offline_verified
```

相同离线协议会复用完成的报告；修改步骤数、采样步距、代码或输入必须使用新的输出目录。
重新运行正确性检查时也要选择新目录：

```bash
.venv/bin/python -B -u tests/disppo_traffic_diagnostics/check.py --runtime --output tests/disppo_traffic_diagnostics/results/checks_new
```

`audit.py`要求两组需求文件相同且为确定速率流，使用逐秒累计入网D和到达A：

```text
Δpending(t) = D_baseline(t) − D_disppo(t)
Δinserted_unfinished(t) = [D_disppo(t)−A_disppo(t)] − [D_baseline(t)−A_baseline(t)]
Δall_unfinished(t) = A_baseline(t) − A_disppo(t)
```

每秒累加后得到车辆·秒；相同的计划需求抵消，因此这里比较差分，不伪造绝对pending轨迹。
已入网未到达包括暂时teleport的车辆，不能用当前lane车辆ID数量代替。
该结果证明核算中的等待转移现象，不足以确认某车道回溢。

## 离线对照及标签

复用 `tests/disppo_suite/results/risk_diagnostics_v1/` 的54条分离随机数轨迹，
逐一核验模型、冻结源码、轨迹身份和数组哈希；不把6条旧联合随机数回放混入折分。
按整个交通种子留出，同一交通种子的全部策略重复和时间窗口只进入同一折。
目前只有1000、1400、32361三个旧开发种子，不能当作原1600/1800/1900轨迹的归因结果。

每个冻结策略分别预测未来4/8个决策步，即60/120秒：

1. 全部尚未完成需求的平均车辆数，包括已入网未到达和等待入网。
2. 等待入网的平均车辆数。
3. 全路口停止车辆数的未来决策边界平均值，明确标注为排队代理。
4. 新采集数据另外预测阻塞绿灯暴露代理比例。

输入为窗口开始时的全局积压、pending、路口队列及出口占有率摘要、时钟。
`history`组再增加过去15/30/60/120秒的变化；新采集数据另有存储空间/出口入口排队代理。
全部输入因果可得；不使用未来观测、当步实际邻居动作或回报分位数作为成本预测输入。
这些集中式物理信息不等于现有分散式Actor已具有这些输入。

同一个输入族内比较：历史经验分布、当前值保持不变、期望成本、单个q80、17点完整分布，
并加入“期望成本＋训练折经验残差分布”的低复杂度对照。
骨干均为标准化线性特征，不进行网络结构搜索。均值用固定ridge；分位数用固定批次/步数的pinball优化，
完整分布以位置项加正间隔保证有序。单q80和完整分布均从训练折ridge/残差分位数初始化。
标准化、目标尺度、残差分布、严重成本事件q90阈值均只在训练折确定。
默认每4步取一个训练/测试样本，减少数据量，但不声称消除了窗口相关性。

报告均值MAE/RMSE、q80 pinball、覆盖区间、分位数CRPS近似、PR-AUC的AP实现和事件正负样本数。
零成本有点质量，应检查 `P(Y<q) ≤ τ ≤ P(Y≤q)`，不能要求非严格覆盖率恰好等于τ。
单个q80没有完整CDF，其CRPS为null；均值作为点质量分布时CRPS=MAE。
事件缺少任一类别时AP为null，不作为预测成功。
AP是高成本事件排名，不能称为真实回溢识别率；固定需求曲线下还要结合persistence/时钟等简单信息解读。

可手动增加小预测头的优化预算，检查200步结论是否对拟合预算敏感：

```bash
.venv/bin/python -B -u tests/disppo_traffic_diagnostics/offline.py --steps 800 --output tests/disppo_traffic_diagnostics/results/offline_800
```

这是离线拟合敏感性测试，不是800轮PPO训练。线性探针失败只能否定当前探针的收益，不能否定一切风险控制。

## 较长测试：冻结模型采集，交由手动运行

CPU版可与现有训练分开运行：低优先级、单进程单线程，不占GPU，不使用Ray。
它仍消耗少量CPU/内存和磁盘，若希望完全避免资源争用，可等现有测试结束后再执行。

```bash
.venv/bin/python -B -u tests/disppo_traffic_diagnostics/collect.py --device cpu --output tests/disppo_traffic_diagnostics/results/replay_cpu
```

共两个已有模型×原10种子，每段3600秒排名前缀＋1200秒标签续跑，共20段，**PPO更新数为0**。
保留整个1000→1900序列是为了正确处理原评测没有逐episode重置策略RNG的事实。
到3600秒保存CPU/CUDA/NumPy/Python策略RNG；额外续跑结束后恢复，避免污染下一个episode。
被动Critic使用独立且受保护的RNG；当前已执行邻居动作只用于回顾性价值误差诊断。
逐episode原子保存数组、下一episode应恢复的RNG和哈希；重复相同命令会恢复，不重复已有采集。
每300仿真秒报告进度，子进程30秒无输出有心跳。

**CPU随机流与原GPU随机流不同，CPU版是新诊断协议，不声称精确复现原失败。**
若要归因原报告1600/1800/1900，等当前Dreamer测试结束、GPU可用后运行严格版：

```bash
.venv/bin/python -B -u tests/disppo_traffic_diagnostics/collect.py --device cuda --require-original-match --output tests/disppo_traffic_diagnostics/results/replay_original_cuda
```

严格版逐episode核对原ATT、AWT、AQL、Queue和完成数；失败时停止并输出`*_replay_mismatch.json`，
不会把不同轨迹解释为原始失败。原GPU数值环境/随机性可能导致不一致，需要先分析差异。
CUDA严格版未在正在占用GPU的当前训练旁运行；交付验证覆盖CPU路径和实际SUMO流程。

采集后运行相同的分组离线比较，例如CPU数据：

```bash
.venv/bin/python -B -u tests/disppo_traffic_diagnostics/offline.py --collected --reference tests/disppo_traffic_diagnostics/results/replay_cpu --output tests/disppo_traffic_diagnostics/results/offline_replay_cpu
```

若使用CUDA严格版，将上面reference改为`results/replay_original_cuda`，并选择新的output即可。

采集物理代理包括：全车道停止队列、出口占有率、按车长＋minGap估算的粗剩余存储比例，
以及出口车道入口7.5米范围内的停止车尾。
“绿灯＋入口存在排队＋对应出口入口存在停止车尾”记为阻塞绿灯暴露秒数；它仍是物理代理，
没有排除让行冲突、车道变换等原因，不能直接当作经因果验证的回溢标签。
`junction_physical`最后一维顺序为 `[queue, occupancy_fraction, min_free_storage, any_entry_tail, blocked_green]`。

## 为什么本轮没有新增风险Actor训练

标量TD(λ)对照已完成400轮，保留原结果：`tests/disppo_suite/results/grid5x5_400/report.md`。
此前100轮纯成本辅助头和六组2500轮实验也不会被本入口重跑。
本阶段要先确认原退化轨迹的交通失效机制，以及完整分布相对单q80、均值＋经验残差是否提供额外信息。
当前尚没有据此确定的风险Actor候选，故不提供会自动启动未经诊断支持的新2500轮训练命令。
结果成立后，再确定局部成本/历史价值修正中的单个候选，并编写R0–R3配对训练与恢复入口。

请反馈所选采集目录和后续离线目录中的`report.md`、`report.json`；若严格版不匹配，反馈
`*_replay_mismatch.json`与对应日志。原始npz及protocol留在机器上，后续可以直接复用。
