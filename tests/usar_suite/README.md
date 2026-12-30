# USAR 五组 Unicorn 改进实验

在 RTX 4090 上独立训练 E3、S123、E6、M14、M1。基线只读复用，五组从相同随机种子分别初始化，不加载第 1050 轮的基线权重。正式生产目录和根目录 config.yaml 不写入。代码用 tests/traffic_suite/results/screen_v1 的原生源码和训练协议构建独立副本，依赖 tests/usar_diagnostics 的车辆采集函数，训练不依赖上一次诊断输出。

## 操作

在项目根目录运行。使用项目虚拟环境，脚本为子进程设置 SUMO_HOME 和 PATH，不需要手动 source。

```bash
cd /root/autodl-tmp/Unicorn-main

# 五组同时训练，每组 6 个 worker，累计 1500 轮
.venv/bin/python -B -u tests/usar_suite/run.py train --study grid5_v1 --methods e3 s123 e6 m14 m1 --until 1500 --parallel 5

# 中断后恢复
.venv/bin/python -B -u tests/usar_suite/run.py train --study grid5_v1 --resume --until 1500 --parallel 5

# 用每组验证集 ATT 最好的模型评测，自动生成基线对比
.venv/bin/python -B -u tests/usar_suite/run.py evaluate --study grid5_v1 --until 1500 --parallel 5

# 只重新汇总已完成实验
.venv/bin/python -B -u tests/usar_suite/run.py analyze --study grid5_v1 --until 1500
```

默认训练、评测、汇总均选上述五组。只跑一组可加 `--methods e3`。如需评测第 1500 轮末模型，评测时加 `--endpoint final`，单独保存，不与历史最佳模型直接比较。默认使用 CUDA。如希望分段，先设 `--until 300`，再在同一目录中改为 1500 调用训练。阶段终点会保存模型，只有每 50 轮的验证参与选模。训练前 50 轮内没有可评测的 best_att。

长任务可先运行 `tmux new -s usar`，在会话里运行训练命令。按 Ctrl+B，松开后按 D 可离开会话，稍后用 `tmux attach -t usar` 返回。断开 SSH 期间服务器需要继续运行。

### 并行和恢复

- 5 个方案各有 6 个常驻 CPU 采样进程，原 Runner 保持独立 SUMO 实例及随机数状态。进程间用专用本地连接传递轨迹，不接入其他 Ray 集群。每个 worker 只用 1 个计算线程。单机 16 核同时采样会有竞争，`--parallel 2` 可降低压力，每组仍有 6 个 worker。训练使用同一研究目录的 GPU 互斥锁，验证每组单独用 CPU，可同时进行。不要在同一张卡上另起多套不同 study 的五组训练，锁只在同一 study 内生效。
- 每轮 6 个 3600 秒 episode，每 15 秒决策，25 个路口。沿用 Unicorn 的最后一步自举，每轮 6×239×25＝35850 个 PPO 路口样本。保留原 5 秒黄灯、奖励、GRU、VAE、PPO 裁剪与 6 个优化 epoch。无早停。验证种子 2000 至 2900，评测种子 1000 至 1900，步长均为 100。训练种子 0，验证策略种子 2026，评测策略种子 21。
- 终端每次阶段或轮次变化时更新，长采样期间约每 10 秒显示心跳，包括方案、已完成轮次、百分比、已保存轮次、worker 0 仿真秒数、奖励、验证进度和历史最佳。每组还有 console.log 和 evaluation.log。首次验证前不显示最佳 ATT。
- Ctrl+C 停止当前启动器的进程。每 10 轮及阶段终点保存完整状态，保留最近两份滚动检查点，并按每 100 轮和手动阶段保存归档。中断时未提交的轮次会重算。模型、两个优化器、训练及各 worker 的随机数、仿真种子、验证和选模历史一同恢复。自动回滚多余训练行。训练命令本身也会自动续跑，`--resume` 额外要求实验和选中方案已建立。已完成阶段会校验后跳过，不能回退覆盖。
- 新 study 冻结配置、网络、源码和摘要，已有 study 继续使用其归档版本。要修改方法并重新实验请使用新的 `--study`。评测按方案缓存，未完成方案保留中断目录，重新运行会重测该方案。模型、轨迹和日志统一存放在本目录 results 下，已由本地 .gitignore 排除。

## 方法与训练信号

每组都从原 Unicorn 的相位分数出发，添加一个独立学习的候选相位分数。合法动作掩码在两者相加后生效。执行阶段只使用决策时已经可用的数据，采样和 PPO 回放使用对齐的原始特征，随原 worker 排序同步拼接，保留原 Critic。没有把新方案直接堆叠到同一个模型上。

| 方案 | 具体输入与决策方法 | 补充监督与边界 |
|---|---|---|
| E3 | 保留近端原观测。共享车道 MLP 处理 0–50、50–100、100–150、150 米以外停车数，队尾长度比、全车道排队密度、一阶二阶变化和各候选的许可比例。按放行关系汇总并学习分数。 | 不对 6 辆设硬开关。使用当前全车道位置，未改原检测器和奖励。未训练单独的 100 或 150 米基线。 |
| S123 | 逐 Movement 编码上游需求、下游排队、入口距离、剩余空间、上周期排队变化与放行、上期下游绿灯、竞争流向及共享空间分配。 | 训练时基于已执行的相邻动作许可拟合局部和一跳区域未来至多 4 个决策的平均停车成本。在下游动作固定时，逐个上游相位预测价值，减去旧策略期望形成信用信号。使用学习估计，不在每轮重新跑 25 个 SUMO 分支。 |
| E6 | 对每条车道最近三个决策的 E3 分段队列、队尾、车辆进出量、领车位置速度、车队规模、预计到达时间使用共享 GRU，按保持或切换使用不同评分头。 | 用所选动作下首组行驶车辆未来 15 秒内进入或已处于近端 50 米、或通过路口的数量监督预测。当前相位没有固定加分，其他候选一起参与 softmax。 |
| M14 | 逐相位读取各车道前 8 辆停车车辆的通行许可序列、全队许可数、连续许可前缀、队首阻塞、是否保持。 | 按车辆 ID 跟踪所选相位下 15 秒内实际通过的原队列连续前缀，联合学习长度和至少一辆通过的概率。 |
| M1 | 由当前车道与车辆路线下一条边映射真实 Movement，编码车道总队列、各转向数量与比例、未匹配数及行驶需求，按 G/g/r 关系聚合为候选相位。 | 无法匹配时保留未知量。需要仿真路线意图，实际部署需相应感知来源。 |

车头距停止线用于分段，停车阈值为 0.1 m/s。队尾、首组车队、转向及入口阻塞沿用 tests/usar_diagnostics 的定义。E6 和 M14 的监督损失权重为 0.05，S123 价值拟合和策略信用项权重分别为 0.05 和 0.02。这些是首轮实验设置。五组测试的是整套方法，额外信息和结构不同，不能直接推断单一特征的因果贡献。

## 数据记录与分析

以 `tests/usar_suite/results/grid5_v1/` 为根目录。

| 文件 | 用途 |
|---|---|
| protocol.json，cases/方案/manifest.json | 冻结原生源码及方法摘要、设备、协议、基线身份 |
| cases/方案/training.jsonl | 逐轮六个 worker 的 ID 顺序、交通种子、奖励、排队、隐藏队列、近端停车、队尾超界、未匹配转向、混合转向、下游阻塞、切换、到达和完成、待插入、未完成车辆秒、传送、机制梯度和 PPO 诊断 |
| cases/方案/traces/ | 第 1 轮及每 100 轮保存 worker 0 代表性轨迹，含状态、动作、旧策略、标签、原训练缓冲、VAE 表征。不会为每个 worker 的每一轮复制全量轨迹。 |
| cases/方案/train/validation/selection.json | 完整验证历史、最佳轮次和选模原因。每次验证的 data 及 traffic 分别保存评测结果和机制统计。 |
| cases/方案/train/convergence/ | 达到总预算时生成训练与验证曲线、收敛状态和估计轮次。收敛与最低验证 ATT 是不同指标。 |
| cases/方案/train/models/checkpoints/ | 可恢复训练的完整状态 |
| cases/方案/stages/1500/ | best_att.pkl、final.pkl、full.pkl 和 complete.json |
| evaluations/1500/方案/best_att/ | 最佳模型独立评测，包含逐种子交通、行程、候选观测及实际动作 |
| reports/1500/best_att/e3_s123_e6_m14_m1/ | summary.csv、summary.json、training.csv、validation.csv，正式评测后还有 paired.csv |

训练曲线含策略和价值损失、熵、梯度、裁剪率、VAE、对比损失、近似 KL、策略 TV、耗时与显存。E6 额外记录车队规模、到达、通过和失绿，M14 记录队首阻塞及实际连续放行，S123 记录信用幅度和拟合损失。机制计数在一个 episode 内累加，曲线取六个 worker 均值。busy 统计 50 米内按物理速度计算的停车数达到 6 的次数，与原 E2 停车计数口径可能不同。保存的 lanes 列依次为总停车数、近端数、隐藏数、队尾比例、自由空间比例、入口距离、入口阻塞和停车数变化。

正式 1500 轮 CUDA 最佳模型评测自动读取 `tests/traffic_suite/reports/unicorn_abc_1500/raw/unicorn/` 的同预算历史评测，校验最佳模型身份与种子。summary 的 ATT_improvement_pct 正数表示优于基线，paired 的差值是候选减基线，ATT 差值负数表示更快。短测、其他阶段和末模型不混入历史最佳结果。

## 自测

在项目根目录执行以下命令。检查目录与正式结果隔离。

```bash
OMP_NUM_THREADS=1 .venv/bin/python -B -m unittest discover -s tests/usar_suite
.venv/bin/python -B -u tests/usar_suite/check.py
.venv/bin/python -B -u tests/usar_suite/check_interrupt.py
```

check.py 新建独立短测目录，五组并行各 6 个 worker，训练 150 秒采样两轮，中途退出后恢复，验证和评测各 450 秒，再检查模型、优化器、采样状态、指标、种子和轨迹。check_interrupt.py 在 CPU 上对 E3 第 2 轮验证发送 SIGINT，再验证恢复与去重。需要单轮完整长度测试可分别执行 `run.py train --mode fullcheck` 和 `run.py evaluate --mode fullcheck`，训练、验证、评测均为 3600 秒，验证评测各一个交通种子。短测只能验证功能和资源，不代表算法性能。
