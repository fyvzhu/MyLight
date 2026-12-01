# Actor-only phase-aware ISR prediction

目标是改善实际交通控制，而不是只降低辅助损失。所有实现和输出都在本目录；正式代码、根配置和正在运行的训练不变。

## 三组比较

| 名称 | 原 PPO / VAE KL / Critic | 新增目标 |
|---|---|---|
| baseline | 全部保留 | 无；作为同条件基线 |
| isr_one_step | 全部保留 | Actor ISR 的实际执行相位 μ → 下一时刻实际执行相位的 EMA 表征 |
| isr_td | 全部保留 | 上述空间中的归一化 successor 目标，辅助折扣 0.5 |

新目标不是完整 DreamerV3 或 TD-JEPA。第一步先保留原 KL 强度，验证 ISR 预测是否值得引入；
KL 分位数诊断为之后独立验证 Free Nats 提供依据。这轮没有新增动态先验、KL balancing、风险 Actor 或奖励变更。
ISR 维度保留 20。辅助分支使用 μ，决策仍使用原随机 z。辅助梯度绕开与 UTR 共用的输入 LayerNorm，
只直接进入 Actor 的 linear_vae / linear_mean；不进入 Critic、UTR、logvar 或 EMA 目标网络。
主任务仍按原代码更新全部原有参数。

下一时刻目标使用同一真实轨迹的下一动作，因此是行为策略条件的状态动作表征。
不能把未来动作当作当前决策输入。每个 Worker 保留完整 GRU 序列；相邻状态逐项验证，丢弃无法配对的尾部。
真实训练为 Grid 5×5、6 Workers、3600 秒、6 PPO epochs。DisPPO、AES、旧 advanced_vae 和自适应裁剪关闭。

辅助权重只在第一个真实训练批次初始 epoch，以相同 ISR 参数上的梯度范数校准到主任务的 5%，
限定在 [1e-8, 1]，之后固定；范围截断和实际比例都记录。5% 是初筛设定，并非已知最优值。
EMA 在完整 PPO 更新后更新一次。记录 PPO/VAE/contrastive 的 ISR 梯度、辅助梯度比及夹角，
以及 KL P10/P25/P50/P90、μ 变化、有效秩。原 KL 的数值与梯度等价性单独测试，不改变本轮损失。

## 短检查

```bash
.venv/bin/python -B -u tests/isr_prediction/check.py --runtime --gpu
```

包括 native 基线逐参数/Adam/RNG 等价性、相位与时序索引、梯度边界、目标无梯度、完整更新恢复，
以及三组真实 SUMO/Ray 的两轮缩小规模检查和评测/表征流水线。缩小规模仅验证代码，不作为性能证据。
CUDA 检查使用完整 239 时间步 × 25 路口的合成序列。本次已运行结果在 results/checks_final/checks.json；
上述命令重新运行时默认写入 results/checks/checks.json。
不安装任何新依赖。

## 手动训练：先 300 轮

在 Unicorn-main 根目录运行：

```bash
.venv/bin/python -B -u tests/isr_prediction/run.py --until 300 --seeds 0
```

一个命令依次完成三组、开发集评测、共用轨迹的冻结编码器测试和汇总。
默认串行，便于与其他终端的正式训练共存。终端输出采样、PPO、验证、评测进度，静默期间每 30 秒报告存活状态。
本命令会训练，耗时较长，交由用户运行。

首次启动冻结正式源码、配置和本套测试版本；之后修改根 config.yaml 不影响此实验。
保留当前 best_model 的 ATT 机制、策略种子、验证时长和交通种子列表；各组验证频率统一 50。
首次冻结的 protocol.json 是实际参数依据，后续拒绝混入改动过的实验实现。
原评测种子、开发种子、表征诊断种子和最终保留种子均从训练交通种子池排除。

### 中断恢复 / 阶段续训

中断后再次运行原命令即可自动恢复（也接受 `--resume`）：

```bash
.venv/bin/python -B -u tests/isr_prediction/run.py --resume --until 300 --seeds 0
```

每 50 轮原子保存，成功保存后覆盖旧的常规恢复点。恢复模型、两套原 Adam、辅助 Adam、EMA、固定辅助权重、
训练/Worker 随机状态、筛选历史和训练进度。可能需要重做最近完整恢复点之后约 50 轮以内的工作。
另保留 300/600/1000/1500 轮里程碑；阶段末保存 final 和 best_att，避免后续覆盖。
训练上限始终冻结为 2500，所以分阶段续训不会改变训练合同和学习率设置。
网络断线而终端进程仍在运行时，无需另外启动恢复进程。

查看 300 轮报告后，若决定继续，例如保留 TD 候选：

```bash
.venv/bin/python -B -u tests/isr_prediction/run.py --until 600 --seeds 0 --methods baseline isr_td
```

同理可续至 1000、1500、2500。不能提前承诺哪组最好；无收益时会输出 no_supported_improved_candidate。
不同独立训练种子须建新 study，例如 `--study tests/isr_prediction/results/isr_seed1 --seeds 1`。

## 怎样定位有价值的改进

1. 原生验证历史同时比较同预算 best ATT、最近三次 ATT、ATT 曲线面积，而不是挑一轮最好数值。
2. 开发交通种子 64001–64005，每个用策略种子 21/121/221，并在每局开始重新设策略种子。
   比较同一交通/策略组合的 ATT、AWT、AQL、完成数和到达流率，排查均值改善但个别场景严重退化。
   这个明确配对的协议不同于旧正式评测连续 10 局的 RNG 协议，不能直接混用其 aggregate。
3. 用同预算基线采集 64021 / 64022 两段真实轨迹，各编码器读取完全相同的数据；
   用第一整段拟合 ridge，第二整段测试 15 秒 / 60 秒后的排队检测器代理与占有率。
   同时报告相位+拓扑控制、原观测控制，以及去除路口/相位均值后的变化量，避免把相位或拓扑捷径当作动态能力。
   标签是按 movement 汇总的归一化 stopped/occupancy 代理，不声称等于唯一车辆数或 AQL。
4. 辅助损失下降、表征探针改善和交通收益分别报告；只有实际交通改善才支持继续。
   梯度长期反向/过大、表征坍塌或探针输给相位控制，都帮助决定下一步应改权重、目标还是停止该方向。

报告：`results/isr_grid5x5_v1/reports/stage_300/report.md` 与 report.json。
候选续训门槛预设为开发 ATT 改善 ≥1%、完成数下降 ≤1%、最差交通种子平均 ATT 退步 ≤10%。
这些只是探索性筛选标准，不是显著性结论，也不保证最终收益。
最终保留种子 74001–74010 不参与当前排名。
300/600 轮只能说明对应预算的结果；毕业论文结论还需要保留候选的足够训练预算、至少三个独立训练种子及未参与开发的最终测试。
