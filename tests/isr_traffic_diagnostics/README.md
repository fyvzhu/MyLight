# ISR 交通诊断与隔离训练初筛

本目录扩展 `tests/isr_prediction/`，不修改正式代码、根配置或旧实验。
先诊断原方案，再提供手动运行的 2×2 训练初筛。所有新输出都在本目录的 `results/`。
不需要安装依赖；使用项目已有 `.venv/bin/python`。

本次已经完成的记录：

- `results/checks_verified/checks.json`：CPU/GPU 和真实四组两轮烟雾检查全部通过，约 207 秒。
- `results/checks_verified/full_batch.json`：额外完成实际配置规模的合成 CUDA 检查，
  239 时间步 ×25 路口 ×6 Workers，共 35850 个向量；combined 完整六 epoch 更新通过，
  辅助/PPO 梯度比最大 0.05。该检查不代表交通性能。
- `results/diagnostics/report.md`、`report.json`：六个旧 checkpoint 的冻结轨迹诊断，约 69 秒。
- `results/gradients/report.md`、`report.json`：三组 × 两个预留交通种子，共六段真实 3600 秒轨迹，
  约 78 秒，无模型更新。Markdown 中同组两行依次为 64021、64022，JSON 包含明确种子字段。

现有诊断提示 μ 的状态相关信息和策略影响较弱，旧 TD 辅助梯度在两条新采集轨迹上约为 PPO 的
2.67–3.11 倍。高占有率事件在原共用探针数据中无正样本，不能验证事件预测能力。
这些结果支持继续进行隔离消融，不证明新四组方案已经优于基线。长训练尚未执行。

## 已有实验的短诊断

在 **Unicorn-main 根目录**执行：

```bash
.venv/bin/python -B -u tests/isr_traffic_diagnostics/diagnose.py
.venv/bin/python -B -u tests/isr_traffic_diagnostics/gradients.py
```

- `diagnose.py`：默认读取旧研究 `tests/isr_prediction/results/isr_grid5x5_v1` 的
  300 轮、训练种子 0 的三组 `final.pkl` 和 `best_att.pkl`，共六个 checkpoint。
  验证冻结源码/旧测试实现以及共用轨迹和采集模型的哈希。
  使用已有两段 3600 秒轨迹，不重跑仿真、不更新模型。
- 检查 μ/σ、KL、有效秩；在相同状态和随机数下测试原策略、使用 μ、ISR 置零、
  仅移除 μ 但保留原 σϵ 四种模式。钩子退出后移除，CPU/CUDA RNG 均恢复。
  **这些是冻结状态的敏感性，不是闭环收益，也不是重新训练的消融。**
- 每个 movement 分别预测 15/30/60 秒后的归一化停止数、移动数、占有率六个交通通道。
  排除信号位和静态出口标记。拟合未来变化量，评估时加回当前值；persistence 对照的变化量为零。
  输入比较：ISR、相位+拓扑、原观测、原观测+ISR；最后一项用于评估增量信息。
  第一个完整交通 episode 拟合 ridge，第二个完整 episode 测试；标准化只用训练 episode。
  固定 ridge alpha=1，不使用测试标签调参。输出总通道和逐 movement RMSE/MAE/R²。
- 下游事件是“未来出口检测器占有率 ≥0.8”的代理，报告类别数量、Brier 和 ROC AUC。
  缺少任一类别时标注 `insufficient_event_classes`，AUC 为 null，**不能将 Brier=0 视为有效事件预测**。
- movement 可能重复对应同一 lane，这些通道不是唯一车辆数、AQL、真实到达量/放行量或确认的溢出事件。
  本测试不声称得到了未执行相位的反事实真值或动作优劣排序。
- `gradients.py`：对三组 final 模型各采集一段真实 3600 秒固定策略轨迹。
  直接截取原 PPO 第一 epoch 的实际损失，在 Actor backward 之前退出，**不更新 Adam**。
  分离 PPO、熵、重构、KL、对比和旧辅助项，记录 μ 路径梯度范数/夹角，另报 logvar 范数。
  μ 路径指 `linear_vae + linear_mean`，与辅助梯度作用范围一致。
  单 Worker 的 KL 求和样本数与旧六 Worker 校准不同，报告明确记录，不混用绝对数值。
  只使用旧实验预留的表征种子，不使用最终测试种子。

输出：

```text
results/diagnostics/report.md
results/diagnostics/report.json
results/gradients/report.md
results/gradients/report.json
```

增加第二个真实诊断轨迹：

```bash
.venv/bin/python -B -u tests/isr_traffic_diagnostics/gradients.py --traffic-seeds 64021 64022
```

可用 `--previous-study`、`--until`、`--seed` 指定已有旧研究与预算；需要对应的阶段导出、
训练恢复点和共用轨迹。缺少数据会明确报错，不会静默拿别的模型或轨迹替代。
诊断默认重算并覆盖本目录的同名报告；旧实验保持只读。

## 正确性与短运行检查

```bash
.venv/bin/python -B -u tests/isr_traffic_diagnostics/check.py --gpu --runtime --output tests/isr_traffic_diagnostics/results/checks_new
```

包含 CPU/GPU 原生基线参数、Adam 和 RNG 等价；Free Nats=0 时 KL 数值/梯度等价；
阈值以下 KL 梯度关闭；实际交通目标的索引；非法相位/断裂序列拒绝；辅助梯度不进入 Critic、
UTR/共享 LayerNorm 或 logvar；EMA 无梯度；每 epoch 辅助/PPO 梯度比上限；
四组完整六 epoch 更新与精确恢复；策略干预的 RNG 和钩子清理；事件无正类的处理。

`--runtime` 对四组各运行两次缩小规模的真实 SUMO/Ray 更新，并检查阶段续跑、
逐组首次采样配对、checkpoint、真实验证、开发评测、共用轨迹探针、重复启动不额外训练。
烟雾训练 episode 120 秒、验证/评测 600 秒、1 Worker，**只验证正确性，不输出有效性能候选**。
检查也验证正式源码、配置和地图哈希不变。
独立 Ray 实例不会连接其他终端的训练；没有使用 `ray stop` 等全局清理。
如同名检查目录已有冻结的旧测试版本，代码改动后请使用新的 `--output`。

## 手动长训练：四组，各 300 轮

```bash
.venv/bin/python -B -u tests/isr_traffic_diagnostics/run.py --until 300 --seeds 0
```

| 组别 | Actor KL | Actor ISR 辅助目标 |
|---|---|---|
| baseline | 原始求和 | 无新增目标 |
| free_nats | 每个完整 20 维向量 Free Nats=0.1，保留求和 | 无新增目标 |
| traffic_td | 原始求和 | 折扣未来交通通道预测 |
| combined | 上述 Free Nats | 上述交通 TD |

这是 **Actor-only** 的探索性 2×2 初筛，Critic 的 KL/价值函数和其他训练目标完全保留。
本轮不改变原观测、奖励、动作、相位执行、UTR、ISR 维度或对比目标。
不是完整 DreamerV3/TD-JEPA，也没有 CROSS 的聚类、专家或路由。

交通 TD 预测器读取当前执行相位的 μ 和相位向量，输出每个 movement 的六个交通通道：

```text
F(mu_t, phase_t) -> (1-gamma)*phi(o_(t+1))
                    + gamma*EMA_F(EMA_mu(o_(t+1), a_(t+1)), phase_(t+1))
phi = V1 channels [1:7], gamma = 0.5
```

真实交通量为目标提供可解释的监督，替代旧方案任意潜在空间中的下一时刻目标。
其含义是归一化折扣后续交通特征，不是精确 30 秒状态，也不是多步反事实世界模型。
下一动作仅用于行为策略目标自举，决策从不读取未来动作。无终止跨界自举，只使用连续配对片段。
只有实际执行相位得到监督；未执行相位不存在复制出的伪真值。
辅助梯度只直接进入 Actor 的 `linear_vae/linear_mean`；目标编码器和预测器在完整 PPO 更新后 EMA 一次。
策略保持使用原随机 z，不引入推理侧新结构；预测器仅用于训练和恢复。

原 KL 的 `sum` 保持不变，避免将其改成 `mean` 导致数万倍强度变化。
Free Nats=0.1 为每个完整向量阈值，并非每维；只改变阈值以下的梯度。
这个阈值是预先固定的探索设定，不是已知最优值。

辅助系数首批校准到 **PPO 项 μ 路径梯度**的 5%，此后保留初始系数作为上限，
且**每个 epoch**按当前 PPO 梯度再次限制到 5%。可降到零，不用下限突破梯度预算。
这是裁剪前的梯度范数限制，不保证 Adam 参数变化比例或性能。
日志记录每轮所有 epoch 中的最大比例；不沿用旧方案只对原合成损失首批校准的方式。

### 冻结、续跑与结果

首次冻结正式源码、新测试代码及借用的旧测试工具哈希。根配置中的 DisPPO、AES、advanced_vae、
自适应裁剪在本实验中关闭，固定 Grid5×5、6 Workers、3600 秒、6 PPO epochs。
训练上限始终冻结为 2500 次完整“全部 Worker 采样+PPO 更新”，阶段上限不会改变训练合同。
每 50 轮保存可恢复 checkpoint，保留 300/600/1000/1500 里程碑；恢复 Actor/Critic Adam、
辅助 Adam、EMA、初始系数、主/Worker 随机状态和选模历史。阶段保存 final 和 best_att。
断线后如果原进程仍在工作，不要另启；同一 study 的重复运行有文件锁保护。

中断后重复相同命令，或显式添加 `--resume`：

```bash
.venv/bin/python -B -u tests/isr_traffic_diagnostics/run.py --resume --until 300 --seeds 0
```

查看结果后，才决定是否继续；例如保留 combined：

```bash
.venv/bin/python -B -u tests/isr_traffic_diagnostics/run.py --until 600 --seeds 0 --methods baseline combined
```

开发评测使用 64001–64005 × 策略种子 21/121/221，逐 episode 重设策略随机数；
选模保留根配置冻结时的验证设置，各组统一每 50 轮验证，按最低验证 ATT 选 best。
用同预算基线采集 64021/64022 的共用表征轨迹；原测试和最终 74001–74010 种子均从训练池排除。
阶段末自动完成开发评测、表征诊断和汇总。最终保留种子不参与排名。

```text
results/pilot_grid5x5_v1/reports/stage_300/report.md
results/pilot_grid5x5_v1/reports/stage_300/report.json
results/pilot_grid5x5_v1/cases/<arm>_seed_0/mechanism.jsonl
results/pilot_grid5x5_v1/cases/<arm>_seed_0/stages/300/traffic.json
results/pilot_grid5x5_v1/cases/<arm>_seed_0/stages/300/representation.json
```

请提供 `report.md`、`report.json` 和四组 `mechanism.jsonl` 供后续分析。
初筛门槛固定为开发 ATT 改善 ≥1%、完成车辆数下降 ≤1%、最差交通种子平均 ATT 退步 ≤10%。
这些是探索性续训标准，不是统计显著性；没有收益会明确输出 `no_supported_improved_candidate`。
`--skip-probes` 仅训练，报告会明确缺少评测，不会强行推荐候选。
多个独立训练种子请指定新 study，例如：

```bash
.venv/bin/python -B -u tests/isr_traffic_diagnostics/run.py --study tests/isr_traffic_diagnostics/results/pilot_seed1 --until 300 --seeds 1
```

至少三个独立训练种子、足够训练预算、未参与开发的测试和泛化实验，才可支持论文效果结论。
本轮没有声称已经解决真实溢出控制、车辆传播时滞或获得优于 Unicorn 的结果。
