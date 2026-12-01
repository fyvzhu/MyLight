# ISR prediction screening

Budget per arm: 2 PPO updates. Smoke: True.

| Method | Training seed | Best validation ATT | Best update | Last 3 validation ATT | Dev ATT | Dev completed |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 313.841 | 1 | 315.281 | 264.857 | 56.000 |
| isr_one_step | 0 | 313.841 | 1 | 315.281 | 264.857 | 56.000 |
| isr_td | 0 | 313.841 | 1 | 315.281 | 264.857 | 56.000 |

Recommendation: **no_supported_improved_candidate**.

Fixed exploratory gates: ATT improves at least 1%; completed vehicles decline at most 1%; no traffic-seed mean ATT regresses more than 10%. These are continuation criteria, not statistical significance.

Read report.json for paired traffic/policy results, gradient ratios/cosines, KL percentiles, whole-episode frozen-encoder probes and phase/topology controls. Check loss/gradient interference and representation shortcuts before extending a candidate.

A benefit at this budget does not establish a benefit after 2500 updates. Final holdout seeds are not used for ranking. Multiple independent training seeds are required for a thesis-level claim.

## 配对交通结果

| Method | Seed | ATT gain | Completed change | Paired wins |
|---|---:|---:|---:|---:|
| isr_one_step | 0 | 0.000% | 0.000% | 0/1 |
| isr_td | 0 | 0.000% | 0.000% | 0/1 |

## 表征与梯度诊断

| Method | Seed | 15s stopped RMSE | 60s stopped RMSE | 15s occupancy RMSE | 60s occupancy RMSE | Max aux/base grad |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.064 | 0.076 | 0.064 | 0.074 | N/A |
| isr_one_step | 0 | 0.064 | 0.075 | 0.064 | 0.074 | 0.103 |
| isr_td | 0 | 0.064 | 0.075 | 0.064 | 0.074 | 0.099 |

探针的 stopped / occupancy 是归一化 movement 检测器代理，不等于 AQL；比较时须同时查看 report.json 中的 phase_topology_only 和 raw_observation_phase_topology 控制。

### isr_one_step, seed 0

- 超过一半已诊断更新的辅助与主任务 ISR 梯度方向相反；这是干扰线索，尚不是性能退化的因果证明。
- 共用轨迹探针未显示超过基线 1% 的预测改善；可检查预测目标和梯度尺度，而非仅延长训练。

### isr_td, seed 0

- 超过一半已诊断更新的辅助与主任务 ISR 梯度方向相反；这是干扰线索，尚不是性能退化的因果证明。
- 共用轨迹探针未显示超过基线 1% 的预测改善；可检查预测目标和梯度尺度，而非仅延长训练。

