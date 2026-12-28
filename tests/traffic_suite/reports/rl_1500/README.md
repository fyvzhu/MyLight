# Grid 5×5 九组强化学习方案正式评测

在 1500 轮预算内，各方案按验证集平均 ATT 选择最佳模型。表中每项均为 10 个正式评测交通种子的等权平均值。点击方案名可查看原始指标与逐种子结果。

| 方案 | ATT（秒）↓ | ATT 相对基线 | AWT（秒）↓ | AQL（辆/路口）↓ | 平均完成车辆数 ↑ |
|---|---:|---:|---:|---:|---:|
| [Unicorn 基线](raw/unicorn/evaluation_metrics.json) | 366.93 | — | 179.99 | 9.22 | 3670.9 |
| [B · 上游传播历史](raw/b/evaluation_metrics.json) | 368.17 | +0.34% | 179.27 | 9.41 | 3631.8 |
| [B 改进版 · 有效放行](raw/b_service/evaluation_metrics.json) | 444.57 | +21.16% | 239.22 | 13.05 | 3446.0 |
| [ACAC](raw/acac/evaluation_metrics.json) | 575.98 | +56.97% | 375.02 | 24.74 | 2972.1 |
| [S2Q](raw/s2q/evaluation_metrics.json) | 594.55 | +62.03% | 430.84 | 25.79 | 1229.3 |
| [DMCG](raw/dmcg/evaluation_metrics.json) | 617.83 | +68.38% | 369.60 | 26.19 | 2924.6 |
| [DDFG](raw/ddfg/evaluation_metrics.json) | 632.55 | +72.39% | 409.52 | 21.04 | 2016.7 |
| [SPECTra](raw/spectra/evaluation_metrics.json) | 638.43 | +73.99% | 378.15 | 32.05 | 2190.8 |
| [TRAMA](raw/trama/evaluation_metrics.json) | 814.40 | +121.95% | 626.31 | 20.96 | 282.8 |

交通种子从 1000 到 1900，间隔 100，策略种子为 21，每次仿真 3600 秒。相对变化为（方案 ATT ÷ Unicorn ATT − 1）× 100%，正值表示耗时增加。ATT 和 AWT 仅统计已完成行程，解读时需同时查看完成车辆数。

[逐种子明细](per_seed.csv) 含 90 行结果，ATT_delta_vs_unicorn 为相同交通种子的 ATT 秒数差。[原始文件清单](manifest.json) 记录来源和 SHA256。Unicorn 和原版 B 来自[既有评测报告](../unicorn_abc_1500/comparison.md)。有效放行版 B 在原生评测文件中沿用 Unicorn 名称，按实验目录和评测身份记录区分。其交通诊断的种子以文件名和评测身份记录为准。

ACAC 和 TRAMA 仅存 1500 轮预算下的最佳模型评测结果，无法核实入选轮次。不同方案的控制周期和学习机制不同，本表比较整体方案。历史实验使用的训练设置以当时的实验记录为准。
