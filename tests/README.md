# Tests

DisPPO 统一研究入口：`.venv/bin/python -B -u tests/disppo_suite/run.py`。
自动执行已有模型重复评测、退化诊断、各组 400 轮训练及候选推荐；每 50 轮轮换一个完整恢复点，
重复执行同一命令可恢复。说明见 [disppo_suite/README.md](disppo_suite/README.md)。
旧 DisPPO 测试与结果保留，不需要再手动串联旧入口。

正式联合机制实现位于项目根目录 advanced_vae.py，正式代码不依赖 tests。

- `python -B tests/test_advanced_vae_integration.py`：开关、修改前基线、全部裁剪/DisPPO及联合输入形状、配置和状态检查。
- `python -B tests/check_advanced_vae_runtime.py`：无 tests 的源码副本中验证真实采样、恢复、评测、组合和多路网。
- DreamerV3+TD-JEPA、AES、KL2Clip 的指定旧输出已于2026-12-07清理；代码保留，清单见 `cleanup_records/2026-12-07-old-output-cleanup.json`。

其余根目录回归测试保留。使用项目已有 .venv/bin/python，无需安装新包。

ATT 选模检查（正式代码不依赖这些文件）：

- `python -B tests/check_att_selection_runtime.py`：隔离源码副本中进行少量真实更新，检查六 Worker、选模权重、恢复、评测、多路网及全部模块组合；包含明确标注的排名/空行程故障注入。
- `att_selection_checks/unit.log`、`runtime.json`：新规则的检查记录。临时模型自动删除，不用于算法性能比较。
- 旧 Queue Length / MaxPressure 选模配置和续训兼容检查已撤除。历史研究指标仍保留，但不作为新规则的测试结果。

## 新测试方案入口（代码随仓库发布）

| 方案 | 框架及说明 |
|---|---|
| Unicorn、A–F、原B | [traffic_suite/README.md](traffic_suite/README.md) |
| 新增重构B，有效放行 | [b_service_lab/README.md](b_service_lab/README.md) |
| DDFG、SPECTra、S2Q、DMCG、ACAC、TRAMA | [marl_transfer/README.md](marl_transfer/README.md) |
| Sable、MAICC、MOSDT、CGRPA、DoF、MAGPIE | [llm_marl_lab/README.md](llm_marl_lab/README.md) |
| Unicorn+MPA | [mpa_lab/README.md](mpa_lab/README.md) |

下载与依赖说明见 [DISTRIBUTION.md](DISTRIBUTION.md)。包含框架实现、辅助模块、
测试、训练/恢复/评测命令；新方案不需要重新训练已有Unicorn才能创建实验。
除已单独发布的Unicorn/A/B/C四个best_att模型外，其他训练模型、轨迹及大型仿真输出不随代码发布；不包含完整恢复训练状态。

Unicorn与A–C的1500轮轻量对比结果已单独发布：
[对比分析报告](traffic_suite/reports/unicorn_abc_1500/comparison.md)、
[最终逐种子CSV](traffic_suite/reports/unicorn_abc_1500/per_seed.csv)。

四组已评测最佳模型已提供：[模型加载与评测说明](traffic_suite/reports/unicorn_abc_1500/MODELS.md)。
