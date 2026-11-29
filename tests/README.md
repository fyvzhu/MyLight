# Tests

DisPPO 统一研究入口：`.venv/bin/python -B -u tests/disppo_suite/run.py`。
自动执行已有模型重复评测、退化诊断、各组 400 轮训练及候选推荐；每 50 轮轮换一个完整恢复点，
重复执行同一命令可恢复。说明见 [disppo_suite/README.md](disppo_suite/README.md)。
旧 DisPPO 测试与结果保留，不需要再手动串联旧入口。

正式联合机制实现位于项目根目录 advanced_vae.py，正式代码不依赖 tests。

- `python -B tests/test_advanced_vae_integration.py`：开关、修改前基线、全部裁剪/DisPPO及联合输入形状、配置和状态检查。
- `python -B tests/check_advanced_vae_runtime.py`：无 tests 的源码副本中验证真实采样、恢复、评测、组合和多路网。
- `advanced_vae_checks/unit.log`、`runtime.json`：本次验证证据；自检模型不保留。
- `research_reports/jepa_200/`：保留四组200轮的指标、图像、诊断和压缩原始评测CSV。旧实验模型、源码快照和独立测试训练器已清理，见 advanced_vae_checks/cleanup.json。

其余根目录回归测试保留。使用项目已有 .venv/bin/python，无需安装新包。

ATT 选模检查（正式代码不依赖这些文件）：

- `python -B tests/check_att_selection_runtime.py`：隔离源码副本中进行少量真实更新，检查六 Worker、选模权重、恢复、评测、多路网及全部模块组合；包含明确标注的排名/空行程故障注入。
- `att_selection_checks/unit.log`、`runtime.json`：新规则的检查记录。临时模型自动删除，不用于算法性能比较。
- 旧 Queue Length / MaxPressure 选模配置和续训兼容检查已撤除。历史研究指标仍保留，但不作为新规则的测试结果。
