# 本轮检查记录

本轮仅运行正确性检查，没有启动正式300轮。正式代码与旧框架未修改。

|检查|结果与范围|
|---|---|
|专用单元测试|`unittest discover -s tests/traffic_suite -p 'test_*.py'`；真实SUMO重放为单独的opt-in测试|
|全部方法采样/PPO/验证/保存|Unicorn、A–F、f_uniform均完成真实SUMO、CPU、2个Worker、150秒、2轮短测|
|原生等价|冻结的原Runner/PPO与加诊断版本：采样buffer、损失、权重、优化器逐项精确一致|
|断点一致|全部8组先1轮再恢复到2轮，与连续2轮的模型、优化器、根/Worker RNG、课程状态精确一致|
|真实Ray|A、E、F的真实Ray短测与本地隔离传输结果一致|
|CUDA|A/C/D/E通过真实Ray采样、CUDA更新、验证和提交的短测|
|真实中断|只对本轮自己的A检查进程发送SIGINT；原命令恢复成功，退出码130，最终提交2轮|
|冻结推理|8组均通过额外600秒验证，产生完成车辆及有限正ATT；未修改选模结果|
|E参考重放|285→315秒、1800→1860秒真实参考状态/成本核验；跨车流边界、重复查询、后续新episode均检查|
|E随机状态表示|短计数/完整MT状态转换与C++ `std::mt19937(17).discard(31)`完全相同；处理跨轮累计计数|
|A正式张量尺寸|6 Workers×25路口、719时间步、15候选，CUDA单个PPO epoch；峰值分配33.93GiB，保留40.58GiB；没有保存模型更新|
|报告/评测入口|短程报告、独立final评测和教师查询Worker归属检查通过|

主要证据均在本目录被忽略的`results/`下：

- `checks_v2/checks.json`及`checks_v2/native_equivalence/checks.json`
- `interrupt_check/interrupt_checks.json`
- `inference_600/checks.json`
- `cuda_check/`、`cuda_verified/`、`final_e_check/`
- `teacher_replay_*/checks.json`、`rng_serialization/checks.json`
- `full_shape_a.json`

这些短测不能证明任何候选优于Unicorn。150秒短验证可能没有完成车辆，不产生best_model；
额外600秒检查用于确认有效指标与推理路径，不能解释为正式方案排名。
A的资源检查使用重复真实帧形成正式张量尺寸，只验证运算与显存，不代表真实车流学习结果。

额外运行了仓库既有的顶层回归：91项，5失败、10错误、1跳过（829.807秒），**未全通过**。
实际输出涉及AES参考文件缺失、历史DisPPO夹具/检查点缺失、旧AST预期、关闭ild输出后的文件预期、
标量/量化头模型不匹配等。本轮未修改这些旧测试或正式实现来掩盖失败。
摘要见`results/project_regression/summary.json`；测试生成的原有已跟踪验证日志已恢复原内容。
