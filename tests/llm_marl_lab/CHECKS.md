# 已完成的检查

本次没有启动正式300轮训练，没有修改正式源码，没有操作用户运行中的终端。

## 当前结果

- `.venv/bin/python -B -m unittest discover -s tests/llm_marl_lab -p 'test_*.py'`
  最后执行：**44项通过**。包含合法相位、时间截断 bootstrap、因果前缀、检索、
  Gaussian重构、扩散/逆动力学、非零梯度、全部优化器恢复、CPU/CUDA状态互转等。
- `results/verification_v2/checks.json`：六种方法完成真实SUMO采样/拟合/验证，
  采用2Workers、600秒、小网络；分段1+2轮与连续3轮的模型、优化器、私有/全局
  随机数、Worker交通随机数及用于选模的验证历史**完全一致**。
- 六种方法的`best`与`final`阶段检查点均已完成独立测试种子评测；分析报告生成成功。
- `results/interrupt_v1/checks.json`：只向检查脚本自己启动的launcher发送SIGINT，
  在第1轮提交后退出；恢复到第4轮，与连续4轮的完整学习状态和选模历史完全一致。
- 一次只读复用已完成的300轮Unicorn，完成8条短轨迹采集，确认可选教师路径可运行；
  采集没有更新该Unicorn的权重。
- 采集写入进程自身的互斥锁补齐后，再完成4条600秒轨迹检查。
- 复用基础设施回归：`tests/marl_transfer` 的39项检查执行结束，1项需要显式SUMO
  标志的旧测试跳过，其余通过；本框架自己的真实SUMO链路另已执行。

## 审阅后修正

- 随机采样状态改为CPU可移植格式，支持CUDA学习器→CPU采样Worker。
- CPU初始化不再意外重置CUDA随机流。
- 训练和评测的实际写入进程持有case锁；Worker的I/O锁和generation防止旧任务
  在新恢复任务中继续写入。采集进程也持有自身写入锁。
- 非50倍数的临时终点只作诊断，不增加正式best_model筛选机会。
- MAICC保留因果Transformer及历史轨迹token前缀，防止未来检索上下文监督过去动作。
- MOSDT等原生适配保留ISR及原有辅助学习；完整记录有意采用的噪声复用、分块计算等差异。

`verification_v1`属于开发中检查：运行期间学习器还在修改，两个study的冻结源码不同，
因此跨study状态比较失败。最终`verification_v2`先检查冻结源码一致，再完成上述恢复检查。

这些检查证明短程执行和恢复链路可用，不证明正式规模300轮的收敛、GPU长训练的逐位
确定性或交通性能优于Unicorn。初版只核验固定Grid5×5协议，未验证跨路网泛化。
