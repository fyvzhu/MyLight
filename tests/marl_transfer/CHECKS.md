# 本机检查记录

日期：2026-12-04。工作目录：Unicorn-main。正式源码未修改，A–F进程未被停止或控制。
本轮没有训练新的Unicorn，也没有启动六组正式300/1500轮实验。

## 已执行

1. `check.py --sumo --output tests/marl_transfer/results/verification_final`
   - 39个本框架测试通过，包括原生50秒SUMO相位时序检查及实际CUDA→CPU采样状态迁移。
   - 六组均完成CPU真实SUMO采样、学习、验证、保存、恢复和独立评测。
   - 小配置为25路口、隐藏层16、两Worker、每episode600秒。
   - 六组分段1+1轮与连续2轮的在线/目标参数、优化器、私有随机数、主随机数、
     Worker交通种子状态、Replay轨迹和计数逐项一致。
   - 各自最佳端点评测及Markdown/JSON报告正常生成。
   - 证据：`results/verification_final/checks.json`与该目录下各命令完整日志。

2. `check_interrupt.py --output tests/marl_transfer/results/interrupt_verified`
   - 仅向该脚本自己创建的launcher PID发送SIGINT；返回130。
   - 本轮完成后提交，重复运行从提交边界恢复，没有从0开始。
   - 恢复后模型、优化器、RNG和交互计数与连续运行一致。
   - 证据：该目录`checks.json`及`interrupt.log`、`resumed.log`、`continuous.log`。

3. `check_capacity.py --device cuda`
   - A80080GB，N=25、Movement=12、H=64。
   - 同步组T=240、两完整轨迹；ACAC T=720、六轨迹、四PPO epoch。
   - 六个方案均完成一次合成数据学习更新，损失/梯度有限，无OOM。
   - PyTorch峰值allocated：DDFG约155MiB，S2Q约931MiB，DMCG约309MiB，
     ACAC约332MiB，TRAMA约209MiB。
   - SPECTra在补全Set Attention超网络后单独重测，约337MiB。
   - 证据：`results/capacity_cuda.json`、`results/capacity_spectra_set_attention_cuda.json`。
   - 这些数值不含CUDA驱动上下文等全部进程显存，也不是多进程并发或长训显存保证。

   另在`results/cuda_pipeline_verified`完成六组真实CPU Worker采样→CUDA学习→
   CUDA验证→保存的完整短程流程（每组1轮、两Worker、600秒、H16），全部退出0。
   ACAC也通过实际CPU采样logp与GPU更新初始ratio一致性检查。

4. A–F基线交通种子复核
   - 读取原Unicorn `training.jsonl`，按其`worker_order`还原身份。
   - 新框架前两轮Worker0/1种子分别为98539/89256和5241/32832，与基线记录一致。
   - 分离策略采样流后，不因各算法随机动作消耗不同而改变下一轮交通种子。
   - 分析器在实际结果中进一步核对全部已记录训练种子、Worker episode与SUMO秒数。

5. 防止比较污染
   - 测试确认基线之后更好的检查点不会进入早期预算比较。
   - 验证/评测种子或时长不匹配时不生成有效优势结论。
   - Smoke输出明确标为不适合交通性能比较。
   - 归档源码、协议、恢复设备/超参数与同一方案并发锁均有检查。
   - 额外的任意阶段端点验证会改变选模机会，分析器会阻止将其作为公平best-model比较。

独立只读代码复核未发现Critical/Important问题；已补足Replay容量/长度/插入计数核对。
分段1+1会多一次端点验证，允许选模历史/最佳点不同，未宣称整个检查点每个字段都一致。

## 范围和限制

2026-12-04验证协议修订：`results/aligned_protocol_check_v2/checks.json`记录六组
真实SUMO短程检查，分段1+1与连续2的Learner、优化器、Replay、随机状态、选模历史及
best状态完全一致；完成各算法自己的最终评测。新ACAC验证/评测使用固定随机流的
Categorical策略，不再使用旧的贪心评测。旧版`check_v3`检查点另行补评验证通过，
输出位于其`evaluation_aligned/`，没有覆盖旧指标或模型。
本文件前文关于“额外终点允许选模历史不同”的描述仅对应旧版本，已由此修订替代。

- 六Worker正式3600秒、多轮Replay饱和和长期学习稳定性尚未通过300轮实测。
  完整尺寸合成更新与短程真实SUMO检查分别覆盖容量和集成，不能合并宣称长期效果通过。
- 未把本次600秒ATT当作方案筛选结果，也未宣称任何方案优于Unicorn。
- 当前只审计Grid5×5/libsumo1.16.0。跨路网、可变路口混合Replay没有验证。
- 现有Gym会打印版本维护提示；CUDA循环网络曾打印连续权重性能提示，检查未因此失败。
- 这里只声明本框架测试结果；没有运行可能启动其他实验的全仓库历史测试。
