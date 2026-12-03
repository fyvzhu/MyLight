# 本轮MPA实现与检查结论

四组独立框架已搭建，所有新增实现仅在本测试目录。当前确认的是结构与接口正确性，**没有MPA优于Unicorn的实验证据**。

已完成：

1. 原单token注意力改变Query不改变输出，Q/K梯度为0；新增分支能在输出投影非零的受控检查下向Q/K、Movement编码器及关系偏置传递有限非零梯度。
2. 初始输出投影为0，原模型权重与随机状态不受新增初始化影响，Actor概率完全相同；新参数全部进入原Actor优化器，不进入Critic优化器。
3. Padding任意填充（包括NaN）不泄漏，非法相位残差为0，真实零需求Movement保持有效；G/g/红灯映射和可见性正确。重排只证明新增分支的配对对齐，不宣称原主干不变性。
4. 共享进口车道的相同token重复检查通过；它是反重复加权，不是真实转向需求估计。
5. 四组各2条150秒原生采样，全部10个原生buffer、动作和逐秒计数一致。原生六次Actor/六次Critic反向计算损失有限，全部优化器step禁用，参数更新0次。
6. 四组均通过原正式600秒验证接口；初始交通指标完全相同，注意力NPZ与JSON正常保存。
7. 原Unicorn与MPA各完整采样3600秒，覆盖初始随机策略下174次teleport的场景。原生动作、经验和逐秒账本完全一致，权重未变，CUDA未初始化。
8. 完整CPU回放对既有正式基线，观测和动作等输入完全一致；派生logp/GAE/目标有小于1e-6的舍入差。已记录差值，复用护栏只允许此级别浮点误差，动作差异仍直接拒绝。
9. 原训练阶段/资源AST插入点编译检查通过；模型和合成非空Adam状态恢复通过。真实训练后的续训数值对照未执行，不以0更新往返冒充。

本轮没有启动长训练，没有修改正式源码，没有合入正式实现或停止已有终端。已登记已有300轮Unicorn基线，后续只需新增三个候选的300轮筛选。

下一步按同一预算比较：`phase_pool`对Unicorn检验新增分支及池化；`movement_attn`对池化检验选择性交互；`mpa`对普通注意力检验显式关系偏置。只有交通指标及代价同时支持，才保留续训。

证据：[结构检查](results/unit_checks.json)、[采样/反向/验证检查](results/checks_final/checks.json)、[完整3600秒采样](results/full_sampling_v1/checks.json)、[既有基线初始化比较](results/full_sampling_v1/reference_check.json)。训练及恢复命令见[README](README.md)。


## 训练诊断扩充（v2）

新增采集仅位于tests。协议、指标定义和分析预案见[TELEMETRY.md](TELEMETRY.md)。默认新study为`results/screen_v2`，旧v1保留；已有300轮Unicorn基线继续复用，三个MPA候选尚未开始训练。

- [四组采样、六次原生Actor/Critic反向与600秒验证](results/telemetry_checks_v2/checks.json)：全部optimizer.step禁用，0更新；新策略探针和物理记录正常导出。
- [完整3600秒零更新](results/telemetry_full_v1/checks.json)：Unicorn与MPA动作、10个经验buffer及逐秒账本完全相同；覆盖teleport。
- [采集与导出完整性](results/telemetry_integrity.json)：新增逐秒物理采集开启后，与旧版完整回放的10个buffer/动作/seconds仍逐元素一致；库存守恒、动作对齐、策略归一化、有限数值和float16稀疏head导出通过。
- [非零残差探针](results/unit_checks.json)：受控赋值非零投影后，开关诊断的原生返回值、梯度、随机状态完全相同，且探针能检出非零策略变化；该赋值不是训练。
- 原生Actor/Critic、ISR/VAE、PPO损失与best筛选没有改动。新增指标均为分离梯度的观察，0新增optimizer步骤；没有GPU长训练或训练后性能结论。
- `baseline_diagnostics.py --dry-run`已验证检查点、协议及调用计划。完整10种子基线补齐回放尚未启动；未把计划验证称为实际回放通过。
