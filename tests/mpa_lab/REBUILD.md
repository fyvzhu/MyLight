# MPA交通聚合重构：traffic_v3

新增实现位于`rebuild/`，沿用本框架的正式Unicorn模型、原生标量PPO、6Workers、ISR/VAE、验证选模、资源锁和完整恢复流程。正式源码不改；已有`screen_v2`使用原冻结核心，仍能校验和续训。新版默认使用显式指定的新study `results/traffic_v3_full/`。

## 本轮四个预先固定的候选

|方法|改变内容|新增参数|
|---|---|---:|
|`readout_attn`|原MPA的Q/K/V和tanh残差；仅取消聚合后直接`+Q`，Q仍参与注意力计算|66700|
|`traffic_pool`|按服务、未服务、接收受限三组固定池化，并加入10维候选相位交通描述量|38932|
|`traffic_attn`|与上述相同的三组/描述量/融合，组内用QK学习权重|75936|
|`traffic_attn_norm`|与traffic_attn相同参数及初始值，改用相对RMS残差约束|75936|

所有新候选从0开始；不把旧MPA检查点剪掉路径后直接视为新算法。四组都没有Query的直接残差路径。原Actor主干仍保留自己的GRU和相位路径，Critic及原生损失不变。

`traffic_pool`没有闲置Q/K，不虚报容量匹配；它比注意力组参数少，因此二者对比不能把全部差异只归因于注意力。`readout_attn`对旧MPA检验去直通；三组交通融合检验结构化信息的作用；最后一对检验残差映射，包括约束形式和尺度，不是严格单独分离“tanh是否饱和”的正交实验。旧模型及其结果作为历史对照保留。

## 交通量定义

以原始Movement的进口停止数/10为q、候选相位编码G=1/g=0.5/红灯=0为s，下游检测器占有率为o。共享进口车道按Movement重复数作反重复加权。

- 服务组先验：s；未服务组：1-s；接收受限组：s×o。组内归一化，空组直接为0，不在全掩码上做softmax。
- 描述量：服务队列、未服务队列、接收受限服务队列、服务方向移动车辆代理、服务方向出口停止车辆、服务方向接收代理、当前信号重合程度、相位变化距离、服务Movement比例、服务方向进口占有率。
- G/g权重是既有相位关系编码，不是精确通行能力比例；共享进口车道信息不是转向专属需求。
- `1-o`是检测区空占比例代理，不包含车距，也可能只覆盖检测区，不能叫作整条路段真实剩余存储。所有这些输入在动作前可得，无未来目标进入策略。
- 真实车道车长+间距计算的剩余空间、入口停止车尾和实际驶出账本继续用于诊断；这些诊断标签不作为新增Actor输入。

三组上下文独立融合，不能把其可视化平均权重当成非线性输出的精确归因。

## 残差约束

前3组沿用`0.25*tanh(u)`。最后一组为：

`delta = 0.1 * stopgrad(RMS(native_phase_feature)) * u / sqrt(1+mean(u^2))`

每个候选相位的残差RMS不超过原特征RMS的10%，不约束单个元素或动作概率。0.1是预先声明的开发设定，未声称最优。分母在0处为1，输出投影只有一处零初始化，避免双重零初始化或除以近0阻断/放大梯度。

## 长训练命令：由用户运行

在Unicorn-main根目录执行；既有300轮Unicorn基线已登记复用，下面只新训练四个候选，共1200次全局更新、240个完整验证episode：

```bash
.venv/bin/python -B -u tests/mpa_lab/run.py --study tests/mpa_lab/results/traffic_v3_full --profile traffic_v3 --methods readout_attn traffic_pool traffic_attn traffic_attn_norm --until 300 --parallel 4
```

`--parallel 1`可顺序运行，也可自选1—4组。每个方案仍为6Workers；同study最多2组同时采样、1组GPU更新和1组验证。资源锁不跨其他测试框架共享。

每50轮用原10个验证种子2000、2100、…、2900，policy seed2026，3600秒，按平均ATT选best。另行评测仍用1000、1100、…、1900和policy seed21。总学习预算保持2500；`--until`只是累计终点。也可以先设100，再用相同命令到300，不从头重训。

完成后汇总：

```bash
.venv/bin/python -B tests/mpa_lab/analyze.py --study tests/mpa_lab/results/traffic_v3_full --until 300
```

`reports/300/report.md`用于浏览；`report.json`包含逐轮机制曲线、逐种子指标、条件统计。尚未完成的候选不参与排名。若只续训保留候选，例如到600：

```bash
.venv/bin/python -B -u tests/mpa_lab/run.py --study tests/mpa_lab/results/traffic_v3_full --methods traffic_pool traffic_attn_norm --until 600 --parallel 2
```

600轮对照需先在原框架续训已有Unicorn到600，再在本study登记对应阶段；详见主README。已有300轮基线不会因新增框架重复训练。

## 保留的训练证据

按用户要求保留所有验证种子的详细输出，不做新增自动清理或稀疏删除：

1. `training.jsonl`：原损失、熵、PPO裁剪、梯度、Worker顺序/种子、交通账本、耗时/内存；每个Actor epoch最多128个确定性样本的同ISR动态清零/置乱、组内固定权重、只留描述量/只留上下文、服务/等待/接收组置零的TV/KL/贪心变化。
2. 同日志记录各模块梯度、实际参数变化、参数量、组上下文/描述量能量、Query直通不存在、tanh饱和与导数、RMS约束利用率。初始零输出时策略敏感性为0是预期；非零残差或注意力不均匀不能代替交通收益。
3. `attention_traces/`和`physical_profiles/`：沿用Worker0第1轮及每25轮的详细记录。`traces/`原生完整经验保持第1轮和每100轮。没有减少任何正式采样或验证步数。
4. 每个验证种子的JSON/NPZ/CSV：原始Movement观测、动作、各干预策略、三组权重及先验质量、10维描述量、实际驶出/teleport/到达、队列/库存、绿灯/黄灯。保存每决策head均值、每12决策全head的float16，这是既有记录精度约定，不删除轨迹。
5. 条件统计除旧分组外，增加真实入口停止车尾、真实车道剩余空间<20%、有队列且有入口停止车尾，并保留样本数及同期后果。不依赖此前无样本的占有率≥0.8分组。条件统计是观察性结果，不是因果收益。
6. `validation_checkpoints/update_XXXXXXXX.pkl`：新增保留每个验证点已提交的完整恢复检查点及哈希，通过硬链接避免与最近检查点/阶段full重复占用。原生最近2个工作检查点轮换机制不变，额外归档保留其数据。复用基线缺失的历史检查点不会被补造。
7. `stages/<轮数>/full.pkl/final.pkl/best_att.pkl`：保持原阶段恢复与权重端点。

先看ATT/AWT/AQL、完成量、入网等待/全需求车辆秒和teleport；再用机制日志判断动态交通是否真正参与、注意力是否超过固定聚合、残差是否过强。单训练种子的300轮仅做开发筛选。若只有参数更新或敏感性增加而交通更差，不保留续训。

## 本次已完成的零更新检查

- `results/rebuild_checks_final/unit_checks.json`：物理描述量守恒/接收单调性、无Query直接旁路、Padding/相位mask、重排对齐、控制非零投影后的动态敏感性与全参数梯度，诊断开关不改变输出/梯度/RNG；最后两组初始参数逐元素相同。
- `results/rebuild_checks_final/checks.json`：5组各2Workers×150秒采样、原生六次Actor/六次Critic反向，禁用全部optimizer.step；600秒正式验证一致，三组导出与实际库存守恒通过。
- `results/rebuild_full_v1/checks.json`：原Unicorn、固定交通池化及RMS注意力各完整3600秒、0更新，初始动作/10个buffer/逐秒账本相同，覆盖拥堵与teleport。
- `results/rebuild_checks_final/cases/traffic_attn_norm/ray_zero_update_checks.json`：独立真实Ray Worker采样通过，10个buffer与本地原生采样逐元素一致；不连接或清理其他Ray运行。

这些检查验证数据通路与接口，不能用随机初始策略或受控投影数值排名候选交通性能。没有执行真实PPO参数更新，也没有声称已验证训练后连续训练与中断续训的数值等价；恢复机制继续复用正式完整状态流程。
