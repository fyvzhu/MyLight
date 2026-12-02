# 面向交通机理的预测表征重构测试

本目录是 `tests/` 内独立实验框架，调用冻结副本中的正式模型、Runner、PPO、训练及验证流程，不修改正式源码。它借用世界模型的动作后果预测、TD-JEPA的长期预测思想，**不是完整 DreamerV3 或 TD-JEPA 的复现**。

## 为什么重构

先前单步归一化通道预测和冻结预测器的概率混合没有产生可靠交通收益。旧闭环中，20%预测策略混合使开发集 ATT 从约412.57秒升到516—518秒；某些边界等待减少也伴随路网内积压/teleport增加。这说明预测精度或减少入网等待不能单独证明控制收益。

本轮取消冻结预测器替策略改动作的接入；预测器与 PPO 从零共同学习，先分辨价值表征改善、传播历史、长期策略后果、Actor可学习上下文四个因素。不能据此保证优于Unicorn。

|标识|测试假设|相对哪个对照判断|
|---|---|---|
|`unicorn`|原标量PPO基线|全部候选|
|`head_only`|新增记录/预测头本身不改变原学习过程；预测头输入detach，使用独立优化器|`unicorn`|
|`critic_world`|真实流入、放行及后继状态监督能改善Critic的交通表征|`head_only`、`unicorn`|
|`critic_transport`|传播/下游接收历史补充单时刻信息，改善拥堵下预测与价值学习|`critic_world`|
|`critic_successor`|与轨迹行为策略一致的累计交通后果，比单步预测更适合价值学习|`critic_transport`|
|`actor_context`|预测结果经可学习、零初始化的有界特征投影进入Actor，并与PPO共同训练，比仅约束Critic有效|`critic_world`|

Unicorn原Critic已经使用邻居动作，不能把“首次加入邻居动作”当作本轮创新。未引入CROSS的PCC、聚类、路由或MoE，也没有可客观计算的“借鉴百分比”。

## 交通目标与防止误判

每个真实联合行为策略下的15秒控制周期，记录10个目标：原奖励/100、下一时刻进口道车辆数、流入、真实放行、teleport退出、下一时刻排队、下游剩余接收空间、待插入需求、全未完成需求、黄灯时间比例。车辆数/流量按固定进口道容量归一化；不是把全部车辆数当作停止队列。

用车辆ID集合逐秒核验：`下一车辆数 = 当前车辆数 + 流入 - 放行 - teleport退出`。teleport不能算作真实放行。它是进口道集合的进出账本，并非精细转向流模型。历史输入沿用已审计的40维因果传播/接收特征，只进入辅助Critic预测头；未来真实数据只作为训练目标。

`critic_successor` 使用归一化后继特征 `M=(1-gamma)*phi+gamma*E_pi[M_next]`，gamma沿用正式配置0.95；下一行为策略分布来自采样轨迹，目标Critic与目标头用EMA(0.99)更新。对应守恒式也带`1-gamma`，不套用单步守恒公式。它没有TD-JEPA原论文的多任务编码和零样本任务策略，不能借原论文理论保证当前方案有效。

辅助梯度对原Critic/Actor的范数至多为原价值/策略梯度的5%，预测头有独立优化器及裁剪。Actor特征投影初始为0、幅度受限；这不等价于保证动作概率偏移至多某个百分比。

## 正式300轮筛选：用户手动运行

在 **Unicorn-main根目录**执行。先跑四个候选；`--parallel` 默认1，表示顺序执行，设为2—4才会同时启动多个方案。

```bash
.venv/bin/python -B -u tests/traffic_world_rebuild/run.py --methods critic_world critic_transport critic_successor actor_context --until 300
```

本框架支持每次1—4个不同方案。若机器空闲，希望四个候选并发启动：

```bash
.venv/bin/python -B -u tests/traffic_world_rebuild/run.py --methods critic_world critic_transport critic_successor actor_context --until 300 --parallel 4
```

同一study内最多两组同时采样，每组保持6Workers；GPU更新和验证分别串行排队。**资源锁不跨其他测试框架共享**。若其他训练仍在运行，建议先使用默认顺序执行；本程序不管理或停止其他终端进程。

再运行归因对照并登记已有基线：

```bash
.venv/bin/python -B -u tests/traffic_world_rebuild/run.py --methods unicorn head_only --until 300
.venv/bin/python -B tests/traffic_world_rebuild/analyze.py --until 300
```

默认输出`tests/traffic_world_rebuild/results/screen_v1/`。在设备cuda、训练种子0、总预算2500匹配时，默认复用`tests/disppo_lab/results/screen_v2`的冻结正式源码、配置及已有Unicorn基线，不重复训练基线。首批Worker0的原生10个经验buffer会与参考基线逐元素比较；不一致即停止，不能把不匹配的实验当成同一基线。

从原冻结配置继承：6Workers，3600秒采样，每50轮用10个验证交通种子2000、2100、…、2900，策略种子2026，按平均ATT选best。保留原奖励、VAE/KL、熵、PPO裁剪和2500轮学习率进度；`--until 300`是累计阶段终点，**不是把总预算改为300**。参数`--budget`须在新study首次设置，后续不能改。

若不想复用，第一次用新study并加`--no-reference`，再自行训练同study的`unicorn`；不同源码/配置/训练种子/设备下的旧结果不能直接替代对照。

## 继续到600轮

只续训保留方案，名称可自行选择：

```bash
.venv/bin/python -B -u tests/traffic_world_rebuild/run.py --methods critic_successor actor_context --until 600
```

恢复原模型、EMA、原生及新增优化器、根进程和Worker随机状态。每100轮及指定阶段末保留完整检查点；best也有完整恢复点。检查点/source/配置有校验，不能在旧study直接修改算法后继续，新增机制请登记新方法并建新study。

600轮需同预算基线：若复用基线只有300轮，先在**原框架**续训基线，再登记新边界：

```bash
.venv/bin/python -B -u tests/disppo_lab/run.py --study tests/disppo_lab/results/screen_v2 --methods unicorn --until 600
.venv/bin/python -B -u tests/traffic_world_rebuild/run.py --methods unicorn --until 600
.venv/bin/python -B tests/traffic_world_rebuild/analyze.py --until 600
```

## 输出与判断

每方案`cases/<method>/training.jsonl`含原生损失、熵、梯度、裁剪率，以及每Worker的完成量、入网等待、全未完成需求车辆秒、teleport、接收空间、连续等待、切换率。`mechanism`含真实目标样本量、放行/teleport目标均值、预测MSE、守恒误差、辅助梯度比例与夹角，Actor上下文相对范数。训练MSE只作为机制日志，不当作独立预测泛化成绩。

每次正式验证保留逐交通种子指标、交通汇总及压缩轨迹；详细训练轨迹仅Worker0第1轮和每100轮保存，避免全量逐秒数据耗尽磁盘。`stages/300/`保存该边界final、best及完整full检查点。`reports/stage_300/report.md`与`report.json`聚合best及最近验证ATT、AWT、AQL、完成量、等待和teleport，JSON含逐种子结果和最近50轮机制汇总。

先比较四个候选的学习过程与同预算基线，保留ATT改善且完成量、总等待和teleport没有明显退化者；不要只挑某一轮最低ATT。单训练种子300轮是筛选，不能证明论文效果。获胜者再续训600并增加训练种子/独立交通测试。若所有方案都无改善，根据相应对照定位是表征、历史、长期目标还是Actor接入失败，不原样重跑相同方案。

## 已运行短检查的复核命令

```bash
.venv/bin/python -B tests/traffic_world_rebuild/unit_check.py
.venv/bin/python -B tests/traffic_world_rebuild/verify.py --direct tests/traffic_world_rebuild/results/recovery_direct_v2 --native tests/traffic_world_rebuild/results/native_reference_v1 --ray tests/traffic_world_rebuild/results/ray_check_v1
.venv/bin/python -B tests/traffic_world_rebuild/analyze.py --study tests/traffic_world_rebuild/results/check_v3 --until 2
```

`results/check_v3`是CPU、2Workers、150秒采样、2次更新的完整原生PPO短检查，验证600秒；其中两种方法另做2→3续训并与0→3比较。`native_reference_v1`绕过新增PPO插入，使用未改写的原生更新函数，作一致性对照。`ray_check_v1`使用实际Ray独立Worker执行两次更新并验证，与本地检查逐项比较。`results/sampling_v2/sampling_checks.json`是单Worker完整3600秒拥堵采样，零PPO，含teleport账本与后继目标/RNG检查。这些缩短设置仅检查代码，不能用其ATT比较候选优劣。GPU正式300轮尚未由本次工作启动。

早期`check_v1/check_v2/recovery_direct_v1`保留为开发调试记录，不作最终通过证据。CPU本地Worker与根进程共用方法实例，曾在模型构造时清空根进程已恢复的机制系数/计数；已改为只初始化一次，并用`check_v3/recovery_direct_v2`重新检查。

## 论文依据与本轮取舍

- [DreamerV3, Nature 2025](https://doi.org/10.1038/s41586-025-08744-2)：学习动作后果服务价值与策略。这里只取预测辅助学习思路，没有想象轨迹训练和完整RSSM。
- [TD-JEPA, 2025预印本](https://arxiv.org/abs/2510.00739)：策略条件化长期预测。这里只做当前交通行为策略下的后继交通量目标，未声称完整复现。
- [Toward Dependency Dynamics…, 2025预印本](https://arxiv.org/abs/2502.16608)：回溢引起交叉口依赖；该文实验路网较小，不把其结论视为当前25路口收益保证。
- [Learned Network Dynamics for Model Predictive Traffic Signal Control under Incidents, 2026预印本](https://arxiv.org/abs/2611.27435)：动作条件化预测与上游遗漏需求需要一起考虑。本轮据此保留入网等待/全需求诊断，没有复制其GNN-MPC或声称已发表一区。
- [CROSS, 2026预印本](https://arxiv.org/abs/2603.24930)：作为相关工作，未采用其PCC+MoE实现路线。

上述交通机理结合是待验证的本项目设计推断，不是已有文献对本项目的实验证明。未核实期刊分区的预印本不标成“一区/二区已发表论文”。
