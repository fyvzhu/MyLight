# 接收能力与排队消散感知的 DisPPO 主 Critic：三组配对续训

所有实现与新输出均在本目录，不修改正式代码、根配置或旧测试。
本轮固定一个机制假设：相位相关的接收能力与近期消散信息能改善主回报Critic，进而改善闭环控制。
不新增成本分布Critic、CVaR Actor、风险惩罚或普通辅助预测损失。

## 三组及共同起点

|组别|Critic的新增输入|用途|
|---|---|---|
|r0|新增分支停用，保持原生DisPPO|排除额外续训收益|
|r1|当前相位相关的接收/排队特征|检验当前交通物理信息|
|r2|r1＋过去15/30/60/120秒变化|检验历史信息的额外贡献|

三个模型均包含同一个10420参数的小型特征分支；r0停用，r1将历史槽置零，r2使用全部输入。
r1/r2的参数规模相同。分支末层零初始化，CPU私有生成器初始化不改变原模型的权重或RNG。
初始主价值预测、第一次采样、优势、分位数目标和旧分位数必须逐项配对；不一致就拒绝更新。

共同起点是原始正式DisPPO的完整检查点：

```text
train_outputs/Unicorn/Unicorn_20261127_144326_423813/models/checkpoints/checkpoint_00002500.pkl
```

恢复原模型权重、Actor/Critic原有Adam全部状态、主CPU/CUDA/Python/NumPy随机状态、6个Worker状态。
仅新增参数组从空Adam状态开始。原2000轮best_model只有权重，不能冒充包含完整优化器状态的起点。
这是新的续训分支实验，明确重置分支选模历史；不篡改旧训练合同，也不继承旧2000轮最优权重参与新分支排名。
分支第100轮对应累计第2600轮；三组各新增100轮，总新增300轮。上限预留到分支300轮，但不会自动延长。

冻结的历史Unicorn best_model和共同父DisPPO2500轮另外作为评测参照，**不额外训练**。
这两个参照不构成相同新增训练预算的对照，不能据此宣称同预算从头训练超过Unicorn。

## 特征和梯度路径

每个状态、每个路口、每个合法相位分别计算8个当前特征：

1. 该相位服务movement的进口停止队列密度；以7.5米拥挤车长和整条车道长度归一化并截断。
2. 对应出口的最小粗剩余存储比例：`max(0,1-sum(vehicle_length+minGap)/lane_length)`。
3. 对应出口入口7.5米范围内是否有停止车尾。
4. 对应出口的最大停止队列密度。
5. 进口队列密度×出口剩余存储的加权均值。
6. 进口队列密度×出口入口停止车尾的加权均值。
7. 上一决策实际选择的是否为该相位；首个状态无上一动作，记零。
8. 上一相位连续选择的决策次数/8，截断为1；这不是精确有效绿灯秒数。

原相位向量G/g权重用于加权摘要；这些是归一化代理，不是真实车辆放行数或精确可用容量。
每个相位追加同一相位上述8维在1/2/4/8步前的变化，总40维；不足相应历史时该历史块为零。
特征在Actor前向之前采集，先记录再执行当前动作；每段episode清空历史，避免跨episode或Worker混合。
不读取未来观测、当前尚未执行的动作、未来回报或成本标签。

40→32→276的零初始化残差接入**原Critic主价值MLP的输入**。
保留原回报分位数TD目标、QR损失、KL/重构/对比项、Actor原观测与PPO目标、动作、相位执行及奖励。
原有序零均值分位数头保持工作，分位数仍有序。非法相位由原mask处理，不改动作可行集。
新增分支只经主价值损失训练，不直接向Actor传播梯度。
它不是未执行相位的反事实预测器，也不会在推理时直接阻止某个相位放行。
Actor部署不读取这些新增SUMO信息；实验必须披露Critic使用了额外的训练期物理信息。

## 已完成的短检查

`results/checks_release/checks.json` 是最终验证记录，烟雾结果不作为性能证据。
包括：

- r0与未改动的原生DisPPO：完整六epoch PPO、原参数、原Adam状态和RNG逐项一致。
- 父检查点原Adam状态完整保留；新增模块不扰动原权重及初始化随机数。
- 三组初始价值预测与首次真实采样的优势/分位数目标/输入完全一致。
- r1/r2新分支能训练；首批Actor更新仍与原生相同；Critic梯度不进入Actor。
- r1历史梯度为零、r2历史梯度有效、非法相位梯度为零、分位数保持有序。
- 使用真实两Worker轨迹验证原随机shuffle后的特征对齐和15/30/60/120秒历史索引。
- 三组各2次真实PPO更新：每段150秒、每次完整六epoch；验证与开发评测600秒。
- r2从第1次更新恢复重跑第2次：模型、优化器、主/Worker随机状态与直跑结果完全一致。
- 模拟完整检查点已写入、校验侧文件尚未写完的中断，能够恢复该完整检查点。
- 两个冻结参照评测、全需求车辆守恒核算、已完成端点缓存检查。
- 独立CPU Ray实例完成两Worker真实RPC采样、PPO、验证和检查点提交；r1的模型、Adam及随机状态与本地传输版逐项一致。
- 正式代码/配置不变；短测没有使用GPU，未连接或停止其他任务的Ray实例。

如需重跑，使用新的输出目录：

```bash
.venv/bin/python -B -u tests/disppo_receiving/check.py --runtime --ray-smoke --output tests/disppo_receiving/results/checks_new
```

CUDA完整规模训练未在现有Dreamer测试旁启动。短测覆盖CPU数值、实际SUMO流程和实际私有Ray传输，
不声称已经验证100轮收益或GPU全规模性能。

## 手动长测试：三组各100轮

在 **Unicorn-main根目录**运行：

```bash
.venv/bin/python -B -u tests/disppo_receiving/run.py --until 100 --device cuda
```

默认输出 `tests/disppo_receiving/results/pilot_v1/`。依次运行r0、r1、r2，各自6个CPU采样Worker、
3600秒episode、6个PPO epochs；每25轮验证和保存。随后自动评测best_att与final，生成报告。
根配置只作为源码快照保存；实际设置来自冻结的正式DisPPO配置和本实验协议，不受当前其他实验设置影响。
分支模式不需要修改根config.yaml。

这条长命令会使用GPU和6个采样Worker。**建议当前DreamerV3＋TD-JEPA训练结束后再运行**，
避免资源竞争；代码不会操作其他终端或服务。CPU版使用单独的新study：

```bash
.venv/bin/python -B -u tests/disppo_receiving/run.py --until 100 --device cpu --study tests/disppo_receiving/results/pilot_cpu
```

CPU版训练可能明显更慢，并且与GPU版的优化随机流不同；两种设备结果不可混成同一实验。
每个分支使用独立本地Ray head及临时目录，`address=local`，不使用`ray stop`或连接已有集群。
三组顺序执行，训练和评测子进程限制CPU线程数并降低CPU优先级。

断线后若原进程仍在运行，不要重复启动；study和case均有文件锁。
确实中断后，**重复同一命令即可恢复**。已完成阶段会校验端点并跳过训练；已完成评测会复用。
保存原子写入、回读检查和SHA256后再轮换，保留最近两个完整恢复点；日志仅保留已提交更新。
冻结源码、测试实现或输入变化会拒绝混用，届时需要新study。

只训练、暂不评测可加`--skip-evaluation`；之后去掉该选项重复命令会补齐评测，不重复已完成训练。
如果100轮没有通过预设门槛，先分析结果，不直接延长。

## 评测与判断标准

开发SUMO种子为660001–660005，每个策略种子21/121/221；逐episode在模型构造后重置CPU策略RNG，
每个端点15次3600秒评测。原训练仅从[0,100000)抽样，因此这些开发种子不会出现在父模型训练中。
这仍是同一Grid5×5和需求生成方式下的随机性评测，不是新路网或新OD需求泛化。
原1600/1800/1900不参与开发排名；760001–760010保留，当前不使用。

分支选模仍按21001–21005的验证ATT最小值，best_att为主端点，final为辅助端点。
所有方法与参照使用同一开发CPU协议；不能和原10种子连续GPU随机流的ATT直接混合比较。

除ATT/AWT/AQL/Queue，还记录每秒累计入网、累计到达、pending、teleport，以及：

```text
B(t) = cumulative_departed(t) - cumulative_arrived(t) + pending(t)
全需求未完成车辆时间 = sum_t B(t)
入网等待车辆时间 = sum_t pending(t)
```

主要端点候选须相对r0：ATT至少改善1%，全需求时间和pending时间不增加，完成数不下降；
另检查是否同时通过冻结Unicorn参照。门槛只是预先固定的开发筛选标准，不是统计显著性。
五个交通种子的最差20%只有一个种子；3个策略重复不能替代独立交通场景或训练种子。
无完成车辆的episode不得作为零ATT赢家，报告会判为不可推荐。
还必须结合JSON中的teleport统计检查收益是否受到仿真传送机制影响，不能把明显增加teleport的收益直接解释为真实通行改善。

请反馈：

```text
results/pilot_v1/reports/100/report.md
results/pilot_v1/reports/100/report.json
results/pilot_v1/cases/r0/mechanism.jsonl
results/pilot_v1/cases/r1/mechanism.jsonl
results/pilot_v1/cases/r2/mechanism.jsonl
```

`first_features.npz`、`paired_rollout.json`、`initialization.json`、完整恢复点及协议保留在各study中，
供后续追查。通过初筛也只说明该父模型附近的续训收益，需要同预算从头训练和独立训练种子确认。
r1相对r0同时增加了有效参数和物理输入，阳性结果后还需参数匹配的非交通输入对照；
r2相对r1则控制了参数规模，主要检验历史信息的额外作用。
