# Unicorn A–F 通用训练测试框架

所有新增实现、源代码快照和输出均在 `tests/traffic_suite/`。不修改正式训练代码，
不合入正式算法，不启动或停止其他终端的训练。复用 `tests/disppo_lab/` 已有的
训练生命周期、完整检查点、资源锁和评测入口；在归档副本里安装本轮机制。

## 方法与适用范围

|参数名|本轮实现|重点检查|
|---|---|---|
|`unicorn`|原生标量Critic的Unicorn对照|相同训练、验证与选模协议|
|`a`|联合学习相位和10/15/20秒有效绿灯时长；5秒执行时钟与未到期动作锁定|切相损失、有效绿灯、时长选择、固定秒数内的交通结果|
|`b`|将连接道路入口事件历史按自由流行程时间对齐，作为候选相位的额外Actor输入|到达历史是否提供新增决策信息|
|`c`|探测范围内停车驻留时间、未服务记忆、实际过线放行及已持续绿灯时间|长时间无服务与无效绿灯|
|`d`|边界/内部路口两类标量价值误差的尺度条件化与有界梯度聚合|价值偏差、分组梯度冲突及尺度|
|`e`|训练专用真实SUMO候选动作分支教师；不调用大模型|真实交通后果能否形成有用监督|
|`f`|保留至少60%原需求概率的固定需求池课程|学习进度反馈、需求覆盖与原需求表现|
|`f_uniform`|同一需求池和相同原需求比例，剩余场景均匀采样|区分F收益来自需求多样性还是课程调度|

这些是本项目的交通适配候选，不是相关论文的完整复现，也没有在短测中证明优于Unicorn。
目前明确支持当前正式配置的单路网Grid5×5。切换路网/联合训练会显式报错，需先注册对应机制。

A改变了动作空间和观测时钟。奖励按每秒原队列奖励积分后除以15，
gamma与GAE中的lambda换成原值的`5/15`次幂；采用增强固定时钟MDP，并非完整SMDP复现。
到期前Actor只有原选项合法，仍更新GRU；Critic使用静态物理相位mask、重复候选求和值除以3，
避免候选数量造成价值尺度伪变化。Critic没有额外输入剩余锁定时长，这是本轮的限制。
若A有收益，之后需增加相同较细执行时钟的对照，才能区分时钟与学习时长的贡献。

B需要上游连接道路入口计数。C的驻留仅从车辆被探测到开始计时，
不声称获得车辆进网前的真实等待时间；实际放行统计额外使用路口过线位置测量，
并非只用停止线前探测器的瞬时人数。所有Actor新增输入均因果生成，采样、更新和评测使用相同定义。
全路网未完成需求、未来结果和教师成本用于诊断/训练标签，不作为B/C的Actor未来观测。

E不使用LLM。SUMO 1.16 XML快照缺少自适应重路由状态，旧`teacher.py`的XML分支仅保留为失败诊断。
实际训练使用`teacher_replay.py`：每个候选新启一个私有SUMO进程，使用相同已有输入与种子，
重放本轮全部已执行动作；私有前缀状态必须与主仿真状态哈希一致，否则立即停止，不生成替代标签。
比较时校正SUMO跨轮次累计调用计数，并将短计数/完整MT19937状态转成同一完整状态表示；
这也处理累计计数达到100万后SUMO改变序列化形式的情况。物理状态和实际随机引擎状态均严格比较。
候选分支随后执行30/60秒，使用冻结策略、相同私有随机数继续控制。
真实成本为活跃车辆与待插入车辆数的逐秒积分，候选只改变一个路口的当前相位。
超过冻结的1%相对改进门槛才形成监督，不能把未达门槛或没有标签解释为有效蒸馏。
监督系数初始0.05，按总PPO更新数衰减到第300轮的0；续训不重新启动衰减。
默认仅Worker0每10轮在第40/120个决策处查询，每次最多3个60秒分支。
包含前缀的每次总仿真上限6000秒，最大正式查询开销5580秒；额外开销会单独记录。
教师仅在训练中运行，验证/评测完全不调用教师。

D保留原始价值单位、PPO与VAE/对比损失；只改变标量价值梯度的组合。
F仅改变训练车流，验证和评测始终使用原始需求；`60%`是采样概率约束，不保证有限样本的精确比例。

## 正式训练与终端进度

在 `Unicorn-main` 根目录执行。先跑第一批，结束后跑第二批：

```bash
.venv/bin/python -B -u tests/traffic_suite/run.py \
  --study tests/traffic_suite/results/screen_v1 \
  --methods unicorn a b c --until 300 --parallel 4

.venv/bin/python -B -u tests/traffic_suite/run.py \
  --study tests/traffic_suite/results/screen_v1 \
  --methods d e f f_uniform --until 300 --parallel 4
```

一次可以指定1–4个不同方法，`--parallel`也可以设为1或2。`f_uniform`为额外归因对照，可省略。
默认CUDA、训练种子0、冻结最大预算2500轮；`--until`表示累计训练到多少轮，而不是额外增加多少轮。
每个算法保留6个Worker，正式配置的每50轮、10个验证交通种子与平均ATT选模机制不变。
当前种子为2000/2100/…/2900，策略种子2026，单次仿真3600秒。
本框架显式将`ppo_variant`设为`unicorn`，不继承当前配置中的旧DisPPO量化头。

四个算法进程可同时存在，同一study最多两组采样、一个更新、一个验证并行。
这不是四组同时满负载；等待资源时仍会输出心跳，不改变Worker数量、随机数或更新次数。
每次更新打印方法、累计轮次/目标、奖励、已提交轮次和最佳ATT；
验证逐个打印种子进度及本轮验证结论；每10秒额外打印阶段和Worker0采样秒数。
完整逐行日志保存在对应的`console.log`，不会把全部SUMO逐路口输出刷到终端。

## 中断恢复与继续训练

中断后**原命令原样重新执行**，自动恢复每个方法各自最近成功提交的完整检查点。
若第一批中途停止：

```bash
.venv/bin/python -B -u tests/traffic_suite/run.py \
  --study tests/traffic_suite/results/screen_v1 \
  --methods unicorn a b c --until 300 --parallel 4
```

第二批同理。部分方案已完成会被跳过，不会从0重训。
只让表现较好的方案继续累计到600轮，例如：

```bash
.venv/bin/python -B -u tests/traffic_suite/run.py \
  --study tests/traffic_suite/results/screen_v1 \
  --methods b d --until 600 --parallel 2
```

保存模型、Actor/Critic优化器、根进程及每个Worker的随机状态、选模状态、D尺度和F课程状态。
正式检查点间隔沿用50轮，意外中断可能丢失尚未提交的最多49轮；终端的`committed`明确显示恢复边界。
100/200/300等里程碑及每次请求的终点会归档完整状态，最佳模型同时保留完整恢复点。
日志与详细轨迹恢复到相同提交边界；中断后的旧教师证据保留独立查询编号，分析时按已提交轮次过滤。
同一轮重跑可能保留旧、新两套查询；以已提交`training.jsonl`的`teacher_query_ids`和仿真秒汇总为准，
不要按原始教师目录文件数统计。报告的`committed_teacher_queries`列出实际提交的查询。
不支持在原case中倒退轮次。

同一study冻结源码、初始协议、seed/device/总预算。可以改变`--until`、方法子集和并发数；
不能更换设备/训练种子/预算/配置后仍冒充同一次续训。要改变这些，请用新的`--study`路径。
修改工作副本不会改变已归档study的算法代码。新增候选可扩展`common.py`注册表与`methods.py`，
其执行器、恢复、日志与评测生命周期可继续复用；新机制应使用新study归档，不覆盖旧实验。

## 收集的数据与分析

- `cases/<method>/training.jsonl`：每轮原生十项训练指标、Worker顺序/车流种子、耗时与显存峰值；
  更新前Ratio分散程度、越界率、实际替代损失裁剪比例、TV与近似KL；价值bias/MAE/RMSE/解释方差及分组误差。
- Worker交通汇总：入网车辆、完成量、路网内未完成量、待插入量、二者车辆秒、teleport、队列密度、
  下游接收空间/入口堵塞代理、最长等待、切相率。训练汇总指标与正式ATT的口径不同，不混作ATT。
- A记录时长选择与锁定比例；B/C记录新增输入及输入路径梯度；D记录分组尺度、梯度夹角、聚合权重与约束检查；
  E保留每次重放哈希、所有真实分支成本、标签/门槛/仿真预算；F记录需求上下文与采样概率及完整课程状态。
- `traces/`：第1轮及每25轮的Worker0详细观测、动作、历史上下文、完整候选策略、VAE统计和原生训练buffer。
- `train/validation/update_*/`：每次验证的逐种子正式ATT/AWT/AQL等指标，以及新增的车辆秒、入网等待、
  未完成需求、teleport与决策轨迹。最佳模型只由原生验证平均ATT决定，诊断不参与选模。
- `progress.json`/`worker_0_progress.json`及`console.log`：阶段进度与完整日志。
- `stages/<N>/full.pkl`可恢复，`final.pkl`为终点权重，`best_att.pkl`为截至该阶段的最佳权重。

生成开发筛选报告：

```bash
.venv/bin/python -B tests/traffic_suite/analyze.py \
  --study tests/traffic_suite/results/screen_v1 --until 300
```

报告在`reports/300/report.md`与`report.json`，包括逐轮验证、逐种子比较与机制诊断。
验证集参与选模，不能作为独立最终测试。可另外按正式`evaluation`配置评测各方法自己的阶段模型：

```bash
.venv/bin/python -B -u tests/traffic_suite/evaluate.py \
  --study tests/traffic_suite/results/screen_v1 --methods unicorn a b c \
  --until 300 --endpoint best_att

.venv/bin/python -B -u tests/traffic_suite/evaluate.py \
  --study tests/traffic_suite/results/screen_v1 --methods d e f f_uniform \
  --until 300 --endpoint best_att
```

将`--endpoint best_att`换成`final`可检查终点模型，随后重跑`analyze.py`汇总。
最终泛化结论还需要新交通场景与多个独立训练种子；不凭300轮或单个最差种子宣称成功。

## 短程正确性检查

```bash
.venv/bin/python -B -m unittest discover -s tests/traffic_suite -p 'test_*.py' -v

TRAFFIC_TEACHER_SUMO_SMOKE=1 .venv/bin/python -B tests/traffic_suite/test_teacher_replay.py

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv/bin/python -B -u tests/traffic_suite/check.py \
  --output tests/traffic_suite/results/checks_new --ray
```

`check.py`用两个Worker、150秒、两轮PPO检查全部方法、原生等价性、分段恢复与连续训练一致性、
真实Ray传输和中断后导出恢复；不会启动正式300轮。
150秒短验证可能没有完成车辆，因而ATT和best_model为空，这是原生选模对无效验证的正确处理。
真实教师重放另有285→315秒和1800→1860秒核验；短测都不构成交通效果结论。
全部结果默认被本目录`.gitignore`排除，代码和说明保留。

## 已发布的Unicorn与A–C轻量结果

1500轮训练预算的对比报告、40条最终逐种子指标、1200条验证指标及模型身份记录，
见 [reports/unicorn_abc_1500/README.md](reports/unicorn_abc_1500/README.md)。
该小包约3MB，不含模型、轨迹或原始仿真CSV；可复核已有成绩，不能恢复训练。

## 已发布模型与新训练目录

Unicorn/A/B/C四个1500轮预算内验证筛选的best_att模型已发布，
见[模型加载与评测说明](reports/unicorn_abc_1500/MODELS.md)。
Git下载者请把`results/screen_v1`作为只读的已发表结果快照，
全新训练将上文命令的study改为`results/screen_v2`或其他新路径，避免与已发布阶段混用。
本机原screen_v1的完整状态仍保留；下载的best_att文件只能推理/初始化，不能冒充完整中断恢复。
