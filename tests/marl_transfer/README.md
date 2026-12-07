# 六个跨领域框架的交通适配测试

所有代码与输出均限定在 `tests/marl_transfer/`。不修改正式训练代码，
不训练新的 Unicorn；只读复用正在进行的 A–F 实验中的 Unicorn 基线。
六组是独立的交通适配版本，保留各自的主要学习机制，不宣称逐行复现原论文的全部配置。

## 已实现的机制与交通适配

| 参数 | 学习机制 | 本轮交通适配与边界 |
|---|---|---|
| `ddfg` | Replay、循环联合Q、可学习因子图、独立图策略优化、Double Q、max-sum | 候选因子限定在物理相邻路口的二/三路口动作组合；有符号低秩联合收益，利用原观测中的下游拥堵信息。运行期需要协调消息。不是原论文无约束图生成器的原样复制。 |
| `spectra` | 实体注意力、循环Q、Set Attention超网络、单调Mixer、Double Q和TD(lambda) | 保留Movement实体；通过所服务的Movement集合编码候选相位；明确屏蔽Padding；不依赖动作编号表达交通语义。当前只验证单路网，不能宣称已实现任意异构Replay。 |
| `s2q` | 三组候选价值分解、非单调中央Q、历史编码/解码、协同候选选择 | 训练协调选择同一候选；恢复正下界抑制公式，避免负队列回报反转抑制方向；默认评测仅用Q0，不强制给候选命名交通专家。完整保存三组网络和选择器。 |
| `dmcg` | 关系组合、图表征、循环Q、有符号成对收益、max-sum | 关系基础为有向上下游、反向、对称与自身关系；价值图仍为成对图。关系组合是训练得到的参数，不宣称自动得到因果交通图。运行期需要协调消息。 |
| `acac` | 本地事件历史、集中注意力Critic、物理时间GAE、事件PPO | 独立选择相位×10/15/20秒有效绿灯；换相另加5秒黄灯；仅本路口选项到期时更新其GRU和Actor样本。五秒边界用于仿真执行，不把锁定动作当成PPO样本。 |
| `trama` | 全局VQ、轨迹类别聚类、本地因果类别预测、类别条件Q、duplex价值混合 | 完整训练轨迹只产生训练标签，执行时不接触未来类别；用前/后半段量化表示和码本占用描述轨迹；类别嵌入保留梯度，并记录类别/码本坍缩。 |

与原代码的详细差异见各Learner模块开头及 [PROVENANCE.md](PROVENANCE.md)。
S2Q/TRAMA和图方法本轮采用一步TD；SPECTra保留TD(lambda)。ACAC采用每路口选项GAE
与联合事件Critic监督，没有宣称完全复现原ACAC的联合标量优势对齐。

五个同步方案只使用原8维Movement观测、真实相位集合/合法Mask和明确声明的路口关系。
同步组的额外时钟输入为零，避免悄悄新增时刻信息。ACAC因控制时序改变而显式使用时钟。
原55维几何向量没有原样沿用，新编码使用Movement/相位关系和道路邻接；因此这是整体方案比较，
不是严格隔离训练算法的单因素实验。当前明确支持Grid5×5与libsumo 1.16.0。

## 训练和基线复用

在 **Unicorn-main 根目录**执行。第一批四组：

```bash
.venv/bin/python -B -u tests/marl_transfer/run.py \
  --study tests/marl_transfer/results/screen_v1 \
  --baseline-study tests/traffic_suite/results/screen_v1 \
  --methods ddfg spectra s2q dmcg --until 300 --parallel 2
```

第一批完成后，第二批：

```bash
.venv/bin/python -B -u tests/marl_transfer/run.py \
  --study tests/marl_transfer/results/screen_v1 \
  --baseline-study tests/traffic_suite/results/screen_v1 \
  --methods acac trama --until 300 --parallel 2
```

每次可选择 **1–4个不重复方案**；`--parallel`为1–4，默认1。上面的2表示最多两个算法进程，
每组正式训练仍保持6个Worker。即使选4并行，同一study内采样最多两组同时进行，更新和验证各串行。
这些锁只管理本框架，不能限制正在运行的A–F；资源吃紧时使用 `--parallel 1`。
GPU容量短测不等于证明所有算法可以与现有训练一起满负载运行。

默认GPU更新、CPU采样；支持 `--device cpu`。训练设备在study创建时冻结，不能恢复时悄悄改动。
可直接设 `--until 1500`，也可先300，再选择部分方案续训到600/1500。
`--until`是**累计采样轮数**：每轮6个完整3600秒Worker episode，
不是将6种不同Learner的SGD次数解释成原Unicorn的PPO轮数。

协议从关联A–F study的冻结配置和原生源码建立，包括：

- 训练种子0、Grid5×5、6个Worker、原需求与原观测/奖励定义；
- 每50轮验证，沿用原10个验证交通种子和3600秒时长，按平均ATT最低选模；
- 所有验证种子都须有完成车辆且ATT有限、正值，否则不选为最佳；
- 最终评测使用原10个评测种子，测试集不参与选模；
- 交通种子流与策略采样流分离；保留原生每Worker的NumPy交通种子/路线生成状态；
- 五个离策略方案使用原各路口奖励的全网平均团队回报；ACAC对原队列奖励逐秒积分/15，
  并按实际秒数折扣。ACAC的动作时序和奖励积分方式与同步基线不同，必须单独解释收益。

离策略默认每轮6次更新，每次抽2条完整轨迹，Replay容量128条；ACAC仅更新本轮六条新轨迹，
每次调用4个PPO epoch。可在新study中设置 `--updates-per-round`、`--batch-size`、
`--replay-capacity`、`--epsilon-rounds`；恢复时要重复相同参数。配置均进入冻结协议，
不得看到第一批结果后直接更改同一study内第二批的公共超参数。

基线不会被重新训练，也不复制基线模型大文件。准备时核验其冻结源码与配置，
分析时只读取对应预算以内的历史结果，不使用基线之后1500轮的best与候选300轮比较。
缺少相同预算端点或评测时报告pending，不伪造优势，也不会自动启动基线。
建议使用50的倍数作为阶段目标；任意目标也可运行，但额外端点验证会增加选模机会，
分析器会识别与基线选模次数/轮次不一致，避免将此收益误归于算法。

## 中断、恢复与延长

**中断后重复原训练命令即可恢复。** 保持相同study、基线路径、设备、训练种子和超参数。
完成的方案会直接复用已提交状态，不从0开始；同一方案不能在两个终端同时启动。

例如只将表现较好的两组从300续到600：

```bash
.venv/bin/python -B -u tests/marl_transfer/run.py \
  --study tests/marl_transfer/results/screen_v1 \
  --baseline-study tests/traffic_suite/results/screen_v1 \
  --methods ddfg spectra --until 600 --parallel 2
```

按一次Ctrl+C会请求本框架自己的子进程完成当前轮并提交后退出；不停止其他终端/Ray任务。
强制终止/断电后恢复最近完整检查点，默认间隔50轮，当前轮及尚未提交的轮次重新计算。
日志会回滚到已提交边界，避免把失败重试累计成额外训练。

完整检查点包括：所有在线/目标网络、优化器、图策略、候选选择器、VQ/类别状态、Replay、
训练随机数、各Worker交通随机数、选模历史和计数。`latest.pt`与`previous.pt`各保留一份。
每100轮及本次目标端点保存该预算的`best.pt`/`final.pt`，方便未来公平比较；
这些端点用于推理评测，继续训练使用完整latest检查点，不能把只有权重的端点冒充完整恢复。

已有study恢复自己的归档实现；修改工作目录代码不会悄悄更改已开始的实验。
修改机制后使用新study名称，不能删掉旧协议后继续混训。

## 评测与报告

训练完成后，在各组自己的“本预算最佳模型”上运行原评测种子：

```bash
.venv/bin/python -B -u tests/marl_transfer/evaluate.py \
  --study tests/marl_transfer/results/screen_v1 \
  --methods ddfg spectra s2q dmcg acac trama --until 300 --endpoint best

.venv/bin/python -B tests/marl_transfer/analyze.py \
  --study tests/marl_transfer/results/screen_v1 --until 300
```

评测支持任意已完成方案列表，可用 `--endpoint final` 检查最后一轮，或 `--device cpu` 单独评测。
评测不会从配置中的历史 `evaluation.checkpoint` 加载其他算法的模型。
五个Q方法保留各自定义的贪心执行策略，S2Q默认Q0；不人为给Q值套Softmax。
ACAC的概率Actor使用固定策略随机种子下的Categorical宏动作采样，与正式Unicorn的
概率Actor评测方式对齐。随机流在整个有序交通种子列表开始前初始化一次，不逐episode重置。
所有方法的验证均使用独立CPU模型，验证不会推进训练模型的私有随机数流。

报告位于 `results/screen_v1/reports/stage_300/report.md` 和 `report.json`。
分析器读取已有A–F基线评测结果；若基线对应端点尚未评测，会显示pending。
可沿用A–F原来的评测命令补评其已有模型，**不需要重新训练基线**。

## 训练过程收集内容

| 输出 | 内容 |
|---|---|
| `protocol.json`、`native/`、`framework/` | 冻结原生环境、框架、种子、配置和SHA256 |
| `console.log`、`progress.json`、`worker_*_progress.json` | 轮数、已提交边界、Worker仿真秒数、采样/更新/验证阶段与耗时；终端每10秒显示进度 |
| `training.jsonl` | 每轮奖励、完成量、入网等待、未完成量、积压车辆秒、Replay大小、采样/更新时间与累计真实交互预算 |
| `sampling.jsonl` | 每Worker交通/策略种子、完成/未完成/待插入、teleport、切相、空服务/阻塞代理、候选/类别/因子统计 |
| `learner.jsonl` | 每次TD/Actor/Critic/图策略/选择器/VQ损失、梯度、目标尺度、类别与码本坍缩、事件样本数等 |
| `diagnostics/` | 第1轮、每25轮和本次目标轮的观测、相位、邻接、动作、奖励、时钟、交通轨迹与压缩策略诊断；默认每Worker都保留 |
| `validation/round_*/` | 选模候选状态及哈希、完整验证指标、各交通种子结果、交通/TripInfo聚合CSV |
| `checkpoints/`、`best.pt`、`stages/` | 完整恢复状态、已提交最佳模型、各预算端点 |
| `evaluation/`、`reports/` | 独立评测及与复用基线的预算/种子核对、比较结果 |

ATT/AWT只覆盖完成车辆，不能单独用于宣称拥堵改善。报告同时保留完成量、入网等待、
未完成车辆秒和teleport。`queue_observation_mean`是归一化Movement队列代理，
不是原LibSignal AQL；正式AQL始终由原指标代码计算。阻塞代理也不等同于已确认的物理回溢。
ACAC的“Trip Completion Rate”仍沿用原定义veh/s，不改成完成百分比。

## 检查命令与证据

短程检查只验证执行、数值、信号安全和恢复，不证明优于Unicorn：

```bash
.venv/bin/python -B -m unittest discover -s tests/marl_transfer -p 'test_*.py'

.venv/bin/python -B -u tests/marl_transfer/check.py --sumo \
  --output tests/marl_transfer/results/my_verification

.venv/bin/python -B -u tests/marl_transfer/check_capacity.py --device cuda \
  --output tests/marl_transfer/results/my_capacity.json
```

第二条使用独立目录、两Worker/600秒/较小隐藏层，比较六组分段1+1轮与连续2轮的参数、
优化器、Replay、随机状态和后续动作，再完成评测/报告。不会启动正式300轮或训练基线。
非固定周期的临时终点只做诊断，不参与选模；检查同时比较选模历史及最佳模型状态。
第三条是N25/H64、同步240步×2轨迹、异步720步×6轨迹的单次合成更新，
GPU进程限制8GiB；不代表长训练稳定性或四算法并发的显存上界。
已完成的本机证据见 [CHECKS.md](CHECKS.md)。

## 验证协议修订与旧结果

新建实验使用 `traffic_marl_transfer_v2_aligned_evaluation`：继承登记基线的冻结配置，
每50轮使用验证种子2000、2100、…、2900，策略种子2026，每个3600秒；
只有完整、顺序一致、每个种子均有有效完成行程的报告才能以平均ATT严格下降更新best。
冻结总预算 `max_episodes` 的最终轮也参与验证；`--until 51` 这样的临时终点只做诊断。
最终评测使用1000、1100、…、1900，策略种子21，每个3600秒，始终读取本算法自己的检查点。

旧实验中的 `framework/`、配置、检查点和指标不会自动改写。旧协议恢复训练会明确报错，
防止同一个study混用新旧验证结果；开始新训练请指定新的目录，例如 `--study tests/marl_transfer/results/aligned_v2`。
训练、恢复、评测的其余命令参数不变；不训练或修改A–F的Unicorn基线。

只对旧模型补做正确协议的最终评测，不需要重训：

```bash
.venv/bin/python -B -u tests/marl_transfer/evaluate.py \
  --study tests/marl_transfer/results/你的旧实验目录 \
  --methods acac --until 300 --endpoint best --aligned
```

输出单独放在 `cases/acac/evaluation_aligned/300/best/`，附原模型和评测器哈希。
重评不会重新选best，也不覆盖旧 `evaluation/`；现有分析器默认仍读取原 `evaluation/`，
查看补评应直接读取 `evaluation_aligned/.../data/metrics.json`，不能混同新协议完整选模结果。
