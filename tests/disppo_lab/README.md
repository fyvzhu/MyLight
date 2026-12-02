# 通用 Unicorn + DisPPO 交通机制测试框架

本目录全部是测试代码，不修改正式训练文件，不写入正式 `train_outputs/` 或 `evaluate_outputs/`。八组从零开始；不再从旧的第2500轮检查点分叉。当前修复版默认输出在 `tests/disppo_lab/results/screen_v2/`。

## 内部连接道路映射修复

旧 `screen_v1` 的 `No physical owner ... on :nt22_12` 来自采集器：SUMO转向可能有多段内部道路，`getControlledLinks`仅给出第一段via lane。旧实现只覆盖300条直接内部道路；修复后结合路网XML的junction/intLanes及内部连接拓扑，覆盖Grid5×5全部370条内部道路，并保留已有直接道路的归属。不跳过车辆、不均分未知车辆，车辆守恒检查仍然保留。

原来的150秒检查未覆盖900秒之后才出现的这类车辆，覆盖不足。本次补充了完整3600秒回归：使用失败C1的原始第0轮权重，执行真实原生Runner采样、分布式GAE计算，权重不更新；另在已有300轮基线的完整轨迹上检查车辆归属。

`screen_v1` 保持原样作为故障证据；已核查该目录四组均只有第0轮检查点。冻结目录不会自动使用工作区的新代码，因此修复版采用新study。可运行：

```bash
.venv/bin/python -B -u tests/disppo_lab/run.py --study tests/disppo_lab/results/screen_v2 --methods unicorn disppo c1 c2 --until 300
```

同样，之后所有续训、评测和分析都应使用这个 `screen_v2`。当前默认值也已更新为它，不会覆盖旧输出。

```bash
# 零PPO的静态内部道路覆盖检查
.venv/bin/python -B tests/disppo_lab/check_internal_links.py

# 零PPO的完整3600秒C1采样回归；已存在目录需指定新的 --output
.venv/bin/python -B -u tests/disppo_lab/check_sampling.py --output tests/disppo_lab/results/internal_links_sampling_manual
```

## 直接运行

在 **Unicorn-main 根目录**执行。每次用 `--methods` 自选1—4个方案，不要求凑满四个；仅启动所选方案。`--batch 1/2` 仍可作为预设四方案的快捷写法，不能和 `--methods` 混用。不再提供一次选择八个方案的 `--batch all`。

```bash
# 自选四个方案，从各自最近完整检查点运行到300轮；新方案从0开始
.venv/bin/python -B -u tests/disppo_lab/run.py --methods unicorn disppo c1 c2 --until 300

# 只让选中的两个方案继续到600轮，其余方案保持原轮数和输出
.venv/bin/python -B -u tests/disppo_lab/run.py --methods c1 c5 --until 600

# 也可以只跑一个方案
.venv/bin/python -B -u tests/disppo_lab/run.py --methods c5 --until 900
```

`--until` 是每个所选方案的**累计目标轮数**，不是额外新增轮数；例如C1已300轮、C5已450轮，`--methods c1 c5 --until 600` 分别再训练300轮和150轮。未选方案不启动、不续训。方法名不区分大小写，重复、未知名称或超过四个方案会在启动前报错。`--parallel` 另控制所选方案中最多几个同时运行，例如选择四个方案但用 `--parallel 2` 排队运行。

也可继续按原来的两批组织，第一批结束后再运行第二批：

```bash
# 第一批：原 Unicorn、完整 DisPPO、C1、C2；四个算法进程
.venv/bin/python -B -u tests/disppo_lab/run.py --batch 1 --until 300

# 第二批：C3、C4、C5、C6
.venv/bin/python -B -u tests/disppo_lab/run.py --batch 2 --until 300

# 汇总训练、验证、交通诊断；此命令不训练
.venv/bin/python -B tests/disppo_lab/analyze.py --until 300
```

`--until 300` 表示本次停在300次**全局 PPO 更新**，每次更新仍有6个 Worker、每个3600秒采样以及原来的六轮 Actor/六轮 Critic 优化。不是300条单路口样本或300个Worker episode。

```bash
# 在原目录恢复，继续到600轮；原模型、Adam、随机状态、选模历史均恢复
.venv/bin/python -B -u tests/disppo_lab/run.py --batch 1 --until 600
.venv/bin/python -B -u tests/disppo_lab/run.py --batch 2 --until 600
.venv/bin/python -B tests/disppo_lab/analyze.py --until 600

# 更换训练随机种子必须使用新的 study；两批使用同一个 study/seed
.venv/bin/python -B -u tests/disppo_lab/run.py --study tests/disppo_lab/results/seed1 --seed 1 --methods unicorn disppo c1 c2 --until 300
.venv/bin/python -B -u tests/disppo_lab/run.py --study tests/disppo_lab/results/seed1 --seed 1 --methods c3 c4 c5 c6 --until 300
```

默认总预算 `--budget 2500`，阶段停止不改变正式训练契约。恢复时 **budget、seed、device、study保持不变**；只提高 `--until`。例如初次用 `--budget 1500`，恢复也必须带 `--budget 1500`。到达总预算后原流程会标记结束；不能把同一实验的总预算悄悄改大。任意正整数阶段均可保存，但只有正式验证节点才验证、选模。中断后重复命令会从最近一次完整提交继续，未提交的更新会重做。

## 与当前正式流程对齐的部分

- 首次创建 study 时，复制**当前根目录 `config.yaml` 和正式源码**，记录 SHA256。不是旧2500轮实验的历史配置。当前默认：训练seed=0、6个Worker；每50轮验证；交通种子2000、2100、…、2900共10个；验证策略seed=2026、3600秒；按平均ATT选best。
- 原 `training.train` 生命周期、`Runner`、Worker结果提交顺序、原地shuffle合批、原PPO/DisPPO、D-GAE、分位数回归、VAE、对比损失、裁剪与优化次数均复用正式源码。
- 测试层只在内存中插入阶段保存和资源等待；方法改动由插件明确声明。两组对照不加参数或辅助目标。验证仍由正式独立CPU子进程执行。
- 原验证/评测协议在构造模型前初始化策略随机数一次，随后连续评测整个交通种子列表；不会每个episode重新播种。诊断用的额外Critic前向保护CPU及实际CUDA随机状态，使用独立Critic递归状态。
- 每个case评测自己的检查点，不沿用根配置中的历史模型路径。正式源码在运行中改变不会混入已冻结case。
- 默认保留正式Worker的14线程运行设置。CPU短检查使用2个Worker、150秒训练、600秒/单种子验证、单线程，且明确标记 `smoke=true`，仅用于代码正确性，不能与正式成绩比较。

## 八组方法及预先声明的假设

|方法|实际改动|需要检验的交通机制|
|---|---|---|
|unicorn|原标量Critic/原优势计算|正式Unicorn对照|
|disppo|完整原DisPPO|分布学习对照|
|c1|Critic接入当前候选相位的上游排队、下游剩余空间、入口静止车尾等特征；零初始化残差|相同本地队列下，不同下游接收能力会造成价值估计混淆|
|c2|Critic接入带道路自由流时间滞后的车辆进入代理及15/30/60/120秒历史差分；零初始化残差|拥堵传播和到达时滞是否提供额外估值信息|
|c3|Actor增加小权重的预期切相黄灯损失，系数0.01|频繁切相的有效绿灯损失是否值得抑制|
|c4|未来120秒本路口持续等待超120秒的成本，状态基线独立学习；Actor成本权重0.02|是否存在长期等待/服务不均，而非所有拥堵都应统一惩罚|
|c5|未来120秒空间归属后的未完成需求，包含源入口待插入车辆；独立状态成本基线；Actor成本权重0.02|能否避免用阻碍入网换取较低已完成车辆ATT|
|c6|与C5相同真实成本，但惩罚超过旧经验阈值的高成本窗口；成本权重0.02，尾部比例0.2|对高积压窗口的侧重是否优于均值成本优化|

这些是候选假设及固定初始超参数，**不保证任何一组优于基线**。没有复制CROSS实现。本轮不重复把全局MSE+QR混合、单纯value multiplier、全局成本辅助头、普通均值一致性等旧方案包装为新候选。

C1/C2只改变Critic；Actor推理结构不变。残差在原相位价值层之前注入，保留合法相位处理及有序零均值分位数偏移。C2的进入量来自相邻决策时刻的道路车辆ID集合差，可能漏掉在15秒内穿越整段道路的车辆；自由流时滞也不是拥堵下的真实旅行时间。因此它是**因果可用的到达代理**，不是精确交通预测。C2同时包含时滞与历史，若有效，需要后续拆分贡献。

C4/C5/C6的目标取完整、非重叠的8步窗口，使用每一步**动作之后**可见的真实交通成本样本，窗口末尾不足8步舍弃。成本是决策边界采样均值；全局积压车辆秒另按SUMO每秒准确累计。状态基线只读窗口开始前的状态，与当前采样动作无关；窗口优势分配给窗口内的决策，是局部代理目标，不是严格的整段轨迹CVaR梯度。独立成本头不反传进共享Actor/Critic；其Adam也完整恢复。

C5车辆归属优先取道路下游路口，外部出网路段归属上游路口，内部连接归属对应路口，等待入网车辆归属源道路对应路口。局部车辆数求和必须等于全局 `departed-arrived+pending`，不能悄悄丢弃或均分未知车辆。成本除以归属车道长度/7.5米形成的容量尺度，各路口归属是信用分配代理，不能视为因果归因或硬性全网约束。

C6第一批旧阈值为容量尺度的0.8，之后用**已完成批次**成本的80%经验分位数作0.05权重EMA；PPO批次内冻结。它是条件风险研究前的简化对照，没有新建复杂成本分布Critic，不能宣称实现了精确CVaR最优控制。日志记录实际触发率；不触发时不能把结果解释为尾部机制有效。

## 并行与资源

每次按所选方案数启动1—4个独立算法进程；跨进程文件锁限制最多两组同时采样，每组仍6个Worker，GPU更新一次一组，CPU验证一次一组。每组有自己的Ray实例和512MiB对象存储，使用 `address='local'`，不会连接已有Ray任务。进程退出后锁由操作系统释放。

调度只等待，不更改算法随机数、合批顺序和更新次数。四组并不是24个Worker同时满负载；当前容器约14核CPU配额下，不能保证并行一定更快。框架不会操作现有持久终端，也不会执行 `ray stop` 或全局进程清理；同时运行仍会竞争CPU、内存、磁盘和GPU资源，建议在现有Dreamer任务结束后再启动这批长训练。可用 `--parallel 1` 顺序跑，实验算法不变。

## 数据及分析入口

|路径（相对study）|内容|
|---|---|
|`protocol.json`、`native/`、`framework/`|正式配置与源码快照、协议、限制、核心代码校验值|
|`cases/<方法>/manifest.json`、`source/`|该方法自己的插件、代码及配置快照；旧case恢复使用自己的归档插件|
|`cases/<方法>/console.log`|训练、验证、资源等待、恢复等过程日志|
|`cases/<方法>/training.jsonl`|每轮原PPO/VAE/对比损失、梯度、熵、裁剪比例、KL近似、分位数展宽、训练目标残差、资源峰值；每Worker交通种子、完成车辆、积压、入网等待、teleport、等待、切相、下游车尾代理；方法损失与梯度/触发率|
|`cases/<方法>/traces/`|Worker0第1轮及每100轮压缩轨迹：原obs/action/logp/phase/mask/targets/old quantiles、实际策略概率、VAE mu/logvar、交通特征、车道级队列/空间/车尾/等待、逐秒车辆守恒计数|
|`cases/<方法>/train/validation/update_*/data/metrics.json`|正式验证的ATT、AWT、AQL、Queue Length、完成率、速度等，仍按原规则选模|
|`cases/<方法>/train/validation/update_*/traffic/`|逐交通种子新增交通汇总和压缩轨迹，含被动Critic预测，可用于事后分拥堵时段/方向分析|
|`cases/<方法>/train/models/checkpoints/`|最近两个完整恢复点，包含原Actor/Critic Adam、根/Worker随机状态、Worker SUMO种子、窗口和选模历史，以及方法独立优化器|
|`cases/<方法>/stages/<轮数>/`|每100轮及用户指定阶段的完整恢复状态、final权重、截至当时的best权重及校验值|
|`cases/<方法>/best_full.pkl`|最新最佳验证点的完整训练状态；原best_model只是推理权重|
|`reports/<轮数>/report.md`、`report.json`|八组对比、逐种子差值、积压/入网等待代价、最后50轮机制是否触发等|

阶段模型采用硬链接保留完整恢复点，避免重复占用相同模型的磁盘空间；原checkpoint轮换不会删除这些阶段保留点。不保存所有Worker每一步网络中间激活，控制日志体积。`old_mean_training_target_residual`是训练目标残差，**不能直接称为拥堵条件下的真实价值偏差**。下游车尾只是在决策边界采样的代理，不能直接等同于已证实的回溢或每秒阻塞持续时间。

分析时先看同预算两组对照是否可信，再检查机制：C1/C2的残差梯度和拥堵条件表现；C3切相减少是否换来更长等待；C4是否减轻长期等待；C5/C6是否减少入网等待和总积压。ATT降低但完成车辆下降、入网等待上升、teleport增多时，不判为胜出。300轮用于筛选；最终仍须从头长训、多个训练种子和未参与选模的交通场景。

## 独立评测（较长，可在初步分析后再运行）

训练中的10种子验证会自动完成，第一轮无需额外命令。若需要正式评测种子1000、1100、…、1900，使用下面命令；它们是开发期间已查看过的既有场景，不能再称为全新的最终保留测试集。

```bash
# 对本study全部已完成300轮的case，各自的best模型进行评测
.venv/bin/python -B -u tests/disppo_lab/evaluate.py --until 300

# 对final模型评测，区分“最终点”与“验证选中的最好点”
.venv/bin/python -B -u tests/disppo_lab/evaluate.py --until 300 --endpoint final
.venv/bin/python -B tests/disppo_lab/analyze.py --until 300
```

默认使用study设备（正式实验为CUDA），策略seed=21，连续使用同一策略随机流。`--device cpu`只用于明确声明的CPU评测，不能把CPU与历史GPU结果直接视为严格复现。评测日志和结果保存在 `evaluations/<轮数>/<方法>/<best_att或final>/`。已有完整结果不会重复运行；中断留下的部分目录需先改名保存，再重试，避免覆盖证据。

## 添加新方法

在 `plugins/c7.py` 添加 `Method(BaseMethod)`，最小实例：

```python
from lab_method import BaseMethod

class Method(BaseMethod):
    SPEC = dict(name='c7', mechanism='在此写清交通机制和与已有方案的区别')
    # 可重写 attach / set_context / prepare / actor_loss / after_update
    # 新优化器或非模型状态必须同时实现 extra_state / restore_extra
```

```bash
.venv/bin/python -B -u tests/disppo_lab/run.py --methods c7 --until 300
```

接口输入包含因果交通特征、状态、真实后续成本和原PPO比率；新增方法仍调用同一正式训练流程。仅新增插件不改变旧方法清单哈希，不会破坏旧case的恢复。编辑已归档方法的工作副本不会悄悄改变旧case：旧case继续用归档版本；要比较修订版，应使用新插件名。若需要修改共享核心/新增通用输入，必须建立新study，不能让两批使用不同核心后混在一起比较。不是任意网络改动都能靠填一个系数完成。

## 可重复的短检查

```bash
# CPU真实SUMO + 六轮原PPO，八组阶段恢复、原始对照、插件扩展、评测、私有Ray一致性
.venv/bin/python -B -u tests/disppo_lab/check.py --output tests/disppo_lab/results/checks_manual

# 检查1—4方案选择、非法参数、单方案续训、不同起点的双方案续训及未选方案不变
.venv/bin/python -B -u tests/disppo_lab/check_selection.py --output tests/disppo_lab/results/selection_manual
```

该检查使用独立CPU进程；不初始化CUDA，不修改正式源码/config。`checks.json`记录实际通过项。它验证代码正确性和CPU轨迹一致性，不能代替正式6Worker/3600秒/CUDA长训练，也不能证明候选方法提升ATT。
