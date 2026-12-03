# Unicorn + MPA：独立交通表征测试框架

已训练旧MPA之后的交通聚合重构使用`traffic_v3`配置；四组机制、完整输出、零更新检查及新训练命令见[REBUILD.md](REBUILD.md)。旧`screen_v2`保留原核心和结果，不混入新算法。

全部实现位于`tests/mpa_lab/`。冻结并调用正式Unicorn模型、Runner、原生标量PPO、VAE/ISR、训练生命周期、验证选模、完整检查点及评测代码；不修改正式文件，不接入DisPPO、Free Nats、交通预测目标或切相惩罚。

## 四组预先固定的对照

|方法名|实际机制|新增可学习参数|
|---|---|---:|
|`unicorn`|原Unicorn对照；协议匹配时复用已有300轮基线|0|
|`phase_pool`|共享Movement编码，固定G/g/红灯关系池化，再通过MLP残差融合|66688|
|`movement_attn`|候选相位读取独立Movement token，不加入显式可学习关系偏置|66688|
|`mpa`|上述注意力增加每个head共享的G/g/红灯关系偏置|66700|

两个注意力组的Query均包含原候选相位嵌入和原GRU记忆，因此`movement_attn`并不是“不知道相位”，它只是不使用额外关系偏置。`phase_pool`让同一组Q/K/V参数参与池化和MLP计算，没有通过闲置参数虚报参数量；它是近等容量的另一种计算方式，并非与注意力数学等价。

## 交通适配及边界

1. 新分支直接读取原始`[Movement,8]`物理归一化观测，编码为64维token，4个head；不从已汇聚全局向量拆分伪token。原GRU时序路径保留。
2. 候选相位—Movement关系取已有1/0.5/0编码，对应G/g/红灯。红灯保留可见，Padding单独从真实拓扑确定；不能用当前车辆数为0判断Padding。
3. 三组都按同一进口车道的Movement数量作反重复权重修正。注意力logits减去该数量的对数；池化权重除以该数量。这是共享进口车道的加权修正，不是获取了真实转向流量，也不是完整共享车道交通模型。
4. 池化对照固定权重为G=1、g=0.5、红灯=0.25，再归一化。它是预先声明的控制设定，不表示g真实服务能力固定减半。完整MPA的三类偏置初始为0，可学习，没有强制G必须比红灯更受关注。
5. 残差为`0.25*tanh(output(MLP(context+query)))`，输出投影单独零初始化；初始策略完全保持原Unicorn。没有再叠加零初始化标量门控，避免双重零初始化阻断学习。0.25限制特征每维增量，不是动作概率变化保证。
6. 新参数位于`actor_network.mpa`，加入原Actor Adam和原Actor梯度裁剪；Critic、原Actor其余结构及所有原生损失保持不变，没有新增辅助损失或私有学习器。
7. 静态Movement有效性和重复数量由各自环境构造，不写进模型持久buffer；在原模型输入/相位schema兼容时，仍可改变路口数量。新增分支的对齐重排检查不代表整个原Unicorn具有重排不变性。
8. G/g/红灯偏置不是完整冲突图；注意力权重也不是因果解释。后续不得仅凭热力图或参数量增加宣称交通性能改善。

## 长训练：手动执行

在 **Unicorn-main根目录**执行：

```bash
.venv/bin/python -B -u tests/mpa_lab/run.py --methods unicorn phase_pool movement_attn mpa --until 300
```

默认study为`tests/mpa_lab/results/screen_v2/`，默认顺序运行。每次可自选1—4个方法；不必凑齐四组。需要同时启动候选时可用：

```bash
.venv/bin/python -B -u tests/mpa_lab/run.py --methods unicorn phase_pool movement_attn mpa --until 300 --parallel 4
```

基线复用成功时，实际只新增训练三个候选，共900轮全局更新、180个完整验证episode。已有基线不重新训练，也不会从其300轮模型初始化MPA：**三个候选均从0开始**。

同study最多两组同时采样，每组保持6Workers；GPU更新和CPU验证分别一次一组。每组独立Ray实例，512MiB对象存储，不连接已有Ray任务，不执行全局进程清理。**锁只在本study内共享，不与其他框架共用。若交通预测等其他长训练仍在跑，请先安排好资源，不要默认同时给两套框架都开parallel 4。**

## 正式训练协议及基线复用

默认device=cuda、训练seed0、总预算2500匹配时，复用`tests/disppo_lab/results/screen_v2`的冻结正式源码和配置，以及其中的Unicorn基线。已有300轮基线已登记，验证ATT约414.774秒。首轮Worker0会对照原生经验buffer，观测、动作、相位等要求逐元素相同；logp、GAE及目标允许`atol=rtol=1e-6`的浮点舍入误差，误差实际记录，超限即停止。

这项容差仅用于初始化复用检查。本次单线程CPU完整回放相对既有正式采样，logp/GAE/目标最大差分别约2.38e-7/4.77e-7/9.54e-7，动作、观测及其他原生输入完全相同；没有把随机策略或明显交通差异放宽为可比。

保留正式6Workers、3600秒采样、六次Actor/六次Critic优化；每50轮用10个验证交通种子2000、2100、…、2900，policy seed2026，3600秒验证，按平均ATT选best。Ray采样沿用冻结参数的14线程策略；主进程限制OpenMP线程，不修改原采样协议。

`--until 300`是累计阶段终点，学习总预算仍2500。首次可用`--budget`改变总预算，但其后不可更改。若设备、训练seed、源码或配置不匹配，应建新study并训练其自身基线，例如：

```bash
.venv/bin/python -B -u tests/mpa_lab/run.py --study tests/mpa_lab/results/seed1 --seed 1 --methods unicorn phase_pool movement_attn mpa --until 300 --parallel 1
```

显式`--no-reference`只能用于首次建立不复用的study；已冻结study不会因该参数悄悄切换对照。源文件、插件、协议和阶段检查点均有哈希，不能直接修改归档源码后混入旧实验。

## 续训与汇总

例如只让两个候选从300继续到600：

```bash
.venv/bin/python -B -u tests/mpa_lab/run.py --methods movement_attn mpa --until 600 --parallel 2
```

复用原训练的模型、原生Adam（包括新增Actor参数组）、根进程/Worker随机状态、SUMO种子、选模历史和方法计数。最近检查点自动恢复；未提交的更新重做。每100轮及指定终点保存完整阶段状态，验证best另有完整恢复点。

如果对照只有300轮，600轮比较前应先在原框架续训它：

```bash
.venv/bin/python -B -u tests/disppo_lab/run.py --methods unicorn --until 600
.venv/bin/python -B -u tests/mpa_lab/run.py --methods unicorn --until 600
```

汇总对应阶段：

```bash
.venv/bin/python -B tests/mpa_lab/analyze.py --until 300
```

输出`results/screen_v2/reports/300/report.md`、`report.json`。不对不完整阶段自动下结论。

## 收集的数据

已增加针对MPA机制的完整诊断，详见[指标、采样频率与分析计划](TELEMETRY.md)。默认新版目录为`results/screen_v2/`；保留原`screen_v1`，不混合两版协议。此次扩充前尚未启动MPA候选训练，没有浪费300轮。

- `training.jsonl`：保留原PPO/VAE损失和交通/资源汇总，新增六个Actor epoch的同ISR策略敏感性（关MPA/去关系偏置/均匀注意力）、分支实际参数变化、模块梯度、残差饱和、head/相位多样性及按类别数量修正的注意力富集比。
- `attention_traces/`：Worker0第1轮及每25轮，保存原始Movement、实际动作、四组策略分布、注意力及同周期交通后果；全head每12决策稀疏保存float16，head均值每决策保存。`layout.json`提供路口/Movement/相位/列名映射。
- `physical_profiles/`：同频率实际进口道驶出、teleport、排队、黄灯、绿灯及库存守恒账本。其他Worker仍用轻量汇总。
- `traces/`：原完整经验buffer、VAE mu/logvar、车道状态、动作及逐秒需求账本，保持旧框架第1轮/每100轮频率。
- `train/validation/update_*/data/metrics.json`和`traffic/`、`attention/`：10个验证种子全部保留交通/物理/策略敏感性记录；按高下游占有率、上游排队、方向不均衡和实际切相/保持分组并记录样本数。
- `reports/<轮数>/report.*`：best/最近验证、逐种子交通差值、最差20% ATT、逐轮机制曲线及加权条件汇总。旧基线没有的新物理字段明确留空，可通过可选零更新回放补齐，无需重训基线。
- `stages/<轮数>/full.pkl`、`final.pkl`、`best_att.pkl`：完整恢复状态、阶段最终权重及截至该阶段的验证best。

分析先比较“池化分支是否有益”，再比较注意力及关系偏置的增量。需要同时检查ATT、完成量、总等待、入网等待和teleport。小训练loss、非均匀注意力、非零残差只证明模块有作用，不证明交通收益。300轮是开发筛选，保留者再续训并增加训练种子/独立场景。

另行冻结评测（较长，本轮未启动）：

```bash
.venv/bin/python -B -u tests/mpa_lab/evaluate.py --methods unicorn phase_pool movement_attn mpa --until 300 --endpoint best_att
.venv/bin/python -B tests/mpa_lab/analyze.py --until 300
```

复用原评测器；Unicorn基线评测在其原study保存，其余在本study。默认既有评测种子1000—1900、policy seed21，不能叫作全新最终保留测试集。`--endpoint final`可检查最后一轮，`--device cpu`须显式声明，不能与CUDA结果当作严格复现混用。

## 已完成的零训练检查

```bash
.venv/bin/python -B tests/mpa_lab/check_unit.py
.venv/bin/python -B -u tests/mpa_lab/check.py --output tests/mpa_lab/results/checks_manual --validation
.venv/bin/python -B -u tests/mpa_lab/check.py --output tests/mpa_lab/results/full_manual --full
```

结果目录必须新建，重复运行请指定新的`--output`，避免覆盖证据。

- `results/unit_checks.json`：单token限制、零残差、Padding/非法相位、红灯可见及G/g区分、新分支重排对齐、重复token修正、非零投影下有限且非零梯度、原生参数/RNG不变、优化器注册、模型和合成非空Adam状态恢复、参考浮点容差及动作变动拒绝检查；非零残差下开关诊断，输出、梯度和随机状态逐元素相同。
- `results/telemetry_checks_v2/checks.json`：四组各2个Worker、150秒真实采样；原生六次Actor和六次Critic前向/反向，**禁用全部optimizer.step，实际更新0次**；四组初始轨迹及10个原生buffer一致；各组再用原正式验证器运行600秒，初始指标相同、注意力正常导出。
- `results/telemetry_full_v1/checks.json`：Unicorn与MPA各1条完整3600秒采样，240个决策，权重未更新、动作及原生buffer/逐秒账本一致；覆盖174次teleport的初始拥堵场景。这里的交通数字不是训练后候选成绩。新增物理采集与旧版无该采集回放也逐元素一致，另见`results/telemetry_integrity.json`。

本轮没有执行任何真正的PPO参数更新、300轮训练或GPU长训练。检查覆盖零更新文件往返、合成非空Adam恢复；**未声称已完成真实训练后“连续训练vs中断续训”的数值一致性实验**。恢复功能复用旧框架已审计的正式完整检查点流程。

## 扩展新候选

在`plugins/`新增方法文件。例如同架构的不同宽度可声明：

```python
from lab_method import MpaMethod
class Method(MpaMethod):
    name = 'mpa_small'
    mode = 'mpa'
    config_overrides = {'dim': 32}
    SPEC = dict(name=name, mechanism='MPA dim=32; otherwise unchanged')
```

然后用自选`--methods mpa_small`启动，插件会单独冻结，不改旧case。改变公共计算核心应建立新study；保留已有实现及输出，不能把修改后的算法继续记作同一个候选。普通配置扩展无需重写训练、验证和恢复流程。

## 已训练模型的路径拆分（零训练、零仿真）

`path_probe.py`直接加载冻结原生Actor与已训练分支，读取已有验证观测序列和静态相位/几何张量；保留完整GRU历史，在同一次ISR采样下分别检查Query直通、Movement内容和tanh局部导数。不修改已冻结训练核心或检查点，不重复均匀注意力/去关系偏置策略测试。

```bash
.venv/bin/python -B -u tests/mpa_lab/path_probe.py --output tests/mpa_lab/results/path_probe_manual
```

默认检查三组各自的best：phase_pool为200轮，其他两组为300轮，各自10条240决策验证轨迹。`--endpoint final`可显式改为阶段末；`--methods`可选部分组，`--traffic-seeds`可选已有种子的子集，`--probe-seed`仅改变离线ISR探针随机流。输出必须使用新目录，不覆盖证据。当前脚本核验本实验Grid5×5静态几何，换路网需先审查元数据对齐。

本次完整结果位于`results/path_probe_v1/`，另一条ISR探针流复核位于`results/path_probe_rng_v1/`；两者均0次PPO/optimizer更新。报告仅为冻结状态上的计算路径诊断，不能将移除路径后的策略变化直接解释为闭环交通改善。详细每种子统计、重构/RNG/参数/JVP检查见JSON；摘要见各目录`report.md`。

记录包括Query/Movement聚合/选择性分量RMS、Value token离散比、残差饱和比例、tanh方向导数衰减、动态交通清零/置乱的策略TV和贪心改变次数、高队列条件统计。只保存标量汇总，不复制模型、轨迹或仿真文件。
