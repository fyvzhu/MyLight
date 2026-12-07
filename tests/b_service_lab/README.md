# 独立重构B：本周期有效放行

原B的代码、已有训练、检查点和输出全部保留。本目录是新增的独立候选`b_service`，
复用原A–F实验的冻结正式源代码、原B传感/全网账本和训练生命周期，不重训Unicorn或原B。
正式项目代码、旧实验目录和其他终端不受修改。

## 机制

1. 当前唯一进口车道排队与移动来车；在线观测“进入连接道路→抵达末50米”的时间，
   用历史样本数、离散程度及仍未抵达的超龄车辆降低不可靠的远处到达估计。
   近停止线已观测到的移动来车独立处理；不因远处预测不可靠而抹掉当前排队。
2. 对每个候选相位按原15秒执行周期，扣除切相时实际发生的5秒黄灯；首次动作/保持相位不扣。
3. 估计接收车道空间，并结合最近30秒真实出流与下游当前绿灯估计后续排空。
   不读取下游未来动作，不按静态占有率硬屏蔽任何合法相位。
4. 进口车道总放行能力与出口车道接收空间各有唯一预算，防止多个movement重复计数。
   默认饱和率0.5veh/s/lane、足迹7.5m，转向采用等概率目的车道先验；都是冻结的物理代理参数，
   不声称准确刻画共享车道头阻塞、真实转向率或未来绿灯。
5. 12维候选相位服务量（有效放行、剩余需求、竞争需求、接收空间、可靠性等），
   通过共享小分支生成`0.5*tanh(readout)`的有界logit修正。
   末层零初始化，初始概率与原Unicorn相同；初始化不改变CPU/CUDA基线随机流。
   UTR/GRU/ISR、原Critic、奖励和PPO保持原样。原B6仍记录，供后续归因，不直接再次堆入Actor。

此实现增加了当前及相邻整条车道的车辆位置/速度测量需求，相比原基线存在额外观测。
因此将来有收益也不能直接归因为网络结构优越；需要后续同信息对照。
有效放行和可靠性都是因果代理，并非已校准的反事实预测。短程检查不证明交通效果。

## 先训练300轮

在`Unicorn-main`根目录：

```bash
.venv/bin/python -B -u tests/b_service_lab/run.py \
  --study tests/b_service_lab/results/service_v1 --until 300
```

默认CUDA、训练种子0、6个Worker、单次3600秒；只训练新增`b_service`，从0开始。
每轮打印采样/更新/验证/提交进度、奖励、best ATT；每10秒显示心跳及Worker0采样秒数。
不用给旧B或Unicorn命令。本次不会启动DisPPO方案。

正式协议与现有项目一致：每50轮验证，交通种子2000、2100、…、2900，策略种子2026，
平均ATT选择best_model；最终评测种子1000、1100、…、1900，策略种子21。
沿用正式Categorical概率采样；每组验证/评测只初始化一次策略随机流，然后按种子顺序连续执行。
候选额外分支与观察之外，不改变原15秒控制周期、PPO更新次数、六Worker或交通需求。

创建study时严格核对当前完整config与参考实验，仅允许训练总预算及评测checkpoint路径不同。
运行后冻结源码、配置、设备、seed与总预算2500；恢复使用本study自己的归档，不会动态套入新代码。

## 中断恢复、继续600或1500轮

中断后原样重跑同一命令：

```bash
.venv/bin/python -B -u tests/b_service_lab/run.py \
  --study tests/b_service_lab/results/service_v1 --until 300
```

继续累计到600轮：

```bash
.venv/bin/python -B -u tests/b_service_lab/run.py \
  --study tests/b_service_lab/results/service_v1 --until 600
```

直接训练或继续累计到1500轮：

```bash
.venv/bin/python -B -u tests/b_service_lab/run.py \
  --study tests/b_service_lab/results/service_v1 --until 1500
```

`--until`是累计目标，不是新增轮数；不超过固定预算2500。
恢复包含Actor/Critic、优化器、根进程/每个Worker随机数及选模状态；检查点默认每50轮保存，
意外中断最多回退尚未提交的49轮；请求终点也会提交。`committed`显示可靠恢复位置。
同一case已运行时会拒绝重复启动；清理仅针对本命令创建的子进程组，绝无`ray stop`或全局pkill。
原B权重形状与新分支不同，不支持把原B的1500轮检查点冒充新候选的同一次恢复。

## 评测和汇总

300轮结束后：

```bash
.venv/bin/python -B -u tests/b_service_lab/evaluate.py \
  --study tests/b_service_lab/results/service_v1 --until 300 --endpoint best_att

.venv/bin/python -B tests/b_service_lab/analyze.py \
  --study tests/b_service_lab/results/service_v1 --until 300 --endpoint best_att
```

后续改为相应600/1500；`--endpoint final`可评估终点模型。
报告在`results/service_v1/reports/<轮数>/<endpoint>/report.md`及JSON。
仅读取原`traffic_suite/results/screen_v1`的同预算Unicorn/原B输出，检查设备、种子与策略协议。
缺少同预算参考评测时明确留空，不自动重训，不拿1500轮结果冒充300轮对照。
验证指标参与选模，不混作独立最终评测；多个独立训练种子仍是后续稳定性验证所需。

## 保存的数据

- `cases/b_service/training.jsonl`：每轮6个Worker车辆账、入网等待/未完成车辆秒、完成量、teleport、
  排队、最长等待、切相；预测放行与实际进口车道过线量的误差/偏差；queued、接收受限、
  低可靠性及切相分组误差；匹配行程数、未完成匹配数、超龄数量；原生十项训练指标、
  价值误差、首次optimizer.step前的Ratio/KL/TV、残差大小/饱和率/梯度。
- `traces/`：第1轮及每25轮Worker0完整决策轨迹；所有候选的服务特征/预测、真实执行结果、
  原B6、原始观测、策略、VAE及PPO buffer。预测和结果严格分开，真实未来结果仅供诊断。
- `train/validation/update_*/`与`evaluations/`：每个交通种子的正式ATT/AWT/AQL等指标及同样的交通诊断。
- `stages/<N>/`：完整恢复状态、阶段终点与按ATT筛出的模型。
- `console.log`、`progress.json`：日志与进度。详细数据采样不会消耗策略随机数。

到达诊断指进入末50米，放行诊断指实际驶离进口道路；同边变道不算出流。
teleport起始/结束车辆不参与到达匹配及过线标签，另报teleport。慢车删失只降低经验可靠性，
不能宣称从根本上消除了删失偏差；等概率转向代理也可能与真实车道过线量不一致。
这些限制会在后续分析中保留，不能用预测误差下降替代ATT改善。

## 已完成的检查

见[CHECKS.md](CHECKS.md)。新代码14项单元检查、原框架41项检查（2项跳过）；
最终代码的真实SUMO短训练、分段恢复、私有Ray、600秒推理及六Worker完整更新尺寸检查已完成。
正式300/1500轮由用户手动运行。

复核可用新输出目录执行：

```bash
.venv/bin/python -B -m unittest discover -s tests/b_service_lab -p 'test_*.py'
.venv/bin/python -B -u tests/b_service_lab/check.py \
  --output tests/b_service_lab/results/check_new
```
