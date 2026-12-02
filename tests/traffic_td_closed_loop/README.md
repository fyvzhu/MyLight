# 冻结Unicorn的3600秒闭环残差诊断

本目录只做离线解析求解与推理评测，不做PPO训练，不修改正式算法或旧实验源码，不操作已有训练终端。每条轨迹在独立CPU进程中复用旧冻结源码的原生Evaluator、相位执行、TripInfo和指标计算。

本轮20条整场评测已完成，结果在`results/closed_diagnostic_v1/`，中文分析见其中`analysis_zh.md`。两个候选ATT均比原Unicorn高约25%，当前接入方式未通过闭环筛选，不建议直接追加300轮训练。

## 本轮协议

- 冻结Unicorn：`tests/isr_traffic_diagnostics/results/pilot_grid5x5_v1/cases/baseline_seed_0/stages/300/best_att.pkl`。
- 冻结预测器：复原上一轮相同训练数据、核与正则的解析解，不重新训练Actor或ISR。导出预测器在旧36个独立检查状态上与原输出的误差小于1e-12。
- A：原观测预测15秒后剩余队列；B：movement历史与下游接收特征预测15秒区域排队成本。另保留仅相位/几何信息的压力残差对照。
- 概率残差：`p_new = (1-lambda)*p_Unicorn + lambda*one_hot(recommended_phase)`。`lambda <= 0.2`，每次决策至少保留80%的原策略概率，概率分布的总变差不超过lambda；由原生Categorical采样。
- 前60秒使用原Unicorn以积累完整因果历史。之后每15秒重新预测。预测器只读当前及过去状态，没有分支真值或未来车辆信息。
- 残差强度只用65001—65008训练种子的嵌套分组交叉拟合确定；各外折选核时不使用该外折标签。上一轮65009—65012不用于调强度。
- 新开发评测种子65101—65104，均完整3600秒，policy seed=21，每个episode初始化一次、各算法一致。最终保留74001—74010不使用。
- 五组：原Unicorn、压力规则、相位/几何残差、A、B。CPU单线程、低优先级、依次运行，无CUDA与Ray。此为新的CPU开发协议，不能把绝对值直接当成历史CUDA正式评测的严格复现。

## 必须区分严格校准与非零诊断

`results/closed_v1/`保留严格校准：只在交通护栏通过的强度中选预期区域成本最低者。三个预测器的所有非零强度都略增训练分支的预期teleport，因此严格校准均得到lambda=0。这是负面结果，不能隐藏或称为非零方案已通过校准。

为完成实际干预检验，另设`results/closed_diagnostic_v1/`，只按同一批训练数据的预期区域排队成本选强度，保留严格护栏失败标记，不修改或放宽原记录。三组均选择lambda=0.2；该选择在查看65101—65104结果前固定。它是明确标注的探索性非零诊断，不能当成已通过严格校准的方案。

两个study共享相同预测器文件的硬链接，避免重复拟合。严格lambda=0等同于原Unicorn，不反复运行无意义的重复组来冒充机制测试。

## 已做代码正确性检查

- `check.py`：全部108个已保存状态的部署特征与原离线输入逐项完全一致；压力评分一致；lambda0为原概率对象；混合后归一化和总变差界成立。
- 完整3600秒零残差：seed65001的240×25动作矩阵及3600×56逐秒计数，与原缓存Unicorn完全一致，结果在`closed_v1/episodes/zero_check/traffic_65001/`。
- 非零运行检查：seed65002，仅用于代码可运行与概率边界检查，不用于调强度，结果在`active_check_v1/`。
- 每条正式诊断episode均检查原模型内存权重、检查点文件、预测器文件不变，CUDA未初始化，完成TripInfo数量与逐秒到达数一致。

## 命令

本轮由助手执行，无需用户再启动。若要复现，请使用新输出目录，不覆盖已完成证据。在Unicorn-main根目录运行：

```bash
.venv/bin/python -B tests/traffic_td_closed_loop/check.py

# 严格训练种子校准与导出
.venv/bin/python -B -u tests/traffic_td_closed_loop/prepare.py --output tests/traffic_td_closed_loop/results/manual_strict

# 单独保留“未过严格护栏”的非零诊断协议
.venv/bin/python -B -u tests/traffic_td_closed_loop/diagnostic.py --source tests/traffic_td_closed_loop/results/manual_strict --output tests/traffic_td_closed_loop/results/manual_diagnostic

# 完整20条3600秒轨迹；已完成episode会跳过，可在同一study继续
.venv/bin/python -B -u tests/traffic_td_closed_loop/run.py --study tests/traffic_td_closed_loop/results/manual_diagnostic
.venv/bin/python -B tests/traffic_td_closed_loop/analyze.py --study tests/traffic_td_closed_loop/results/manual_diagnostic
.venv/bin/python -B tests/traffic_td_closed_loop/diagnostics.py --study tests/traffic_td_closed_loop/results/manual_diagnostic
.venv/bin/python -B tests/traffic_td_closed_loop/verify.py --study tests/traffic_td_closed_loop/results/manual_diagnostic
```

若episode失败，先保留其日志与部分目录，再用新目录重试；程序不会悄悄覆盖部分仿真结果。它只管理自己的推理子进程，不使用ray stop、pkill或其他全局进程清理。

## 输出与分析

- `plan.json`：预先固定的新种子、方法、随机数、干预、代码哈希与完整episode判据。
- `calibration.json`：嵌套训练种子划分、各强度的预期交通后果、严格/诊断强度及护栏失败标记。
- `heads/*.npz`：冻结核模型；`export_checks.json`：旧36状态输出等价检查。
- `episodes/<method>/traffic_<seed>/data/metrics.json`：原生ATT、AWT、AQL与完成车辆等指标；原生CSV和TripInfo保留。
- `result.json`：pending、未完成需求、二者车辆秒、teleport、概率改变量、特征超出训练最小/最大范围的比例及权重检查。
- `trajectory.npz`、`decisions.json`：实际动作、逐秒计数和逐次残差诊断。
- `report.md`、`report.json`：各组均值、标准差、逐种子差值和交通代价检查。

完整episode开发筛查：平均ATT下降、至少3/4种子ATT下降超过1秒，完成量/入网等待/总未完成需求车辆秒容差0.5%，teleport不增加；同时看相位/几何对照归因。非零诊断本身未通过原严格训练teleport校准，报告始终保留这一事实。四个开发种子、一个策略seed和一个冻结训练seed不足以支持论文最终优越性或显著性结论。ATT仅覆盖完成车辆，必须结合pending、完成量和teleport读。

局部概率界也不能理解为整个路网只改变20%：25个路口同时、每15秒反复干预，会改变联合控制与后续状态分布。原离线标签只改变一个路口的首动作，其他路口和后续仍沿Unicorn；它与这里的联合闭环并非同一个控制条件。闭环结果必须独立验证，不能从局部regret直接推导。
