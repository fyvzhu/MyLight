# 交通控制周期后果：冻结分支与离线预测

这是交通TD方向的独立短程测试，不修改正式训练代码，不更新Unicorn权重，不启动PPO训练。复用已有 `traffic_phase_branches` 的冻结分支采集与 `traffic_phase_offline` 的核岭回归/指标代码，在此扩展movement级历史、下游接收、切相时间及短程后果标签。

本轮已完成：采集在 `results/mechanism_v1/`，离线结果在 `results/offline_v1/`，中文分析见 `results/offline_v1/analysis_zh.md`。两个15秒候选通过预设开发筛选，但没有进行新策略整场闭环评测或证明ATT改进。

## 固定实验

- 原模型：旧ISR实验第300轮阶段选出的Unicorn与Free Nats模型。主轨迹及分支后续控制均沿冻结Unicorn。
- 新开发交通种子65001—65008用于拟合与内部选参；65009—65012用于独立检查。原74001—74010最终保留种子不使用。
- 每条主轨迹完整3600秒，在900/1800/2700秒各取普通排队、高排队、接收受限代理三个不同路口。共108个局部状态、540个首相位分支；其中独立检查为4条交通轨迹、36个状态。
- 每个相位只改变本路口首个15秒动作，其他路口和之后动作不干预。记录15/30秒后果。重复参考分支、与不中断主轨迹的动作及逐秒计数必须完全一致。
- CPU单线程、降低进程优先级、无CUDA、无Ray；只管理自己创建的短程子进程，不操作其他训练终端。

## 新采集内容

每15秒保存movement配对的入口/出口排队、入口15秒ETA到达代理、下游剩余空间/车辆容量、入口车尾代理、出口运动到达代理和下游当时绿灯；快照保留当前及过去15/30/60秒的值。它们是车道量按movement配对，不是已确认的实际转向流量，ETA也不是未来到达真值。

候选相位特征包含相位权重、保持/切相、实际黄灯长度，以及排队×接收空间、到达×接收空间、排队×车尾等交通耦合量。未来分支补充实际绿灯秒数、终点本路口/区域队列和聚合放行数。

## 离线拟合与对照

输入组固定为公共相位/几何、原观测、原ISR、Free Nats ISR、原观测加movement到达历史、再加入下游接收空间与耦合特征。公共相位信息始终保留，避免把固定相位偏好算成表征创新。

同一个核预测器输出相位间的区域排队成本、终点队列、放行量差异；三个输出独立求解，共用核不等于训练出了多任务表征。主选择器最小化预测区域成本，补充选择器最小化预测终点队列。主结果用15秒预测器选动作并固定动作，在15/30秒评价；另外拟合的30秒预测器只作补充比较，不混为主延伸结果。主方法在训练数据标定的负压力成本基础上学习残差，原观测另有直接预测对照。

仅65001—65008的四组双种子内部验证选择线性/RBF核和正则强度。独立检查标签不参与拟合和选参。冻结脚本和筛选规则的记录在 `analysis_registration.json`。

无需拟合的对照包括原Unicorn、Free Nats的最大概率相位、原压力规则、保持当前相位、旧简单排队近似，以及两条预先固定的规则：

- 切相压力：压力评分乘以候选动作实际可用绿灯时长。
- 接收与切相压力：movement加权的“入口排队×下游剩余空间比例−出口排队”，再乘可用绿灯时长。

这两条规则只是本轮低成本归因对照，不声称为新的研究算法，也不能通过本轮局部分支结果断言整场策略有效。

`screening.json`在确认场景分析前固定：主指标15秒；学习方法需比压力、公共相位残差及两条固定交通规则的均值至少好5%，且四个独立检查种子至少三个比压力好超过1车辆秒；pending、总未完成、全网排队、完成量和放行量的均值偏移容差0.5%，teleport不增加。这只是开发筛选条件，不是统计显著性或论文最终标准。

## 命令

在Unicorn-main根目录运行。已完成的目录不可覆盖，需要重做时使用新目录，并在离线命令传入同一个study。

```bash
# 因果历史、解析求解器、确认数据隔离及切相行为检查
.venv/bin/python -B tests/traffic_td_mechanism/check.py

# 冻结分支采集：零PPO更新，需要数分钟以上；本轮由助手执行
.venv/bin/python -B -u tests/traffic_td_mechanism/collect.py --output tests/traffic_td_mechanism/results/manual_collection

# 少量离线监督拟合：不运行交通仿真
.venv/bin/python -B -u tests/traffic_td_mechanism/offline.py --study tests/traffic_td_mechanism/results/manual_collection --output tests/traffic_td_mechanism/results/manual_offline

# 主延伸检查：固定15秒预测器选出的动作，观察同一动作到30秒
.venv/bin/python -B tests/traffic_td_mechanism/extension.py --study tests/traffic_td_mechanism/results/manual_collection --fitted tests/traffic_td_mechanism/results/manual_offline --output tests/traffic_td_mechanism/results/manual_offline/same_action_extension.json

# 仅用真值检查理想选择的交通代价取舍；不用于选择预测模型
.venv/bin/python -B tests/traffic_td_mechanism/audit.py --study tests/traffic_td_mechanism/results/manual_collection --output tests/traffic_td_mechanism/results/manual_offline/oracle_audit.json
```

## 输出与局限

`plan.json`为采集计划；`collected/`包含逐状态分支、原观测/ISR、movement历史、逐秒计数、一致性检查；离线目录包含`protocol.json`、`models.json`内部选参、`predictions.json`逐状态预测和动作。`same_action_extension.json`为固定15秒动作的15/30秒主结果；`report.json`、`report.md`是分别拟合不同预测时域的补充对比。`oracle_audit.json`使用未来真值给出局部可实现上界，绝不能作为可部署策略。

本轮仍只有一个训练seed的冻结模型、一个Grid5×5和一个需求配置；4个检查交通种子也仍属开发数据。不能把540个相位当成540个独立样本；不能把选择损失下降解释为ATT下降；接收受限与车尾均为代理，未单独证明回溢因果。新增movement特征还含额外可见信息，不能将其效果全部归因于网络结构。
