# 传播信息与风险信用短程诊断

本轮已完成结果见 [中文总报告](results/summary_v1/report.md)。

只使用冻结Unicorn检查点；没有PPO训练、没有新风险策略训练。B的信息探针进行了少量监督岭拟合，不能称为完全零拟合，也不能视作新控制器。代码仅在本目录；复用已有冻结源快照，未修改正式实现或既有训练目录。

## 已完成

- B：6个新开发交通种子910001—910006，每种子3600秒；完整原始观测、完整GRU、B输入、真实来车/放行事件与逐秒含入网等待成本。
- B探针：整交通种子留一；固定ridge=1，训练折标准化；15/30秒到达与实际放行预测；覆盖范围、拥堵/畅通、后期分组。
- 风险1：4个种子×3处状态×5个相位×6次策略噪声重复，外加无干预对照；120秒续行并统计60秒成本。Linux libsumo fork复刻内存状态，未使用XML恢复。
- 风险2：枚举MDP中增广累计成本与冻结阈值的效用梯度检查。未声称真实交通收益。
- 12处fork重复、父进程续行均exact；4个父轨迹与B采集动作及全局逐秒成本也exact。
- 28项合成单元测试通过。

输出路径拥有保护：拒绝覆盖已存在的采集/分支目录。数学JSON只允许显式保存至本目录results/math.json。

## 运行命令

在Unicorn-main根目录，单线程CPU运行，不使用GPU或Ray。下面使用新的v2路径，仅供需要复现时执行；已有本轮结果不必重复采集。

```bash
.venv/bin/python -B -m unittest discover -s tests/traffic_risk_followup -p 'test_*.py'

.venv/bin/python -B -u tests/traffic_risk_followup/collect_b.py \
  --output tests/traffic_risk_followup/results/b_v2

.venv/bin/python -B tests/traffic_risk_followup/analyze_b.py \
  --input tests/traffic_risk_followup/results/b_v2 \
  --output tests/traffic_risk_followup/results/b_analysis_v2

.venv/bin/python -B tests/traffic_risk_followup/risk_math.py

.venv/bin/python -B -u tests/traffic_risk_followup/risk_branches.py \
  --output tests/traffic_risk_followup/results/risk_v2 --alpha 0.2
```

采集/分支不是训练框架；没有“恢复至下一训练轮”的语义。若中断，保留部分证据并选择新输出目录重跑；不要把部分输出当完成结果。`summarize.py`专用于本轮v1完整数据，拒绝覆盖已有summary_v1，直接阅读报告即可。

## 数据解释

事件行s计(s,s+1]。决策t的未来h秒目标使用[t:t+h]，不足完整窗口不纳入。到达=进入进口道路最后50米，放行=驶离进口道路；同边变道不重复计数。lane服务映射去重，不把多个movement对同lane重复相加。

NPZ lag_pairs仅包含有上游连接的道路；all_lag_pairs另保留全部道路。lag_pairs列为entry_time,arrival_time,全边自由流秒数,入边到末50米的自由流秒数,entry_queue,entry_occupancy。JSON的lag_pairs字段为全部道路配对数，正式分析matched_count按NPZ中connected配对计数。原生summary.traffic_seed字段可能是默认1；文件名及外层seed才是传入SUMO实际种子。

teleport-start排除；本轮teleport-ending重现未单独标记，少量伪短匹配已做剔除敏感性检查。删失慢车不能忽略，因此时延仅是匹配车辆的条件分布。原始观测保留全部movement，而非只保留所选相位平均状态。

风险成本是每秒 departed-arrived+pending；覆盖边界等待，teleport另外统计。风险alpha表示上尾概率质量。只有三次留出重复时，alpha=.2的尾部值就是最大值，不能解释成可靠CVaR。控制动作造成后续轨迹分歧后，CRN只保证相同策略随机流与初始SUMO RNG，不能保证每辆车逐项消耗完全相同的随机数。

所有种子均属新的开发诊断数据；本轮没有正式最终ATT比较，也不能把短窗选相、数学检查或监督预测增益视作新策略已超过Unicorn。
