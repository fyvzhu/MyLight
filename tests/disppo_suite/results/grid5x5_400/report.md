# DisPPO 400 轮筛选结论

状态：promising_for_2500_confirmation
建议进入 2500 轮确认的方案：disppo
观察到 ATT 最低的 DisPPO 方案：disppo（不自动代表通过门槛）

|方法|ATT/s↓|AWT/s↓|Queue↓|到达流率↑|最差20%种子ATT↓|
|---|---:|---:|---:|---:|---:|
|baseline|501.941|262.532|1.7784|0.99509|534.694|
|scalar_td_lambda|454.524|240.721|1.5868|0.97654|511.291|
|disppo|413.040|208.768|1.4243|1.00691|423.740|
|disppo_candidate|432.877|222.092|1.5103|1.00848|461.272|

A→B：仅改变 Critic 目标后，ATT 相对变化 -9.45%。
B→C：完整分位数表示及损失组合的 ATT 相对变化 -9.13%。
上述读数只针对本次筛选，不能单独归因于某个分位数头或证明退化原因。
已有模型的退化复现与定位见 [重复评测报告](repeated_evaluation/report.md)。

## 候选通过条件

- disppo：ATT_at_least_1_percent_better_than_baseline=True, mean_completion_not_lower_than_baseline=True, each_seed_completion_within_2_percent=True, queue_within_1_percent=True, worst20_ATT_within_2_percent=True, each_seed_ATT_within_10_percent=True
- disppo_candidate：ATT_at_least_1_percent_better_than_baseline=True, mean_completion_not_lower_than_baseline=True, each_seed_completion_within_2_percent=True, queue_within_1_percent=True, worst20_ATT_within_2_percent=True, each_seed_ATT_within_10_percent=True, ATT_at_least_1_percent_better_than_current_DisPPO=False, completion_within_half_percent_of_current_DisPPO=True

推荐仅依据独立开发评测种子下相同 best_att 规则的结果；正式保留测试种子未使用。
只有一个训练种子。400 轮筛选不能保证 2500 轮有效；需要同预算基线、完整 DisPPO 和候选确认。
标量 TD(λ) 是解释收益来源的对照，不冒充 DisPPO 改进。
诊断中的价值样本误差含回报噪声，梯度探针为单 Worker，不能单独证明退化原因。
