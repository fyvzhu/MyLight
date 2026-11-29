# DisPPO 400 轮筛选结论

状态：no_supported_candidate
建议进入 2500 轮确认的方案：暂无符合预设条件的方案
观察到 ATT 最低的 DisPPO 方案：disppo（不自动代表通过门槛）

|方法|ATT/s↓|AWT/s↓|Queue↓|到达流率↑|最差20%种子ATT↓|
|---|---:|---:|---:|---:|---:|
|baseline|272.661|144.952|0.8342|0.10333|272.661|
|scalar_td_lambda|272.661|144.952|0.8342|0.10333|272.661|
|disppo|272.661|144.952|0.8342|0.10333|272.661|
|disppo_candidate|272.661|144.952|0.8342|0.10333|272.661|

## 候选通过条件

- disppo：ATT_at_least_1_percent_better_than_baseline=False, mean_completion_not_lower_than_baseline=True, each_seed_completion_within_2_percent=True, queue_within_1_percent=True, worst20_ATT_within_2_percent=True
- disppo_candidate：ATT_at_least_1_percent_better_than_baseline=False, mean_completion_not_lower_than_baseline=True, each_seed_completion_within_2_percent=True, queue_within_1_percent=True, worst20_ATT_within_2_percent=True, ATT_at_least_1_percent_better_than_current_DisPPO=False, completion_within_half_percent_of_current_DisPPO=True

推荐仅依据独立开发评测种子下相同 best_att 规则的结果；正式保留测试种子未使用。
只有一个训练种子。400 轮筛选不能保证 2500 轮有效；需要同预算基线、完整 DisPPO 和候选确认。
标量 TD(λ) 是解释收益来源的对照，不冒充 DisPPO 改进。
诊断中的价值样本误差含回报噪声，梯度探针为单 Worker，不能单独证明退化原因。
