# Unicorn / DisPPO 六组同预算对照：每组 2500 轮

结论：candidate_requires_independent_training_seed_confirmation
候选建议：cost_constrained
四个候选分别与基线和完整 DisPPO 比较；已知退化种子不参与排名。

|方法|ATT/s↓|AWT/s↓|Queue↓|完成车辆↑|未完成↓|待插入↓|最差20%种子ATT↓|
|---|---:|---:|---:|---:|---:|---:|---:|
|baseline|431.462|229.387|1.6904|3610.9|115.1|21.0|451.148|
|disppo|388.408|202.277|1.3823|3673.3|52.7|14.9|440.846|
|congestion_weighted|376.499|188.895|1.2812|3625.8|100.2|35.3|391.125|
|mean_consistency|391.703|201.368|1.3674|3658.5|67.5|23.9|399.523|
|adaptive_scale|368.922|182.100|1.2497|3702.2|23.8|4.4|396.788|
|cost_constrained|368.087|184.802|1.2733|3714.9|11.1|1.9|391.172|

候选门槛：
- cost_constrained: eligible=True; ATT_1percent_better_than_baseline=True, ATT_1percent_better_than_full_DisPPO=True, mean_completion_not_lower_than_baseline=True, mean_completion_within_half_percent_of_full_DisPPO=True, queue_within_1percent_of_baseline=True, worst20_ATT_within_2percent_of_baseline=True, each_seed_ATT_within_10percent_of_baseline=True, each_seed_completion_within_2percent_of_baseline=True
- adaptive_scale: eligible=True; ATT_1percent_better_than_baseline=True, ATT_1percent_better_than_full_DisPPO=True, mean_completion_not_lower_than_baseline=True, mean_completion_within_half_percent_of_full_DisPPO=True, queue_within_1percent_of_baseline=True, worst20_ATT_within_2percent_of_baseline=True, each_seed_ATT_within_10percent_of_baseline=True, each_seed_completion_within_2percent_of_baseline=True
- congestion_weighted: eligible=False; ATT_1percent_better_than_baseline=True, ATT_1percent_better_than_full_DisPPO=True, mean_completion_not_lower_than_baseline=True, mean_completion_within_half_percent_of_full_DisPPO=False, queue_within_1percent_of_baseline=True, worst20_ATT_within_2percent_of_baseline=True, each_seed_ATT_within_10percent_of_baseline=True, each_seed_completion_within_2percent_of_baseline=False
- mean_consistency: eligible=False; ATT_1percent_better_than_baseline=True, ATT_1percent_better_than_full_DisPPO=False, mean_completion_not_lower_than_baseline=True, mean_completion_within_half_percent_of_full_DisPPO=True, queue_within_1percent_of_baseline=True, worst20_ATT_within_2percent_of_baseline=True, each_seed_ATT_within_10percent_of_baseline=True, each_seed_completion_within_2percent_of_baseline=True

逐种子/逐策略重复、分时段价值误差和三个选模端点见 report.json。
仍需独立训练种子确认；本次不自动使用最终保留测试集，不自动合入正式代码。
