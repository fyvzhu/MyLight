# Unicorn / DisPPO 六组同预算对照：每组 2 轮

结论：no_supported_improved_candidate
候选建议：暂无通过全部门槛的改进候选
四个候选分别与基线和完整 DisPPO 比较；已知退化种子不参与排名。

|方法|ATT/s↓|AWT/s↓|Queue↓|完成车辆↑|未完成↓|待插入↓|最差20%种子ATT↓|
|---|---:|---:|---:|---:|---:|---:|---:|
|baseline|297.344|170.443|0.8256|61.0|428.0|26.0|297.344|
|disppo|295.517|170.133|0.8261|60.0|429.0|25.0|295.517|
|congestion_weighted|297.344|170.443|0.8256|61.0|428.0|26.0|297.344|
|mean_consistency|295.517|170.133|0.8261|60.0|429.0|25.0|295.517|
|adaptive_scale|297.344|170.443|0.8256|61.0|428.0|26.0|297.344|
|cost_constrained|297.344|170.443|0.8256|61.0|428.0|26.0|297.344|

候选门槛：
- mean_consistency: eligible=False; ATT_1percent_better_than_baseline=False, ATT_1percent_better_than_full_DisPPO=False, mean_completion_not_lower_than_baseline=False, mean_completion_within_half_percent_of_full_DisPPO=True, queue_within_1percent_of_baseline=True, worst20_ATT_within_2percent_of_baseline=True, each_seed_ATT_within_10percent_of_baseline=True, each_seed_completion_within_2percent_of_baseline=True
- congestion_weighted: eligible=False; ATT_1percent_better_than_baseline=False, ATT_1percent_better_than_full_DisPPO=False, mean_completion_not_lower_than_baseline=True, mean_completion_within_half_percent_of_full_DisPPO=True, queue_within_1percent_of_baseline=True, worst20_ATT_within_2percent_of_baseline=True, each_seed_ATT_within_10percent_of_baseline=True, each_seed_completion_within_2percent_of_baseline=True
- adaptive_scale: eligible=False; ATT_1percent_better_than_baseline=False, ATT_1percent_better_than_full_DisPPO=False, mean_completion_not_lower_than_baseline=True, mean_completion_within_half_percent_of_full_DisPPO=True, queue_within_1percent_of_baseline=True, worst20_ATT_within_2percent_of_baseline=True, each_seed_ATT_within_10percent_of_baseline=True, each_seed_completion_within_2percent_of_baseline=True
- cost_constrained: eligible=False; ATT_1percent_better_than_baseline=False, ATT_1percent_better_than_full_DisPPO=False, mean_completion_not_lower_than_baseline=True, mean_completion_within_half_percent_of_full_DisPPO=True, queue_within_1percent_of_baseline=True, worst20_ATT_within_2percent_of_baseline=True, each_seed_ATT_within_10percent_of_baseline=True, each_seed_completion_within_2percent_of_baseline=True

逐种子/逐策略重复、分时段价值误差和三个选模端点见 report.json。
仍需独立训练种子确认；本次不自动使用最终保留测试集，不自动合入正式代码。
