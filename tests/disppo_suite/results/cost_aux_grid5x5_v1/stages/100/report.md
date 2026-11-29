# DisPPO 拥堵成本辅助任务：每组 100 轮

候选结论：no_supported_improved_candidate；推荐：暂无通过全部门槛的改进候选。
模型统一以验证 ATT 选取 best_att；开发集仅用于筛选，已知退化种子不参与推荐。

|方法|ATT/s↓|AWT/s↓|AQL↓|Queue Length↓|完成车辆↑|未完成↓|待插入↓|最差20% ATT↓|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|baseline|521.035|278.724|15.454|1.9225|3518.8|207.2|65.2|539.657|
|disppo|472.622|251.891|13.184|1.6863|3530.1|195.9|72.7|512.260|
|disppo_cost_aux|476.705|255.052|13.818|1.7730|3551.1|174.9|36.4|490.481|

候选门槛：
- ATT_1percent_better_than_baseline: True
- ATT_1percent_better_than_full_DisPPO: False
- mean_completion_not_lower_than_baseline: True
- mean_completion_within_half_percent_of_full_DisPPO: True
- queue_within_1percent_of_baseline: True
- worst20_ATT_within_2percent_of_baseline: True
- each_seed_ATT_within_10percent_of_baseline: True
- each_seed_completion_within_2percent_of_baseline: False

完整 final/best_att/best_queue 验证指标、逐交通种子结果及同策略 Critic 诊断见 report.json。
成本任务系数和梯度诊断见 cases/disppo_cost_aux_seed_0/cost_losses.jsonl。
Critic 各时段参考回报采用额外续跑补齐，不把尾部缺失当成零回报；仍有有限视野偏差。
仅一个训练种子；100 轮不能证明长期收益，不自动合入正式代码或启动长训练。
