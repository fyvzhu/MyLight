# 四组 DisPPO 对照，第 1/1 轮，validation

基线采用当前 centered_std_v1。final 为主结果，两种验证选模为次要结果。
标准差按独立训练种子计算。交通种子仅用于同一模型的配对评测。
validation 是开发集，也用于选模；test 是显式请求才评测的保留集。

## final

| 方法 | 训练次数 | ATT | AWT | AQL | Queue Length | 完成流率 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | — | — | — | — | — |
| disppo | 0 | — | — | — | — | — |
| hybrid_low | 0 | — | — | — | — | — |
| hybrid_high | 1 | — | 203.6389 | 5.9570 | 0.8582 | 0.1200 |

## best_att

| 方法 | 训练次数 | ATT | AWT | AQL | Queue Length | 完成流率 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | — | — | — | — | — |
| disppo | 0 | — | — | — | — | — |
| hybrid_low | 0 | — | — | — | — | — |
| hybrid_high | 0 | — | — | — | — | — |

## best_queue

| 方法 | 训练次数 | ATT | AWT | AQL | Queue Length | 完成流率 |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0 | — | — | — | — | — |
| disppo | 0 | — | — | — | — | — |
| hybrid_low | 0 | — | — | — | — | — |
| hybrid_high | 0 | — | — | — | — | — |

best_att 缺失表示没有有效 ATT 验证模型；best_queue 缺失表示没有模型满足完成流率约束。
无有效行程的指标显示缺失，不按零处理；各指标有效训练次数见 summary.json。
本表保留全部方法，结果不会按测试成绩筛选。
