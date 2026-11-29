# 五组分阶段对照，先运行 100 轮

本实验在 `tests/method_comparison/` 下保存冻结源码、配置、训练、评测与报告。
使用正式模型、采样器、PPO 更新与评测器。训练从随机初始化开始。

| 方法 | Critic | 裁剪 | AES | 联合机制 |
|---|---|---|---|---|
| baseline | 原标量 | fixed_clipping | 关闭 | 关闭 |
| disppo | 17 分位数 | fixed_clipping | 关闭 | 关闭 |
| joint | 原标量 | fixed_clipping | 关闭 | 开启 |
| kl2clip | 原标量 | kl2clip | 关闭 | 关闭 |
| aes | 原标量 | fixed_clipping | 开启 | 关闭 |

五组统一采用当前 `centered_std_v1` 优势归一化。baseline 对应当前修正公式后的
Unicorn。原 GitHub 中缺括号的优势表达式没有纳入这五组，以保持模块对照条件一致。

每组每个训练种子先训练 100 次完整更新并暂停，每次六 Worker、3600 秒。
总预算在启动时统一固定为 400 轮，后续可以从相同断点继续。
每 50 轮使用五个固定验证种子 `[21001,21002,21003,21004,21005]`。
最终测试使用独立交通种子 `61001` 至 `61010`，策略种子为 21。
训练采样器沿正式实现排除验证和测试交通种子。
学习率、PPO epoch 数、损失系数、仿真需求及联合机制/AES 配置从启动时源码配置冻结。
早停关闭，ILD 文件输出关闭。训练与评测按组顺序执行。

## 手动运行

```bash
cd /root/autodl-tmp/Unicorn-main
.venv/bin/python -B -u tests/method_comparison/run.py --until 100
```

默认训练种子为 `[0,31,47]`，共 15 次训练，每次先到 100 轮。
若先进行一个训练种子的筛选，可在首次启动时指定以下命令。

```bash
.venv/bin/python -B -u tests/method_comparison/run.py --until 100 --seeds 0
```

单个训练种子能够比较这一组已训练模型，训练稳定性需要独立重复实验。
首次启动将冻结配置和源码。输出目录已存在时使用恢复命令。

```bash
.venv/bin/python -B -u tests/method_comparison/run.py --resume --until 100
```

恢复时自动读取冻结的训练种子与配置，继续最近完整 checkpoint。
已完成的训练及校验通过的评测自动跳过。源码或 case 配置被修改时会拒绝继续。
新实验可以用 `--output tests/method_comparison/results/另一名称` 指定新目录。
看完 100 轮结果后，可以继续到 200 或 400 轮。

```bash
.venv/bin/python -B -u tests/method_comparison/run.py --resume --until 200
# 或者直接继续到 400 轮
.venv/bin/python -B -u tests/method_comparison/run.py --resume --until 400
```

阶段暂停发生在完整 checkpoint 提交后。优化器、随机状态、AES、EMA 和两套
选模状态都随 checkpoint 恢复。各阶段的模型和报告分别保存。

## 同一轨迹上的三个模型

- `final` 保存当前阶段的最后一轮模型，例如第 100 轮，是该阶段的主比较结果。
- `best_att` 按固定验证集平均 ATT 选模，要求每个种子存在有效完成行程。
- `best_queue` 按固定验证集平均 Queue Length 选模，每个验证种子的完成流率
  都必须达到相同种子 MaxPressure 的完成流率，比例固定为 1.0。

两种规则使用同一次验证的实际测量值。选模不参与梯度计算，测试集不参与选模。
分数相同时保留较早轮次。没有合格 queue 模型时，报告明确标记缺失。
checkpoint 内包含两种规则的状态，恢复后重建相应端点文件。
MaxPressure 在该实验的验证种子与时长下重新评测，并冻结结果哈希。

默认输出位于 `tests/method_comparison/results/grid5x5_400/`。

- `protocol.json` 保存实验定义和源文件哈希。
- `pairing.json` 核对同训练种子五组的公共初始权重和首批公共采样张量。
- `cases/<方法>_seed_<种子>/train.log` 保存训练进度。
- `cases/.../selection.json` 保存当前进度的两种规则分数和选中轮次。
- `cases/.../stages/100/` 保存第 100 轮的模型、选模记录和逐种子评测。
- `cases/.../stages/200/`、`stages/400/` 保存实际运行过的后续阶段。
- `cases/.../frozen_policy_ratio.json` 保存首次更新前概率比回放诊断。
- `reports/stage_100/report.md`、`summary.json`、`metrics.csv` 保存首阶段汇总结果。

训练工作区在成功提交 checkpoint 后清理可再生成仿真文件。
验证及评测在成功写出 CSV/指标后清理其仿真工作区。
各组保留最近两个可恢复 checkpoint 和各阶段的三个端点模型。

重新汇总已有结果可使用以下命令。

```bash
.venv/bin/python -B tests/method_comparison/analyze.py tests/method_comparison/results/grid5x5_400 --until 100
```

## 自检

```bash
.venv/bin/python -B -u tests/method_comparison/check.py
.venv/bin/python -B -u tests/method_comparison/full_check.py
.venv/bin/python -B tests/method_comparison/audit.py
```

检查覆盖选择规则的分歧、并列、每种子流率约束和无合格模型，五组真实六 Worker
训练、端点评测、公共初始化/首批采样、联合机制的连续与分段恢复，以及完成后
缺失端点文件的恢复。full_check 各组运行一轮真实 3600 秒采样更新。
另以固定四轮预算比较连续四轮与二轮暂停后恢复至四轮，检查状态精确一致，
并检查早期阶段的权重和评测文件能够独立保留。
其中使用一个明确标记的零流率参考故障注入，以覆盖 queue 成功选模路径。
这些短运行只用于检查实现，不能用于判断研究效果。

检查证据保存在 `checks/`，检查成功后删除其临时源码、模型及仿真目录。
实现审查的数值记录见 `checks/code_audit.json`，解释见 `AUDIT.md`。
