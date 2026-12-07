# 六种交通信号控制学习机制测试框架

仅在 `tests/llm_marl_lab/` 下实现。正式源码、A–F 的运行目录和原 Unicorn
基线不修改，也不重新训练基线。使用其冻结的环境、路网、需求、指标及验证协议。

## 六个方法

| CLI 名称 | 实际训练路线 | 重要边界 |
|---|---|---|
| `sable` | PyTorch retention 历史记忆、自回归联合相位、条件概率 PPO | 集中执行；不是仅替换 GRU，也不是 Mava 原代码的逐行复现 |
| `maicc` | 集中 Gaussian 重构表征、分散 MSE 对齐、轨迹 token 检索及因果 Transformer 策略 | 完整离线阶段；初版固定 Grid5×5，不能据此声称跨路网泛化 |
| `mosdt` | 原 Unicorn 模块、独立全局教师目标、有门控的学生蒸馏 | 在线交通改造；教师重要性校正是近似，不预设教师更好 |
| `cgrpa` | 原 Unicorn、联合动作 Q、固定其他动作的合法反事实枚举 | 不搬用原仓库的跨 agent Q 均值；Q 的拟合不等于真实因果效应已验证 |
| `dof` | 离线分解轨迹扩散、学习 WConcat 数据因子、合法相位逆动力学 | 扩散规划后果未必物理可实现，须同时看真实闭环与可实现性误差 |
| `magpie` | 角色条件共享奖励、延迟交通后果偏好、全局对齐、混合奖励 PPO | 使用数值规则标签，无 LLM；默认保留75%原奖励 |

设计与限制见 [PLAN.md](PLAN.md)、[SABLE.md](SABLE.md)、
[OFFLINE.md](OFFLINE.md)、[ONLINE.md](ONLINE.md)。全部是交通适配实验，
不能将短程检查或训练损失下降当作优于 Unicorn 的证据。

## 协议与预算

- 默认只读登记 `tests/traffic_suite/results/screen_v1/cases/unicorn`；
  `--baseline-study` 可指定另一个兼容的 A–F study。没有 `unicorn` 训练选项。
- 初版只接受已核验的 Grid5×5、训练种子0、6 Workers、libsumo。
- 在线方法每轮采集6条完整3600秒轨迹；PPO使用新轨迹，不使用离线回放。
- 每50轮使用原10个验证交通种子，以平均ATT筛选本方法自己的最佳模型。
  非50倍数的临时终点仅做诊断，不增加 best 选模机会；冻结总预算最后一轮按正式代码验证。
  最终测试使用独立10种子。
- MAICC、DoF是离线方法：**300轮表示优化预算，不表示300轮新SUMO采样**。
  默认每轮6次离线更新；必须同时报告共享数据采集量与已有教师来源。
  与在线基线的交通成绩可比较，但不能称等交互预算或等计算预算实验。
- 所有概率策略默认按固定随机流采样相位，保持原评测方式；不会默默改为贪心。
- 初始基线采用同一训练种子，实际逐Worker交通种子、更新次数另记日志。
  不同算法消耗的策略随机数和梯度计算并不相同。

## 运行命令

在 `Unicorn-main` 根目录执行。先一次性采集共享离线数据，供 MAICC 与 DoF
复用。以下可利用已完成的300轮基线，不增加基线训练：

```bash
.venv/bin/python -B -u tests/llm_marl_lab/collect_data.py \
  --output tests/llm_marl_lab/results/offline_v1 --episodes 120 \
  --unicorn-checkpoint tests/traffic_suite/results/screen_v1/cases/unicorn/stages/300/best_att.pkl
```

数据包含 FixedTime 风格、压力规则、可选冻结 Unicorn 三种行为，训练/留出交通
种子不同，均避开验证和测试种子。不提供 `--unicorn-checkpoint` 时只用前两种规则。
压力和固定周期控制器是测试适配实现，不等同于正式规则基线的全部逻辑。
已有教师的训练成本会登记，不能把教师知识算作免费收益。采集中断后重复同一命令，
会复用已经提交的完整 episode。最终数据文件有哈希，消费者不改写它们。

第一批：

```bash
.venv/bin/python -B -u tests/llm_marl_lab/run.py \
  --study tests/llm_marl_lab/results/screen_v1 \
  --dataset tests/llm_marl_lab/results/offline_v1 \
  --methods sable maicc mosdt cgrpa --until 300 --parallel 1
```

第二批：

```bash
.venv/bin/python -B -u tests/llm_marl_lab/run.py \
  --study tests/llm_marl_lab/results/screen_v1 \
  --dataset tests/llm_marl_lab/results/offline_v1 \
  --methods dof magpie --until 300 --parallel 1
```

每次可选择1–4个方法，`--parallel` 支持1–4；默认顺序执行。采样最多两组同时进行，
每组保留6个Workers，GPU更新与验证在同一study内排队。不同study及正在运行的
A–F不共用这些资源锁，应自行考虑总资源余量。CPU可用`--device cpu`，默认CUDA。

## 中断、续训和扩展

正常 Ctrl+C 会完成当前轮、提交完整状态后退出；重复**完全相同的命令**即可恢复。
若进程被强杀，则从最后完整检查点恢复，未提交日志会回滚；不会只加载网络权重。
`committed.json`说明恢复边界。不要通过同时启动相同case来“恢复”仍在运行的任务。

选中部分方案继续到600轮，只需提高累计目标：

```bash
.venv/bin/python -B -u tests/llm_marl_lab/run.py \
  --study tests/llm_marl_lab/results/screen_v1 \
  --dataset tests/llm_marl_lab/results/offline_v1 \
  --methods sable mosdt --until 600 --parallel 1
```

这是累计600轮，非再训练600轮。模型、优化器、全部辅助模块、数据记忆、归一化、
随机数和交通种子流一起恢复。设备、种子、数据集与学习选项保持冻结。
`--options-file path.json`可设置研究参数/消融；内容存入protocol。
改变选项或新增代码时使用新study，旧study始终运行自己的源码快照。
这样复用同一框架和同一Unicorn基线，同时保留各实验的可复查性。

## 评测与分析

训练内已执行10种子验证；独立测试在所选阶段完成后执行：

```bash
.venv/bin/python -B -u tests/llm_marl_lab/evaluate.py \
  --study tests/llm_marl_lab/results/screen_v1 --until 300 --endpoint best
.venv/bin/python -B -u tests/llm_marl_lab/evaluate.py \
  --study tests/llm_marl_lab/results/screen_v1 --until 300 --endpoint final
.venv/bin/python -B tests/llm_marl_lab/analyze.py \
  --study tests/llm_marl_lab/results/screen_v1 --until 300
```

评测默认包含已有case，可用`--methods`缩小范围。报告不会启动或重训基线；缺少
同阶段基线评测时明确标记缺失，不用基线1500轮结果冒充300轮结果。若需要补评基线，
使用A–F原框架对它自己的300轮阶段评测即可，仍然无需训练。

## 输出与后续诊断

每个case含以下输出：

- `console.log`、`progress.json`：当前轮/累计目标、采样/学习/验证阶段、Worker仿真进度。
- `training.jsonl`、`learner.jsonl`：损失、梯度、熵、概率比、KL、裁剪、价值与辅助目标；
  各方法另记记忆/扩散/教师/Q/偏好指标，字段名见对应说明。
- `sampling.jsonl`：逐Worker交通种子、ATT/AWT、完成量、入网等待、未完成需求、
  vehicle-seconds、teleport、切相及空放/阻塞服务代理指标。
- `diagnostics/`：第1轮、每25轮和请求终点保留观测、动作、相位、真实几何、
  邻接、交通账本、策略信息和采样时RNN隐状态；大向量使用压缩数组。
- `validation/`：用于选模的逐种子正式指标；`diagnostic_validation/`：非固定周期终点诊断。
- `teacher_validation/`：MOSDT每100轮及请求终点的教师真实闭环结果，不参与学生选模。
- `holdout.jsonl`：MAICC留出集动作预测/检索距离；DoF去噪及逆动力学拟合。
  DoF逆动力学准确率使用真实下一状态，不能当作部署策略准确率。
- `checkpoints/latest.pt`、`previous.pt`：完整恢复状态；`stages/100,200,300,...`及请求
  终点保存阶段模型。验证目录不重复保留优化器，只保留模型身份哈希与指标。

ATT仅覆盖已完成行程，必须结合完成量、等待与未完成需求查看。排队和下游阻塞指标
仍有检测器代理性质，不应直接称为已证明的物理回溢。

## 短程检查

```bash
.venv/bin/python -B -u tests/llm_marl_lab/check.py --sumo \
  --output tests/llm_marl_lab/results/my_verification
.venv/bin/python -B -u tests/llm_marl_lab/check_interrupt.py \
  --output tests/llm_marl_lab/results/my_interrupt_check
```

检查使用独立目录、小网络、2Workers、600秒短场景，核验采样、更新、验证、完整恢复、
独立评测与分析。只向脚本自己启动的PID发送中断信号，不操作用户终端。
短程正确性不代表正式300轮的收敛或交通性能保证。

## 验证协议复核

新实验版本为 `traffic_llm_mechanisms_v2_aligned_evaluation`。
六种策略原本均默认概率采样，保留不变；本次补齐独立CPU验证、完整种子/路网核验和
真实策略类型的落盘说明，避免报告把采样策略标为贪心。验证始终隔离训练模型与随机状态。
正式对齐实验禁止通过 `--options-file` 打开 `deterministic_eval`，避免静默改变选模协议。
默认验证2000、2100、…、2900/策略种子2026，最终测试1000、1100、…、1900/策略种子21，
每个3600秒，均来自同一A–F基线冻结配置；本方法自己的平均验证ATT筛选best。

旧study保留冻结代码，不会自动升级；新训练请使用新目录，例如
`--study tests/llm_marl_lab/results/aligned_v2`。其余训练/恢复参数不变，共享离线数据仍可复用。
旧检查点只补做最终评测，无需重训，使用：

```bash
.venv/bin/python -B -u tests/marl_transfer/reevaluate.py \
  --study tests/llm_marl_lab/results/你的旧实验目录 \
  --methods sable maicc mosdt cgrpa dof magpie --until 300 --endpoint best
```

该命令使用旧实验冻结的模型及环境和已修正的评测器，输出到独立的
`cases/<方法>/evaluation_aligned/300/best/`。不改旧训练历史，不追溯重新选best，
原分析命令不会自动将这批补评替换进旧报告。
