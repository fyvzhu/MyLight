# XLight 系列在 SUMO grid5 上的适配

本目录是 TensorFlow 2.15 / Keras 实现，按 GPLv3 发布，许可证见 [LICENSE](LICENSE)。网络、状态和训练循环已针对 grid5 重写。上游资料如下。

- [CoLLMLight 固定版本](https://github.com/usail-hkust/CoLLMLight/tree/ce204a90a238e206fa5673b6922aab3a6a9fc597) 的 `run_mplight.py`、`run_attendlight.py` 和三种 CoLight 启动脚本，及 `models/`、`utils/{config,construct_sample,updater,cityflow_env}.py`。
- [Advanced_XLight](https://github.com/LiangZhang1996/Advanced_XLight) 的 `run_advanced_mplight.py`、`models/advanced_mplight_agent.py` 及 [Efficient_XLight](https://github.com/LiangZhang1996/Efficient_XLight) 的 CoLight 模型。本地三份 XLight 源码解压在工作区的 `改进方案讨论` 下。核对 CoLLMLight 后，网络层、回放和 DQN 更新与本地 Advanced_XLight 一致。
- [AttentionLight](https://github.com/LiangZhang1996/AttentionLight) 的 `run_attention_light.py`、`models/attention_light_agent.py`。请区分两个同名相近的算法。此处 AttendLight 采用 Advanced_XLight 作者提供的两级注意力 DQN 复现，与原论文的 actor-critic 有差异。

| 算法 | 状态和网络 | 每秒代价 | 默认轮数 |
| --- | --- | --- | --- |
| mplight | 当前相位、车数压力，16 维车道表示和 FRAP 相位竞争 | 绝对压力 | 100 |
| advanced_mplight | 当前相位、有效排队压力、167 米内行驶车数，24 维车道表示和 FRAP | 绝对压力 | 80 |
| attendlight | 进出车道各三个 100 米分段的行驶车数和排队数，车道注意力及相位自注意力 | 绝对压力 | 100 |
| attentionlight | 当前相位、进口车道排队数，相位自注意力 | 进口排队总数 | 80 |
| colight | 当前相位、进口车道车数，五头图注意力 | 进口排队总数 | 100 |
| efficient_colight | 当前相位、有效排队压力，同一图网络 | 进口排队总数 | 100 |
| advanced_colight | 当前相位、有效排队压力、167 米内行驶车数，同一图网络 | 进口排队总数 | 100 |

## 与 CityFlow 的差异

- 沿用 MyLight 的 15 秒决策间隔和 5 秒黄灯。CoLLMLight 默认决策间隔为 30 秒。每个路口有六条进口、六条出口车道和十二个连接，使用 SUMO 原有五个可选相位。训练和推理均由同一个模型服务全部 25 个路口。
- 按 linkIndex 每个方向依次为右转、直行和左转。相位用八个直行或左转连接的放行位表示，包含小写 g。共享车道的连接共用实测车数，按各自去向计算压力。相位对由是否共享直行或左转连接确定竞争关系。AttendLight 对放行连接涉及的进口车道和目标道路出口车道分别去重。CoLight 只保留自身和实际相邻路口，边界空位在 softmax 前屏蔽。
- 车数压力使用进口车道车数减去目标道路所有车道车数之和。有效排队压力使用进口车道排队数减去目标道路各车道排队数均值。按实际 1 或 2 条出口车道计算均值。奖励为每秒代价的决策区间平均值乘以 −0.25，其中绝对压力为进出口排队总数之差的绝对值。
- 每轮结束时，在每个路口最近 12000 个时间步中对齐抽取最多 3000 步。图网络保留整张图。其余模型按上游顺序按路口拼接，再截取最后 12000 条并抽取最多 3000 条。回放较长时这一逻辑偏向编号靠后的路口。
- 目标为奖励除以 20 加上 0.8 倍目标网络的下一状态最大 Q 值，时间截断处也保留该项。首轮使用初始权重，之后目标网络取第 max(0, r−5) 轮快照，r 从 0 开始。Adam 学习率为 0.001，批量 20，每轮最多 100 个 epoch，按原顺序留出后 30% 验证，耐心值 10。探索率从 0.8 开始逐轮乘 0.95，下限 0.2。只有 AttendLight 分路口抽取探索开关。烟雾测试缩减到一次 epoch、批量 4、样本最多 8 条。
- 检查点保存在线和目标网络、滞后快照、Adam 状态、回放、轮次及探索与采样的随机数状态。推理导出只保存算法名和在线权重。当前项目环境安装 CPU 版 TensorFlow。

在 Unicorn-main 根目录运行 `uv run python -m pytest baselines/tests/test_xlight.py -q`，覆盖状态和奖励计算、五相位动作、梯度更新、时间截断、目标网络滞后、图边界、断点恢复和推理导出。
