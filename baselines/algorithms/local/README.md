# Grid5 的独立路口控制器

每个路口分别初始化网络、优化器和采样记录。25 个路口共用算法配置，各自训练 5 个动作。Grid5 沿用 MyLight 的车道顺序、15 秒决策间隔和 5 秒黄灯。每回合 3600 秒时共有 240 次决策。原始 RESCO 和 LibSignal 分别使用 5 秒和 10 秒决策间隔，因此这里的每次更新对应的仿真时间会不同。

| 算法 | 单路口输入 | 即时奖励 | 训练设置 |
| --- | --- | --- | --- |
| IPPO | 6 车道 × 5 项，按车道展平 | 车辆本地等待时间之和取负 | 3 层 64 单元 ReLU，LeCun 初始化，分类策略和价值分支。每 1024 步更新 4 轮，每批 256 条 |
| IDQN | 同 IPPO | 同 IPPO | 3 层 64 单元 ReLU，均匀回放 20000 条，每批 32 条，目标网络每 500 步同步，前 80% 决策内探索率从 1 线性降到 0 |
| PressLight | 6 条进口和 6 条出口的车数，再接 5 位相位独热向量 | 进口车数减出口车数的差值取负 | 两层 20 单元 ReLU，RMSprop |
| FRAP | 当前相位索引与 6 条进口车道的车数 | 每个进口方向内按车道平均等待车辆数，再对四个方向平均并取负 | 车道嵌入、相位对竞争、关系嵌入和逐点卷积，Adam |

## 状态和更新细节

- RESCO 使用默认的 `flat_state=True`。每条车道记录车道序号是否等于相位序号、接近车辆数、总等待时间、排队车辆数和车辆平均速度之和。第一项沿用原始 `drq` 的索引比较。共享仿真器逐秒记录距停止线 200 米以内的车辆，按车道和车辆跟踪首次停车后的累计等待。IPPO 和 IDQN 直接调用 PFRL 0.4 的 PPO 和 DQN。评测时关闭探索，IPPO 选概率最大的动作。PFRL 训练阶段仍按分类分布采样。
- LibSignal 使用距离下一处信号灯不超过 200 米的车辆。PressLight 的压力有正负号。两种奖励都先按秒计算，再取整个动作窗口的平均值。均匀回放最多 5000 条，从第 1001 个决策后开始更新，每批 64 条。目标网络按原训练器的偏移在第 1009、1019 等步同步。保留原版的仿真时间上限自举和整向量 MSE，只有被选动作的目标值被替换。
- FRAP 将每个进口方向按 SUMO 的右转、直行、左转连接顺序解析。去掉右转后，按相位的 G/g 去重共享车道，得到 `[[0,3],[2,5],[1,4],[1,2],[4,5]]`。两对车道恰好共享一条时，关系掩码取 1。张量运算一次处理所有有序相位对，每个候选相位累加其对其他四个相位的评分。
- 训练检查点在决策完成后保存，包括各路口优化器、Q 目标网络、回放队列或 PPO 尚未更新的轨迹，以及 Python、NumPy、PyTorch 随机状态。推理导出只保留算法名和在线网络。训练记录里的更新次数是 25 个路口优化器步数之和。损失为发生更新的各路口最后一批损失的均值。
- 正常训练使用 RESCO 的 100 回合或 LibSignal 的 200 回合，分别每 5 或 10 回合验证一次。冒烟测试把批量降到 4，IPPO 每 8 步更新 1 轮，LibSignal 在 3 步预热后更新。冒烟测试仅验证数据流、训练、恢复和推理。

## 本地参考实现与授权

- James Ault 与 Guni Sharon，*Reinforcement Learning Benchmarks for Traffic Signal Control*，2021。对照 `改进方案讨论/RESCO-main/resco_benchmark/` 中的 `agents/policy/pfrl_ppo.py`、`agents/action_value/pfrl_dqn.py`、`config/agent.yaml`、`config/config.yaml`、`multi_signal.py`、`traffic_signal.py` 和 `mdp_options/{states,rewards}.py`。本目录的 `resco.py` 于 2026-12-30 适配 Grid5 和统一训练接口。随附上游 [GNU GPL v3 文本](LICENSE.RESCO)。PFRL 通过依赖安装，保留其 MIT 许可。
- Hao Mei 等，*LibSignal: An Open Library for Traffic Signal Control*，2023。依据 `改进方案讨论/LibSignal-master/` 的 `agent/{presslight,frap}.py`、`configs/tsc/{base,presslight,frap}.yml`、`trainer/tsc_trainer.py`、`generator/lane_vehicle.py` 和 `world/world_sumo.py` 独立实现网络与训练公式。该本地快照根目录未附项目级许可证。本目录没有打包 LibSignal 源文件或数据集。
