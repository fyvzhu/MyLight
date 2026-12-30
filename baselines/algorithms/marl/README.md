# Grid5 的多路口协同控制

三个控制器都按 MyLight 的路口顺序处理 25 个路口，每个路口选择 5 个绿灯相位之一。每次决策持续 15 秒，黄灯由共享 SUMO 环境控制。每个并行环境独立维护交通状态和时序记忆。训练期间按分类分布采样，评测期间选择概率最大的相位，CoSLight 也使用确定性的 top-k 协作者。

| 算法 | 默认并行数 | 默认预算 | 验证间隔 | 每批更新 |
| --- | ---: | --- | --- | --- |
| SocialLight | 2 | 22,500 批，共 45,000 个环境回合 | 250 批 | 每个环境每个路口应用一次梯度 |
| CoordLight | 4 | 20,000 批，共 80,000 个环境回合 | 100 批 | 5 轮，每轮分别更新策略和价值网络 |
| CoSLight | 2 | 全部环境合计 1,000,000 个决策步 | 10,000 步 | 10 轮，每轮 4 个小批量，每批分别更新策略和价值网络 |

训练器在整批轨迹结束时执行更新和验证。修改并行数会改变按批计费的实际回合总数。CoSLight 将末批截到剩余步数。训练检查点包含优化器、随机状态、归一化统计及采样状态，继续训练时沿用原设备类型。推理导出只携带策略参数和更新计数。PyTorch 支持 CPU 和 CUDA，TensorFlow 使用 CPU。冒烟测试中两个 PPO 控制器各训练一轮，CoSLight 使用一个小批量。短回合只检查训练和恢复流程。

## SocialLight

- 对照 [marmotlab/SocialLight 固定版本](https://github.com/marmotlab/SocialLight/tree/9ce5c19e467e476aacb6ca734b7dc199af9f8dd3) 的 `Models/COMA.py`、`modules/Networks.py`、`modules/New_Worker.py`、`Utils/Utilities.py`、`params/Final` 及 Manhattan SUMO 环境。授权见 [MIT 许可](LICENSE.SocialLight)。
- 选用 Manhattan 的六车道输入。每条车道包含相位独热向量对应位、首车等待秒数除以 500、对应出口车数除以 24，以及三个 100 米分段的车数除以 8 并截到 1。拼接自身和四个邻居得到 180 维输入。边界空位在输入 ReLU 后为零，缺失邻居的动作使用第六个独热位。截断排队用停止线前 100 米内的停车数估计，每个路口的本地奖励为负的每车道平均停车数除以 7，再加真实相邻路口的本地奖励之和。
- 共享 64、128、128 单元的 ReLU 网络。Q 分支拼接末层特征、邻居动作和原始状态。固定邻居动作后，按当前策略对自己的五个 Q 值取期望作为反事实基线。策略使用折扣 TD 残差，Q 分支使用 λ 回报，终点自举为零。每个路口先在同一参数快照下计算整段轨迹的梯度，按环境和路口顺序应用。这里采用同步环境批次，上游 Ray 按工作进程完成顺序回传梯度。
- 用 TF2 的 GradientTape 计算梯度。依据 [TF1 contrib Nadam 实现](https://github.com/tensorflow/tensorflow/blob/v1.15.5/tensorflow/contrib/opt/python/training/nadam_optimizer.py) 调用带 Nesterov 选项的 ResourceApplyAdam，显式保存一阶矩、二阶矩和两项偏差修正因子。

## CoordLight

- 对照 [marmotlab/CoordLight 固定版本](https://github.com/marmotlab/CoordLight/tree/be41b848a743cfa4a2814792cf3455dacd13bb36) 的 `Models/CoordLightModel.py`、`Runner.py`、`Driver.py`、`Parameters.py` 及 `MATSC_gym/envs/MATSC_CityFlow.py`。授权见 [MIT 许可](LICENSE.CoordLight)。
- QDSE 依次编码排队、行驶、驶离、进入、首辆行驶车辆距停止线距离、以 20 米车距划分的首组车辆数。每个空间位置附加五位方向标记。沿用 SUMO 停车阈值和车辆进出记录，CityFlow 的观测原先使用 1 m/s 阈值。区域奖励为自身及邻居进口排队总数的负值除以 100。
- 两个 128 维网络分别使用四头空间注意力、残差连接和 GRU。价值网络另以带方向标记的邻居动作作交叉注意力。两侧均预测下一时刻进出口队列除以 50，预测头由原地图 24 维调整为 12 维。PPO-MAC 按上游 Runner 实际使用的 0.95 计算 GAE。最后一条记录提供价值自举和队列监督，前面的时间步计算策略及价值损失。仅有一步的诊断回合按零终值处理。

## CoSLight

- 对照 [bonaldli/CoSLight 固定版本](https://github.com/bonaldli/CoSLight/tree/6756ad45610bf85fbdcb982b6bb127ad168b5260) 的 Grid4x4 启动配置、`CoSLight/algorithms/r_mappo/`、`utils/shared_buffer.py` 及其环境压缩包中的 SUMO 观测与奖励公式独立实现。该版本根目录未附项目级许可，本目录未打包上游代码或数据。
- 五个连续输入为车辆数、排队米数、占有率、每秒流量和停车数，另编码当前绿灯与车道缺失标记。用 Grid5 的真实连接剔除右转并对共享车道去重。FRAP 的有序相位对和共享车道关系经逐点线性层计算，等价于 1×1 卷积。五个相位各输出 8 维，再将 40 维投影到上游 Transformer 的 64 维。保留可学习的位置嵌入、两层八头注意力、独立的选人和选相位分支、使用采样时组合特征的 GRU 价值网络。
- 上一时刻选中的路口限制下一时刻的注意力范围。默认从全部 25 个路口中选 1 个，可包含自身。策略拼接本地特征和所选特征的均值。训练复用采样时的掩码和选择结果，按路口维取所选协作者的对数概率，避免上游按批次维索引造成跨样本混用。两个 PPO 目标分别裁剪，选择分支同时使用注意力 KL、对角项及对称性约束。使用标准 PyTorch 注意力接口返回权重，KL 将其视作固定监督目标。价值分支使用运行均值方差、裁剪 Huber 损失及长度 10 的 GRU 片段。
- 奖励取每进口车道平均排队米数除以 1000、平均新增等待秒数除以 1000、进出口车道平均新增时间损失除以 10000 和绝对排队压力除以 5000 之和的负值。共享环境用停车车辆位置估计队列长度，按秒跟踪等待和 SUMO 时间损失，替代上游的专用车道检测器和逐车行程增量。各算法的奖励量纲不同，横向比较使用统一评测指标。

运行 `.venv/bin/python -m pytest -q baselines/tests/test_marl.py` 检查协作机制、优化器数学、两环境训练、恢复后再次更新的参数一致性和推理导出。上述适配仅支持本项目的 Grid5 契约，不能直接载入上游的原生模型文件。
