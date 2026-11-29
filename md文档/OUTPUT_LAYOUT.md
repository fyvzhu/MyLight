# 训练和评测输出

新运行使用两个根目录：`train_outputs/` 和 `evaluate_outputs/`。
评测根目录统一命名为 `evaluate_outputs`。
每个根目录按算法划分，每次启动生成秒及微秒精度的北京时间目录，例如：

```text
train_outputs/Unicorn/Unicorn_20261120_100000_123456/
  config.yaml
  model/
  tensorboard/
  simulation/worker_0/grid_network_5_5/...
  simulation/worker_1/grid_network_5_5/...

evaluate_outputs/Unicorn/Unicorn_20261120_120000_123456/
  config.yaml
  data/grid_network_5_5_traffic.csv
  data/grid_network_5_5_trip.csv
  simulation/worker_0/grid_network_5_5/...
```

HeteroLight同样归入对应的算法目录；FixedTime、Greedy、MaxPressure只创建
评测目录。一次完整评测的所有种子放在一个运行目录中，CSV中的episode区分回合。
每次启动只由主进程创建一次运行目录，全部Ray worker共用它。
旧的 `Train_MATSC/`、`Test/` 及已有数据保留，不自动搬动或删除。

`model/state_dict.pth` 仍用于采样worker读取当前权重；`checkpoint*.pkl` 按原
保存间隔产生。训练结束不再派发一批不会用于更新的采样，以免覆盖最后一回合的
完整仿真日志。训练轮数计数、PPO公式及保存周期保持原规则。

`maps/` 是只读输入。静态输入以符号链接引用，动态route、SUMO配置、detector、
trip、statistic以及绍兴FCD输出都在对应worker的workspace内。
detector配置仅改写输出路径，探测范围、频率与数值不变。
同一worker在训练回合或评测种子之间仍覆盖更新自己的原生仿真文件；
CSV继续保留完整评测中的交通和行程数据，不额外保存每个训练回合的整套XML。

## 启动训练

在项目根目录使用原入口：

```bash
.venv/bin/python -u driver_unicorn.py
.venv/bin/python -u driver_heterolight.py
```

训练的max_episodes读取根目录config.yaml。其他训练设置仍在parameters.py。
已有LOAD_MODEL/EXPERIMENT_PATH作为恢复输入使用，新启动的输出仍进入本次运行目录，
并在配置中记录来源checkpoint；不会改写来源模型。

## 启动评测

根目录config.yaml中的评测设置：

```yaml
evaluation:
  algorithm: Unicorn
  checkpoint: train_outputs/Unicorn/Unicorn_实际时间/model/checkpoint500.pkl
  network: grid_network_5_5
  seeds: [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900]
  policy_seed: 21
  max_steps: 3600
```

checkpoint相对项目根目录解析，要求使用原训练产生、包含model_state_dict的
checkpoint*.pkl。max_steps是仿真秒数；仿真按原有信号决策粒度推进。
policy_seed初始化策略及Python/NumPy/PyTorch随机性，seeds列表传给各回合SUMO。
评测路网独立于训练NET_NAME，修改YAML即可选择项目已提供的路网。

```bash
.venv/bin/python -u evaluator_rl.py
```

Unicorn、HeteroLight使用上述入口。规则算法将algorithm改为FixedTime、Greedy或
MaxPressure，并将checkpoint设为null，然后运行：

```bash
.venv/bin/python -u evaluator_non_rl.py
```

一次执行评测一个算法。选错入口、缺少checkpoint、模型文件不存在或配置格式非法
时会直接报错，不自动选择其他算法或模型。评测只读取模型，不复制或选优模型。
运行配置记录算法、完整路网名、后端、种子、时长，以及checkpoint路径和SHA256。

两个新输出根目录均已加入Git忽略。正式代码和安装脚本不依赖tests目录。
