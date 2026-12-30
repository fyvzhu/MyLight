# MyLight Baselines

在 SUMO 1.16.0 中用同一份 Grid 5×5 路网比较 14 个学习控制器与 MyLight。路网是 `grid_network_5_5`，25 个控制路口，每个路口 5 个可选相位。仿真步长 1 秒，每 15 秒决策一次。保持时绿灯持续 15 秒，换相时黄灯 5 秒、新绿灯 10 秒。当前支持这一份路网，其他路网需要重新核对车道、相位、邻居和输入输出维度。

## 环境和启动

本目录由 MyLight 仓库管理。学习器、SUMO 仿真子进程和 HTTP 控制服务共用项目根目录的 `.venv` 与 `uv.lock`。路网、车流生成、灯控时序、评测指标和回放沿用主项目实现。仿真适配代码位于 [baselines/simulation](simulation)，作为内部模块直接导入。项目采用 uv 的非打包模式，无需安装本地可编辑包。所有命令均从 `Unicorn-main` 执行。

[观测定义](simulation/observations.py) 中的 `_FIELDS` 分别列出每种策略使用的字段和仅供训练的奖励字段。静态路网信息在每次重置时发送一次，后续决策只传动态数据。评测端仍独立采集九项统一指标。

新环境先按 [SUMO 部署说明](../md文档/SUMO_SETUP.md) 准备编译好的 SUMO 1.16.0 源码树。首次同步会编译本机 libsumo 绑定。移动 SUMO 后，更新 `SUMO_HOME` 并执行 `uv sync --locked --reinstall-package libsumo`。

```bash
cd /root/autodl-tmp/Unicorn-main
source ../software/sumo-env.sh
uv sync --locked
uv pip check --python .venv/bin/python
uv run --locked python baselines/preflight.py --all
```

锁定 Linux x86_64、Python 3.10、PyTorch 1.13.0+cu117、PFRL 0.4 和 TensorFlow CPU 2.15.1。默认 CPU，PyTorch 算法可指定 `--device cuda`。默认 libsumo，配置中可切到 TraCI。预检对每个算法运行一次真实 15 秒决策，检查依赖、动作和仿真。用同一个终端执行以下短测可检查完整流程。

```bash
cd /root/autodl-tmp/Unicorn-main
RUN="$PWD/train_outputs/IPPO/demo_$(date +%Y%m%d_%H%M%S)"
uv run --locked python baselines/train.py --algorithm ippo --smoke --run-dir "$RUN"
uv run --locked python baselines/train.py --resume-run "$RUN" --extend-to 2
uv run --locked python baselines/evaluate.py --checkpoint "$RUN/models/model_manifest.json" --smoke
```

短测缩短到 240 秒、单 worker，减少采样或更新门槛。短测验证和评测各跑 1800 秒、一个种子，以便较差的早期策略也有机会完成行程。短测与正式评测清单分开校验。短测数据只用于检查程序。

## 正式训练、续训和评测

以下示例使用 PressLight。首次启动时指定的目录必须尚不存在。省略 `--run-dir` 会自动创建 `train_outputs/<算法名>/<算法名>_<时间>`，评测对应 `evaluate_outputs`。断线重连后，把 RUN 设回日志中记录的实际目录。

```bash
cd /root/autodl-tmp/Unicorn-main
RUN="$PWD/train_outputs/PressLight/grid5_trial01"
uv run --locked python baselines/train.py --algorithm presslight --network grid_network_5_5 --episodes 200 --run-dir "$RUN"

# 仅在中断后运行，读取最近一个完整检查点
uv run --locked python baselines/train.py --resume-run "$RUN"

# 如需增加预算，目标为累计 250 轮
uv run --locked python baselines/train.py --resume-run "$RUN" --extend-to 250

# 使用验证集选出的最佳模型。若要评测末轮，改为 final_manifest.json
uv run --locked python baselines/evaluate.py --algorithm presslight --checkpoint "$RUN/models/model_manifest.json" --run-dir "$PWD/evaluate_outputs/PressLight/presslight_trial01"
```

### 训练预算与实现来源

| 命令中的算法 ID | 默认预算 | worker | 验证间隔 | 学习框架 |
| --- | ---: | ---: | ---: | --- |
| ippo、idqn | 100 轮 | 1 | 5 轮 | PFRL / PyTorch |
| presslight、frap | 200 轮 | 1 | 10 轮 | PyTorch |
| mplight、attendlight、colight、efficient_colight、advanced_colight | 100 轮 | 1 | 5 轮 | Keras |
| advanced_mplight、attentionlight | 80 轮 | 1 | 5 轮 | Keras |
| sociallight | 22,500 批 | 2 | 250 批 | TensorFlow |
| coordlight | 20,000 批 | 4 | 100 批 | PyTorch |
| coslight | 1,000,000 环境步 | 2 | 10,000 步 | PyTorch |

除 CoSLight 用 `--env-steps` 外，其他算法用 `--episodes`。多 worker 的一批是每个环境各完成一回合，实际回合数等于批数乘 worker 数。CoSLight 的步数为所有环境合计，需能被 worker 数整除，验证和保存发生在跨过间隔的批次末尾。上述默认值用于保留来源项目的训练习惯，算力开销相差大。正式比较时请同时报告环境步数、总回合数、优化器更新数和耗时。IPPO 默认每 1024 步更新，PressLight 和 FRAP 前 1000 步预热，3600 秒每回合 240 步，至少跑 5 轮才能验证参数更新。未更新时程序会提示预算不足。

详细配置、引用和偏差见 [RESCO 与 LibSignal](algorithms/local/README.md)、[XLight 系列](algorithms/xlight/README.md)、[协同控制](algorithms/marl/README.md)。这些是面向 SUMO 的适配实现。AttendLight 采用 XLight 两级注意力 DQN 版本。SocialLight 移植到 TF2 并以同步批次应用梯度。CoSLight 调整协作者索引和车道检测量，CoordLight 适配六车道与 SUMO 速度阈值。不能直接使用上游模型文件，也不能据此声称完全复现原论文数值。

修改 [baselines_config.yaml](baselines_config.yaml) 的 `algorithms` 下对应项可覆盖单个算法的默认值，例如 `coordlight: {budget: 100, workers: 4, device: cuda, validation_interval: 10}`。用 `--config` 载入配置副本。批量运行命令如下，先用 `--dry-run` 检查，去掉该选项才会启动。并行上限约束同时运行的算法数，算法内部 worker 数独立。

```bash
IDS=ippo,idqn,presslight,frap,mplight,advanced_mplight,attendlight,attentionlight,colight,efficient_colight,advanced_colight,sociallight,coslight,coordlight
uv run --locked python baselines/train_many.py --algorithms "$IDS" --max-parallel 2 --dry-run
```

## 日志、恢复和对比

- Loguru 同时输出到终端与根目录下的 `log/baselines/<算法 ID>/`，单个日志 10 MB 轮转。训练打印进度、平均奖励、损失、参数更新计数、用时和预计剩余时间。每次运行记录原配置、有效配置、环境、来源、模型与路网签名。仅完成预热但没有更新时只保存续训检查点。默认关闭 `output_ild`、验证 CSV 和验证仿真明细。
- 默认每次正式验证使用 2000 至 2900 间隔 100 的 10 个交通种子，策略种子 2026。所有种子均有完成车辆且 ATT 有效才参与选优，按等权平均 ATT 最小选择，平局保留较早的模型。测试使用 1000 至 1900 间隔 100 的 10 个种子，策略种子 21。训练排除两组种子。验证和评测加载独立的推理权重，默认在 CPU 上执行。
- `models/` 保存最佳和最终推理权重与清单，`models/checkpoints/` 默认保留最近两份完整检查点。首批结束、验证时和达到检查点间隔时保存。默认最多间隔 10 轮或 2400 环境步，在批次边界执行。恢复时回退到可读取的完整检查点，包含训练状态、回放或轨迹、随机状态和选优记录。检查点之后的批次会重算。首份检查点生成前中断需要重新开始。增加预算保留既有训练历史与探索进度。只加载受信任的本地模型和检查点。
- `convergence/training_rewards.jsonl` 按批次追加。检查点记录已提交的字节长度和 SHA-256，`models/checkpoints/training_rewards.jsonl.bak` 同步增量备份。恢复时先校验，再回滚未提交的尾部，必要时用有效副本修复损坏或丢失的记录。旧版内嵌训练历史的检查点可直接恢复。迁移续训任务请复制整个运行目录，两份记录都丢失时，新版检查点无法独立恢复。独立评测只需要模型清单和匹配的权重。
- `validation/selection.json` 记录每次验证的所有种子及选优结果。`convergence/training_rewards.jsonl` 记录奖励、损失、环境步、路口样本数、更新数、耗时和种子。另有 TensorBoard、`learning_data.json`、`learning_curve.png` 与 `summary.json`。默认按验证 ATT 的 3 点后向均值、末尾 5 点、5% 容差和至少 1/3 预算跨度回顾稳定性。收敛分析不触发早停。可用 `uv run --locked python baselines/convergence.py --input "$RUN/convergence/learning_data.json"` 重绘。
- 评测的 `data/` 中含 traffic、trip CSV 和 `metrics.json`。九项指标为 ATT、AWT、AQL、Queue Length、Speed、Intersection Delay、Trip Completion Rate、Trip Time 和 Trip Delay。沿用 MyLight 的 Trip Completion Rate 单位为辆/秒。ATT 仅计完成车辆，需结合完成量解读。

用已有 Unicorn 评测作参考，`--runs` 后面可放多个评测目录。程序校验路网名、指标定义、种子、时长和有效完成量，按种子配对，输出各指标均值、总体标准差、ATT 胜出种子数和相对变化百分比，负值为改善。输出文件需使用新文件名。请另外核对生成车流和模型选择协议是否一致。

```bash
uv run --locked python baselines/compare.py \
  --reference evaluate_outputs/Unicorn/Unicorn_20261201_120056_961066 \
  --runs evaluate_outputs/PressLight/presslight_trial01 \
  --output evaluate_outputs/comparison_01.csv
```

## 接入已有 http_service

使用单一 MyLight 服务和原有 API。基线默认禁用。将训练完成的可信模型目录按算法 ID 映射到部署目录，每种算法配置一次。以下示例在前述 PressLight 训练完成后执行。

```bash
export MYLIGHT_BASELINE_MODELS=/root/autodl-tmp/deployed_baselines
mkdir -p "$MYLIGHT_BASELINE_MODELS/presslight"
ln -s "$RUN/models" "$MYLIGHT_BASELINE_MODELS/presslight/models"
cd /root/autodl-tmp/Unicorn-main
source ../software/sumo-env.sh
.venv/bin/python -B -m http_service.main
```

也可以在 MyLight 的 `http_service/service_config.yaml` 设置 `baselines.models` 为部署根目录，重启后仍有效。环境变量优先。服务只接受本地注册的最佳清单，核对算法、路网和权重摘要。默认监听 127.0.0.1:8800，密钥与 SSH 设置沿用 MyLight。客户端请求使用 `/v1/algorithms` 和 `/v1/evaluations`，仅支持与原始 Grid5 网络文件字节一致的路网，可上传其他匹配车流。在线固定种子 42，依据请求起止时间运行并导出回放。HTTP 单次结果和离线 10 种子结果分开记录。不要部署短测权重。

## 重跑测试

以下命令需要本地的 `baselines/tests/` 目录。该目录和其中的验收记录不随 Git 仓库发布。从仓库新建环境后，可使用本文开头的预检和短测命令验证安装。

```bash
cd /root/autodl-tmp/Unicorn-main
uv run --locked python -m pytest -q baselines/tests
export BASELINE_SMOKE_DIR="$(mktemp -d)"
uv run --locked python -m pytest -q baselines/tests/test_pipeline.py
uv run --locked python -m pytest -q baselines/tests/test_service.py
unset BASELINE_SMOKE_DIR
```

常规测试跳过需显式启用的 14 个训练流程和 21 个服务用例。后两步顺序执行，服务测试使用训练测试生成的 14 份真实模型并启动临时回环端口，无需停掉现有服务。每次重跑使用新的空目录。测试覆盖更新、恢复、重新评测、HTTP 任务和事件、ZIP、25 路口回放、混合算法、不兼容路网和禁用开关。
