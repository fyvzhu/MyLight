# Unicorn 单 worker 扩维实验

在 Grid5×5 上从头训练原生 Unicorn。运动观测为每路口 36 行 × 8 个特征，相位与 movement 的矩阵为 12 × 36，路口属性保持 55 维。补齐的相位由原生动作掩码屏蔽。每次 PPO 更新采样一条完整轨迹。训练、选模和评测的随机种子继承首次启动时的配置。

## 训练和续训

以下命令从 Unicorn-main 根目录执行，使用项目的 `.venv`、SUMO 和 GPU 环境。Ray 2.10.0 与信号控制服务共用 Pydantic 2.14.4。无需安装额外的 Pydantic，也无需手动设置 `PYTHONPATH`。

```bash
cd /root/autodl-tmp/Unicorn-main
source ../software/sumo-env.sh
.venv/bin/python -B -u tests/unicorn_padding/run.py --study grid5_36x12 --rounds 1500 --until 300
```

`--rounds` 是整个实验的 PPO 更新预算，首次启动后冻结。省略时读取当前 config.yaml 的 max_episodes。`--until` 是本次运行要达到的累计更新数，省略时直接跑到总预算。第 300 轮结束后继续到第 1500 轮：

```bash
.venv/bin/python -B -u tests/unicorn_padding/run.py --study grid5_36x12 --until 1500
```

按 Ctrl+C 后重复原命令，入口自动找到同一 study 的最新完整 checkpoint。终端显示每轮更新、验证种子、验证 ATT 和已保存轮数。当前配置每 50 轮保存，并在指定阶段终点额外保存；中断后会重跑最近一次保存之后的轮次。初始 checkpoint 写入前中断则从零开始。更换总预算或正式训练配置时请使用新的 study 名。

## 选模、评测和结果

在 `results/<study>/native/train_outputs/Unicorn/<run>/` 查看训练输出。`validation/selection.json` 记录验证 ATT 和最佳轮次，`models/best_model.pkl` 保存最佳权重，`models/checkpoints/` 保存完整训练状态。正式实验按当前配置每 50 轮及预算终点评估 10 个验证种子；中途任意阶段停点只增加保存机会。发生阶段停点与验证重合时也保存选模结果。

```bash
.venv/bin/python -B -u tests/unicorn_padding/run.py --study grid5_36x12 --evaluate grid_network_5_5
.venv/bin/python -B -u tests/unicorn_padding/run.py --study grid5_36x12 --evaluate grid_network_4_4
```

两条命令分别用当前最佳模型做同路网评测和迁移评测，各使用冻结的 evaluation.seeds。结果保存在 `results/<study>/native/evaluate_outputs/Unicorn/<run>/data/metrics.json`。比较扩维效果时，使用同 worker 数、训练预算、验证和评测种子的原生 12/5 基线做对照。

## 实现和快速自检

入口将训练源码、路网和配置一次性复制到 study。采样和训练的环境适配器把 36/12 传给原生 schema 校验和填充逻辑；验证和评测从 checkpoint 读取 schema。PPO 更新、模型和选模复用项目实现。短测使用独立 study，每轮仍采样 3600 秒，验证和评测缩短到单种子 300 秒。

```bash
.venv/bin/python -B -u tests/unicorn_padding/run.py --study quick_check --rounds 2 --until 1 --smoke
.venv/bin/python -B -u tests/unicorn_padding/run.py --study quick_check --until 2 --smoke
.venv/bin/python -B tests/unicorn_padding/check.py --study quick_check --completed 2
```

仅当旧环境同时使用 Ray 2.3.1 和 Pydantic 2 时，入口才会加载 `.ray-compat`。如需在该旧环境中运行，可用以下命令准备兼容包。当前项目使用 Ray 2.10.0，请跳过这一步。

```bash
uv pip install --python .venv/bin/python --target tests/unicorn_padding/.ray-compat --no-deps pydantic==1.10.27
```
