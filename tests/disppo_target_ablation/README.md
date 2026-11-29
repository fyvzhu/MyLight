# 标量 TD(λ) 对照与策略匹配的 Critic 诊断

本目录独立于已有 `tests/disppo_optimization/` 实验。只读复用其冻结源码、配置、
MaxPressure 参考及 A/C 归档结果，不修改旧实验、正式代码或全局 config.yaml。
默认旧实验为 `tests/disppo_optimization/results/hybrid_grid5x5_400/`。

## 实验定义

| 组 | 结构 | Critic 目标/损失 | 数据来源 |
|---|---|---|---|
| A baseline | 原标量 | 原带末端自举的折扣回报 + MSE | 复用旧实验 |
| B scalar_td_lambda | 相同原标量 | TD(λ=0.95) + MSE | 新增训练 |
| C disppo | 完整分位数 Critic | 分布式 TD(λ) + Quantile Huber | 复用旧实验 |

B 只覆盖采样器的 Critic 目标缓冲区，保留 Actor 原标量 GAE，λ=0.95。
没有新增网络参数、额外前向或随机数消耗。A→B 研究目标变化；B→C 研究完整分布式
价值学习（表示和对应损失）的变化，不能进一步单独归因于头结构或损失。

新实验完整复制旧实验源码与 A 配置，保持总预算 400、六 Worker、3600 秒、
每轮 239 个有效训练转移、Actor/Critic 各六 epoch、验证间隔 50、checkpoint 间隔 25。
这些值读取原冻结实验，而非当前项目配置。B 从相同随机初始化开始，不从旧模型续训。
首次初始化权重及首批公共采样必须与旧 A/C 哈希相同；在第一次 PPO 更新之前检查，
不一致立即报错，避免在不匹配的条件下继续训练。

## 建议的手动执行顺序

### 1. 先诊断已有 A/C 第 200 轮模型

```bash
cd /root/autodl-tmp/Unicorn-main
.venv/bin/python -B -u tests/disppo_target_ablation/diagnose.py \
  --stage 200 --methods baseline disppo
```

首次运行会自动准备独立 B 实验的源码和配置，**不会启动 B 训练**。
诊断为低优先级 CPU 单线程、本地 Runner，不启动 Ray，不更新 Actor/Critic。
每个方法使用其自身冻结策略，默认采集三个诊断交通种子 32361/32362/32363，
与验证集、保留测试集分开。完整终端输出也保存在各方法 `console.log`。

### 2. 只训练新增 B 到 200 轮

```bash
.venv/bin/python -B -u tests/disppo_target_ablation/run.py --until 200
```

默认沿用旧实验的 GPU 更新设备，六个独立 CPU 采样 Worker。不会重跑 A/C。
输出已有时自动校验并恢复；也可显式使用 `--resume`。
实时输出 Worker、训练轮数、Actor/Critic epoch、验证及评测进度，无新输出 30 秒有心跳。
达到 200 轮暂停，生成同预算 A/B/C 报告；独立训练种子为旧实验的种子 0。

如果中断，使用相同命令或：

```bash
.venv/bin/python -B -u tests/disppo_target_ablation/run.py --resume --until 200
```

需要先运行 100 轮也支持 `--until 100`，之后恢复至 200；总预算始终固定为 400。
后续 `--until 400` 可继续 B。A/C 若尚无 400 轮归档，合并报告会明确标记缺失，
不会自动训练、重评测或改写旧实验。

### 3. B 完成后做三组诊断

```bash
.venv/bin/python -B -u tests/disppo_target_ablation/diagnose.py \
  --stage 200 --methods baseline scalar_td_lambda disppo
```

默认条件相同时，已有 A/C 诊断按模型、源码、种子和诊断参数校验缓存后跳过，
仅采集 B。也支持 `--methods hybrid_low hybrid_high` 检查旧混合方案。
默认比较 `final`；`--endpoint best_att` 或 `best_queue` 会使用各组真正选中的轮次，
并在报告记录它们，不把不同轮次冒充相同训练端点。

## 诊断参考与边界

参考为该模型**自身策略**在新轨迹上产生的有限视野折扣回报样本。
不使用任何 Critic 的末端预测自举，避免模型给自己制作参考答案。
默认计算 H=80/120/160，主表 H=120；各视野使用完全相同的早期状态锚点，步长为 5。
每条 240 状态轨迹中，只使用有足够后续奖励的状态，因此默认主要覆盖前约 20 分钟。

这不是精确的条件期望 Vπ 真值：RMSE/MAE 包含轨迹噪声及有限视野偏差。
报告同时给出不同 H、尾部折扣系数、回报标准差、归一化误差、EV 和平均偏差。
同交通种子也不代表不同策略访问相同状态，不能单凭诊断表归因分布式架构优劣。

Actor 和 Critic 的 VAE 即使在 eval 模式仍会采样。脚本用固定三次潜变量噪声前向
计算平均预测和噪声标准差。GAE 到蒙特卡洛样本优势的距离/符号一致率是有噪声代理，
不命名为真实优势准确率。不同参数用独立诊断目录，不能混合排名。

梯度探针使用一条完整的单 Worker 239 步轨迹：

- 使用实际训练目标与原 VAE、对比损失，记录共享骨干各任务梯度范数。
- 对分位数模型记录均值 MSE 方向与分位数方向的夹角、范数比、分位数跨度和 Huber 区间比例。
- 纯 DisPPO 没有 MSE 主任务，其 MSE 方向只是诊断比较方向；H1/H2 的两项才是真实共同任务。
- 记录全 Critic 裁剪前范数和理论全局缩放系数，不进行参数更新。
- 正式训练有六 Worker，VAE KL 为 sum，因此单 Worker 比例不能直接当作正式训练比例。

## 输出位置

默认独立目录：`tests/disppo_target_ablation/results/grid5x5_td_lambda/`。

- `protocol.json`：引用旧实验、源码/配置/脚本哈希、种子及固定预算。
- `pairing.json`：B 与旧 A/C 的公共初始化和首批数据校验。
- `cases/scalar_td_lambda_seed_0/train.log`：B 完整训练日志。
- `cases/.../stages/200/`：B 的模型、选模记录、验证评测。
- `reports/stage_200/validation/report.md`、`summary.json`、`metrics.csv`：A/B/C 合并报告。
- `diagnostics/stage_200_final_<参数签名>/report.md`、`summary.json`：诊断汇总。
- `diagnostics/.../<方法>/results.json`：逐交通种子指标、梯度及诊断限制。
- `diagnostics/.../<方法>/samples_seed_*.npz`：回报、预测和锚点等小型审计数据。

原实验 A/C 的数据只读。复用结果包含原模型和报告哈希。
本目录不运行原实验的保留测试集；三组阶段比较仍是开发验证集。
额外初始化 `--reference`、`--seed`、`--device` 仅首次有效；恢复使用被冻结的值。

不训练而重新汇总已有 B/A/C 结果：

```bash
.venv/bin/python -B tests/disppo_target_ablation/analyze.py --until 200
```

## 自检

```bash
.venv/bin/python -B -u tests/disppo_target_ablation/check.py \
  --output tests/disppo_target_ablation/results/新的自检目录
```

使用独立 CPU Ray 集群和短轨迹检查 A/B/C、连续/恢复、模型端点修复与诊断。
另检查实际 3600 秒轨迹、239×150 的 TD 目标递推、Actor GAE/RNG/更新保持不变，
以及诊断损失分解与正式 Critic 六 epoch 更新逐位一致。
自检含少量训练，只用于检查实现，不用于比较研究效果。
不安装新依赖、不使用 GPU、不连接或停止其他训练集群/持久终端。
