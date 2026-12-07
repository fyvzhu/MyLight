# 已发布的四组评测模型

每个约9.4MiB，总计39,310,668字节（约37.5MiB），不需要Git LFS。
文件原样上传，SHA256与原评测身份记录完全一致。

| 模型 | 1500轮预算内选中的实际轮次 | 文件 |
|---|---:|---|
| Unicorn | 1050 | [best_att.pkl](../../results/screen_v1/cases/unicorn/stages/1500/best_att.pkl) |
| A | 1050 | [best_att.pkl](../../results/screen_v1/cases/a/stages/1500/best_att.pkl) |
| B | 750 | [best_att.pkl](../../results/screen_v1/cases/b/stages/1500/best_att.pkl) |
| C | 950 | [best_att.pkl](../../results/screen_v1/cases/c/stages/1500/best_att.pkl) |

`1500`是选模搜索的训练预算，并不表示四个模型都来自第1500轮。
`models.json`记录大小和哈希；raw/<方法>/evaluation_identity.json给出原评测模型身份。
各组自己的source、manifest与settings也已提供；A修改动作时钟，B/C有不同的附加输入，
不能拿正式根目录的原Unicorn类或B的特征定义直接加载其他模型进行等价评测。

## 下载后评测

安装项目依赖及SUMO 1.16.0，在Unicorn-main根目录执行：

```bash
.venv/bin/python -B -u tests/traffic_suite/evaluate.py \
  --study tests/traffic_suite/results/screen_v1 \
  --methods unicorn a b c --until 1500 --endpoint best_att
```

默认沿用CUDA、10个正式评测交通种子、策略种子21、3600秒和概率采样。
原始大型评测输出没有上传，因此新下载会重新生成本地结果，不会重新训练。
CPU可显式加`--device cpu`，但这会改变原CUDA评测的随机/数值协议，不能保证逐数复现。
不要在已有CUDA评测缓存中改设备；本机已有同一评测缓存时会跳过。

仅上传了这四个best_att模型；终点final和完整full优化器/RNG/Worker状态仍留本机。
它们可用于推理或另行设计的迁移初始化，不能用作同次训练的严格中断恢复。
新训练请使用新的study路径，例如：

```bash
.venv/bin/python -B -u tests/traffic_suite/run.py \
  --study tests/traffic_suite/results/screen_v2 \
  --methods unicorn a b c --until 300 --parallel 2
```

原本机screen_v1训练/结果未被改写，正在运行的其他进程未操作。
