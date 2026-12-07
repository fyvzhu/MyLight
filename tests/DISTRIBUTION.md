# 下载后的运行说明

本次发布包括A–F/原B、独立重构B、六个marl_transfer方法、六个llm_marl_lab方法
及其共享依赖、测试和使用说明。算法代码是本项目的交通适配实现，不是原论文的逐行复现。

## 冻结源码与输出分开

这些新框架复用 `tests/traffic_suite/results/screen_v1` 的原生交通环境和协议。
因此该目录下面**有选择地**随Git提供以下必要文件：

- `protocol.json`：固定配置、源码校验和与协议。
- `native/`、`framework/`：40个原生文件与13个框架文件。
- `cases/unicorn/`、`cases/a/`、`cases/b/`、`cases/c/`的`manifest.json`、`settings.json`和`source/`：
  冻结代码及静态路网输入，用于登记/校验来源和保留原B实现。

这些源码/静态输入合计约4.8MB（文件逻辑大小），不是训练输出；虽然路径叫results，也必须保留。
另已提供四组1500轮预算内选出的`stages/1500/best_att.pkl`（合计约37.5MiB），对应已发布对比报告。
不提供完整优化器/续训状态、逐步轨迹或大型仿真日志。加载与评测说明见
[模型说明](traffic_suite/reports/unicorn_abc_1500/MODELS.md)。
缺少同预算历史结果时，报告明确留空；不会自动重训基线。

`tests/*/results`的其他新输出、Python/pytest缓存、超大模型不纳入本次提交。
当前机器正在运行的实验继续使用各自已冻结的源码和输出，上传不影响其进程。

## 安装环境

使用项目根目录README和依赖清单安装Python环境、PyTorch、Ray及SUMO 1.16.0/libsumo。
这些脚本当前预设SUMO目录为项目上一层的`software/sumo-1.16.0`；按此目录安装或建立链接。
运行命令中的`.venv/bin/python`是虚拟环境路径，不随Git上传。
GPU训练需要CUDA版PyTorch；纯CPU试运行可用各框架的`--device cpu`。

所有训练命令都在项目根目录执行，各框架README分别给出中断恢复与后续扩展命令。
不要把不存在的历史checkpoint当作新训练的必要条件。

## 没有历史权重时

- A–F/原B可用traffic_suite入口从0开始，但下载者应使用新study（如screen_v2），保留已发布screen_v1评测快照。
- 新重构B用b_service_lab入口，保留原B，不自动启动基线训练。
- marl_transfer与llm_marl_lab登记已打包的Unicorn源码/协议，可创建新算法实验；
  只有比较历史成绩时才需要另行提供匹配的基线输出。
- MAICC/DoF需要离线数据；可以仅用规则控制器采集，不依赖Unicorn历史模型：

```bash
.venv/bin/python -B -u tests/llm_marl_lab/collect_data.py \
  --output tests/llm_marl_lab/results/offline_v1 --episodes 120
```

如另有已经训练的Unicorn，可以按README额外提供`--unicorn-checkpoint`，并登记教师训练成本。
已有模型、离线数据和真实训练结果不会因为代码上传而自动生成。

## 发布核验

2026-12-07已将Git暂存区独立导出到不含本机训练输出的新目录：A–F、重构B、
marl_transfer与llm_marl_lab均成功准备实验配置；四套单元检查共144项，8项按环境条件跳过，
其余通过。该检查未启动长训练；SUMO/CUDA等系统依赖仍须按上文安装。
记录见 `cleanup_records/2026-12-07-release-check.json`。
