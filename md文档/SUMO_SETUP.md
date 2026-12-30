# SUMO后端设置

项目根目录的 `config.yaml` 控制训练轮数上限和训练、评测环境的SUMO后端：

```yaml
max_episodes: 3000

sumo:
  backend: libsumo

evaluation:
  algorithm: Unicorn
  checkpoint: null
  network: grid_network_5_5
  seeds: [1000, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900]
  policy_seed: 21
  max_steps: 3600
```

`sumo.backend` 只接受 `libsumo` 或 `traci`，默认是 `libsumo`。
`max_episodes` 必须为正整数，是训练轮数上限的唯一配置来源。
`driver_unicorn.py` 和 `driver_heterolight.py` 的训练循环都读取这一数值；
`parameters.py` 仅传递 YAML 的值，不再保存独立的3000默认值。
修改后重新启动训练生效，运行中的进程不会热加载配置；训练循环的计数方式保持原样。

配置从项目根目录读取，不依赖启动时的当前目录。其余训练参数仍在
`parameters.py`。评测选择、模型、路网、种子和时长均在 `evaluation` 中设置。
实际配置记录在每次运行目录的 `config.yaml` 中，目录说明见 `OUTPUT_LAYOUT.md`。
修改后重新启动训练或评测进程生效。没有自动回退或第二套配置入口。

两种后端共用环境、路口、采样和奖励逻辑。车辆/探测器动态查询每次仿真
步进失效，探测器列表每次启动失效；信号向量、掩码和路口属性按环境缓存，
每次初始化或启动仿真重新构造。所有探测器、trip、statistic等文件输出保留。
libsumo在各Ray采样进程中独立运行，每个进程只运行一个SUMO仿真。

## 在统一环境中安装 libsumo

准备好下文列出的 SUMO 源码和编译产物后，从项目根目录执行 `source ../software/sumo-env.sh`、`uv sync --locked`。uv 使用 `scripts/install_libsumo.py` 作为本地构建后端，绑定当前 SUMO 原生库。可用 `uv run --locked python -c 'import libsumo; print(libsumo.getVersion())'` 验证。移动或重编译 SUMO 后，请更新 `SUMO_HOME` 并执行 `uv sync --locked --reinstall-package libsumo`。

## 手动安装同版本 libsumo（可选）

本项目使用SUMO 1.16.0。运行时会检查实际引擎版本。Python 3.10环境中已
存在的PyYAML、setuptools、wheel、traci和sumolib不需重新安装。
新增依赖及本机安装记录见 `sumo_requirements.txt`。

先按照原SUMO安装教程从1.16.0源码构建原生SUMO（包含FOX/GUI支持）。
本机现有路径为 `/root/autodl-tmp/software/sumo-1.16.0`。该目录应包含
`src/`、`build/src/config.h`、`bin/sumo` 和 `bin/libsumocpp.so`。
保留该目录，因为绑定需要链接其中的原生库。无需重新编译现有SUMO。

在Unicorn项目根目录，使用该项目的解释器执行：

```bash
uv pip install --python .venv/bin/python 'swig==4.2.1'

.venv/bin/python scripts/install_libsumo.py \
  --sumo-home /root/autodl-tmp/software/sumo-1.16.0 \
  --log-dir /root/autodl-tmp/software/unicorn-libsumo-1.16.0

.venv/bin/python -c 'import libsumo; print(libsumo.__file__); print(libsumo.getVersion())'
```

安装脚本用当前解释器构建并安装 `libsumo==1.16.0` wheel，读取现有SUMO的
头文件与原生库，不修改SUMO源码或现有二进制文件。SWIG和libsumo都安装在
Unicorn虚拟环境内。脚本、正式模块及运行时均不引用 `tests/`。
其他机器需把命令中的SUMO目录和日志目录改成自己的实际位置。

本机已完成上述安装，正常启动训练不必重复执行安装命令：

```bash
source .venv/bin/activate
python -u driver_unicorn.py
```

如果使用原有Socket后端，只将 `config.yaml` 改为：

```yaml
sumo:
  backend: traci
```

上面是修改片段，其他配置保留。不要删除 `max_episodes` 和 `evaluation`。

此时仍使用相同的查询缓存及环境逻辑，通过现有 `SUMO_HOME` 查找
SUMO 1.16.0可执行程序。
