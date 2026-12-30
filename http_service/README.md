# MyLight 信号控制服务

SUMO Agent 只需配置服务地址和密钥。它上传路网、车流和可选的站点文件，在本地校验结果、生成报告和重建回放配置。服务器对每个所选算法运行一次。接口约定见 [SUMO Agent 联调文档](https://github.com/fyvzhu/SUMO-Agent/blob/1dd623dd1243d16b32e6d85d121518915ead6b6c/docs/mylight-api.md)。

## 第一次联动

### 1. 在 AutoDL 服务器启动

服务启动时自动读取 `Unicorn-main/http_service/.env` 中的 `MYLIGHT_API_KEY`。当前服务器已经生成固定密钥，只需将它复制到本地 SUMO Agent 根目录的 `.env` 一次。请在私密终端或编辑器中查看，避免把密钥发到聊天或提交到 Git。

新部署时，若该文件不存在，将 `.env.example` 复制为 `.env`，填入随机密钥并执行 `chmod 600 http_service/.env`。文件存在但密钥为空时启动会报错。非空的系统环境变量优先，如果当前终端曾手动导出旧密钥，可先执行一次 `unset MYLIGHT_API_KEY`。

日常启动只需执行以下命令并保持终端运行。

```bash
cd /root/autodl-tmp/Unicorn-main
source ../software/sumo-env.sh
sumo --version | head -1
test -r ../项目联动/测试模型/Unicorn/best_model.pkl && echo '模型文件可读'
.venv/bin/python -B -m http_service.main
```

服务和所有学习算法使用同一个 Python 3.10 环境。迁移服务器时先按 [SUMO_SETUP.md](../md文档/SUMO_SETUP.md) 准备原生 SUMO 1.16.0，再从项目根目录安装依赖。

```bash
uv sync --locked
uv pip check --python .venv/bin/python
```

[service_config.yaml](service_config.yaml) 中的模型路径相对 Unicorn-main 解析。只使用可信的服务器权重。模型缺失或校验失败会禁用对应算法。更换权重、配置或密钥后重启。默认只监听 127.0.0.1:8800。未设置密钥时只接受回环地址，SSH 转发在服务端也表现为回环连接，建议始终设置密钥。服务面向可信的单个 Agent 部署，请勿开放公网端口或把密钥交给浏览器、聊天模型。

### 2. 在本地 Windows 建立 SSH 隧道

从 AutoDL 登录指令取出 SSH 端口和主机名，替换下面两个占位符，保留此 PowerShell 窗口。SSH 端口和服务端口是两个不同的值。

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8800:127.0.0.1:8800 -p <SSH端口> root@<SSH主机名>
```

如果本地 8800 已占用，仅将 `-L` 中第一个端口换为 18800，并把下文中本地访问地址的端口相应改为 18800。

### 3. 配置本地 SUMO Agent

将下列变量合并到 **SUMO Agent 根目录** 的 `.env`。保留已有数据库、模型、SUMO_HOME 等设置。地址只填根 URL，密钥只填值，不带 Bearer 前缀。

```dotenv
MYLIGHT_BASE_URL=http://127.0.0.1:8800
MYLIGHT_API_KEY=与服务器一致的密钥
MYLIGHT_TIMEOUT_SECONDS=7200
HTTP_TIMEOUT_SECONDS=45
```

在本地 SUMO Agent 根目录另开 PowerShell，验证 SSH 隧道与认证。下例适用于未加引号的简单密钥。

```powershell
$key = ((Get-Content .env | Where-Object { $_ -match '^MYLIGHT_API_KEY=' }) -split '=',2)[1].Trim()
(Invoke-RestMethod 'http://127.0.0.1:8800/v1/algorithms' -Headers @{Authorization="Bearer $key"}).algorithms
```

应看到 fixed_time、max_pressure、greedy、unicorn 的 enabled 都为 True。HeteroLight 默认关闭。已经启动的 Agent 需要重启后端才能读到新配置。按已有安装方式启动，若使用项目自带的 MySQL 容器，先执行 `docker compose up -d mysql` 并等待数据库就绪。

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

再从本地 Agent 根目录另开一个窗口启动已安装依赖的前端。

```powershell
cd frontend
npm run dev
```

### 4. 用 5×5 路网跑通第一单

将服务器 `maps/grid_network_5_5/` 的 `grid_network_5_5.net.xml` 和 `grid_network_5_5.rou.xml` 下载到本地。访问 <http://127.0.0.1:5173/>，同时上传这两个文件，发送以下内容。

> 使用附件中的路网和车流，对比固定配时、最大压力、贪婪（greedy）与 Unicorn，固定配时为基准，主指标 ATT。仿真从 0 到 3600 秒，每个算法使用种子 42，保存到默认目录。

核对策略、时段与输入，确认上传。应看到四种算法各完成 1/1。Agent 根据本次场景的 ATT 排名，并提供每种算法的指标、图表和回放。首次加载模型可能稍慢。

## 可选的 基线控制器

基线位于 [baselines](../baselines/README.md)。使用项目根目录的 uv 环境完成训练后，在启动本服务的终端设置 `MYLIGHT_BASELINE_MODELS`，或修改 [service_config.yaml](service_config.yaml) 的 `baselines.models`。值为部署根目录，每个算法使用 `<根目录>/<算法 ID>/models/model_manifest.json` 及同目录权重。请只注册来自受信任训练任务的最佳模型。两项都未设置时，这些基线全部禁用，原有控制器仍可用。

服务核对训练更新次数、算法 ID、模型角色、种子隔离、Grid5 配时、路网映射及文件摘要。基线只接受与 `maps/grid_network_5_5/grid_network_5_5.net.xml` 字节相同的网络文件，可上传与它相容的车流。表单、认证、事件、结果与回放沿用 v1 接口，允许混合提交规则控制器和学习控制器。服务端在共享环境的独立进程中执行 CPU 推理，基线日志在 `log/baselines/<算法 ID>/service-*.log`。参见[部署示例](../baselines/README.md)和[联动测试](../baselines/tests/test_service.py)。

## 实现与运行边界

- [main.py](main.py) 提供算法发现、提交、状态、进度、取消、下载六个接口。[jobs.py](jobs.py) 用 SQLite 记录幂等标识和事件。Linux 上每个工作目录使用一个服务进程，默认最多同时运行五个算法，各自使用独立子进程和临时目录。优先安排模型检查，下载清单仍保持请求顺序。任一算法失败则整单失败，不提交部分比较结果。
- [scene_adapter.py](scene_adapter.py) 读取上传路网，按受控连接顺序展开共用 linkIndex 的连接。已知路网逐字节、逐控制器核验配置和检测器。其他路网使用车道观测，无需登记名称。超过 64 灯的外部路网按相位与连接布局共享六位类型编码，控制器 ID、动作和时序各自独立。类型编码或路口特征超出模型表示范围时拒绝推理。
- [service_env.py](service_env.py) 与 [worker.py](worker.py) 复用 MATSC_Env、Tls、评测器、模型加载器和原生指标。车流保持上传内容，不调用场景生成器。保持原控制策略的黄灯过渡，按请求时长截断最后一个决策周期。[tls_exporter.py](tls_exporter.py) 在这一次仿真中逐秒记录全部信号灯，合并连续相同状态。协议要求导出 offset 为 0，非零起点由 Agent 重建配置时校正。
- 在线接口要求 `seeds=[42]` 和 `replay_seed=42`，SUMO 和算法策略均使用该种子。每种算法的 `metrics.json` 含一条 episode，回放文件位于 `<算法ID>/seed_42/`。结果包包含原始场景、manifest、各算法 metrics.json、traffic.csv、trip.csv、时序 .tls.add.xml 和 .sumocfg。本地以 Agent 校验后生成的配置回放。跨版本 SUMO 可能产生不同车辆行为。
- 终端及 `http_service/log/service.log` 记录任务编号和状态，`log/worker-进程号.log` 记录场景、算法、轮次与异常。日志按 10 MB 轮换，保留期 7 天。按任务号定位可用 `grep -F 'eval_实际编号' http_service/log/*.log`。默认工作目录为 `http_service/work`，可通过 MYLIGHT_WORK_DIR 指定独立目录。成功任务只保留 ZIP，24 小时后清理。超时 6600 秒，取消会停止整个算法进程组。服务重启后中断任务标记为 interrupted，需要重新提交。
- HTTP 401 时核对密钥和后端重启情况。找不到算法时检查模型路径和日志。invalid_demand 时检查车流道路 ID、公交站和附件。scene_incompatible 时先单独选择规则算法，再核对模型维度。上传必须是自包含的 XML，禁止外部文件和输出指令。

## 测试和复现

所有测试位于 [http_service_tests](http_service_tests/)。单元与任务生命周期测试会自行启动临时服务。实际联调需要先启动第 1 步的服务，并在测试终端加载 SUMO 环境、设置相同的 MYLIGHT_API_KEY。命令从 Unicorn-main 运行。

```bash
source ../software/sumo-env.sh
.venv/bin/python -B -m unittest discover -s http_service/http_service_tests -p 'test_*.py' -v
.venv/bin/python -B -m http_service.http_service_tests.integration --cases grid_network_5_5 --algorithms fixed_time max_pressure greedy unicorn --replay --end 3600 --output http_service/work/checks/grid5-seed42.json
```

默认矩阵按当前权重能力分开提交规则和不兼容模型，检查幂等重试、事件游标、ZIP 文件清单、输入摘要、单次评测的 CSV 与指标，并用 SUMO 核对种子 42 的灯态、逐秒到达数与逐车耗时。更换兼容权重后可显式传 `--algorithms fixed_time max_pressure greedy unicorn`。用 `--cases` 指定下表的场景名，使用 `--begin` 和 `--end` 指定时段。

另有 [agent_smoke.py](http_service_tests/agent_smoke.py)，请在已安装 SUMO Agent 依赖的 Python 3.11+ 环境运行。它直接调用 Agent 的算法目录、选择、上传、轮询、下载、结果校验与汇总代码，需要支持单种子协议的 SUMO Agent 源码以及服务地址和密钥。如果相邻目录是旧版，请将新版源码根目录加入 `PYTHONPATH`。不会启动前端、数据库、语言模型或 GUI。

下表为此前版本的场景兼容性测试记录。

| 场景 | 历史测试窗口 | 灯数 | 最大 movement / 相位 | 三种规则 | Unicorn |
| --- | --- | ---: | ---: | --- | --- |
| grid_network_4_4 | 0–160 秒 | 16 | 36 / 8 | 通过 | 超出模型维度 |
| grid_network_5_5 | 0–160 秒 | 25 | 12 / 5 | 通过 | 通过 |
| shenzhen_network_29 | 0–420 秒 | 55 | 26 / 3 | 通过 | 超出模型维度 |
| shenzhen_network_55 | 0–240 秒 | 55 | 26 / 3 | 通过 | 超出模型维度 |
| campus（广州大学城） | 0–420 秒 | 324 | 4 / 1 | 通过 | 通过 |

- 测试权重为 `../项目联动/测试模型/Unicorn/best_model.pkl`，更新步 2200，最大 12 个 movement、5 个相位，单个 movement 有 8 维特征。服务沿用原生 apply_schema 校验，不截断流向或动作。想用同一权重覆盖全部场景，模型至少应能表示 36 个 movement 和 8 个相位，并与原观测架构兼容。
- 深圳的两个目录共用相同路网。外部评测覆盖全部 55 灯，29 的结果不代表原论文的 29 灯子集。29 使用原有合并车流，55 由测试端把 .sumocfg 列出的公交线路、乘用车、货车和公交车按出发时间归并成单份车流，均附带原站点。另测过 55 的乘用车单独输入，窗口为 0–420 秒。
- 广州大学城取自 `项目联动/SUMO-Agent/tests/results/branch-matrix/` 的 `gen/ng-place_area-full.net.xml` 与 `campSeed/tg-random-full.rou.xml`。324 个控制器各仅有一个可选绿灯，无法区分调度策略。SUMO 1.16 无法识别路网 disallow 内七个新版车型，仿真与同版本回放检查使用仅移除这些禁行名称的兼容副本。ZIP 内原件仍逐字节一致。Agent 默认直接使用原网，本地若也使用 1.16，请先按下方命令生成兼容副本，下载后用它和原车流一起提交。不能据此断言原网在 1.16 可直接回放。

```bash
.venv/bin/python -B - <<'PY'
from pathlib import Path
from http_service.service_env import prepare_network
source = Path("../项目联动/SUMO-Agent/tests/results/branch-matrix/gen/ng-place_area-full.net.xml")
target = Path("http_service/work/campus-1.16.net.xml")
target.parent.mkdir(parents=True, exist_ok=True)
print(prepare_network(source, target))
PY
```
