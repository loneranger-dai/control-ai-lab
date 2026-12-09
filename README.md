# Control AI Lab

一个面向控制算法学习与复现的 Windows 本地实验室。使用数值模型和 MuJoCo 运行滑台、倒立摆与 Franka Panda 实验，通过 CLI 或 Streamlit 查看轨迹、回放诊断和导出报告。Ollama 为调参、任务预览和复盘提供可选的本地模型接口。

## 核心特性

| 实验 | 可复现内容 |
| --- | --- |
| 单轴滑台 | PID 限幅与抗积分饱和、频域分析，以及同一噪声工况下的 PID 与 LQR＋卡尔曼滤波对照 |
| 倒立摆 | 能量起摆与 LQR 稳摆、扰动恢复、带轨道和推力约束的滚动时域 MPC |
| Panda | 关节跟踪、逆运动学、动态抓放、全身 QP-CBF、拟人臂避障、阻抗与计算力矩控制 |
| 感知与复盘 | MuJoCo 离屏 RGB-D、球体定位与跟踪、逐帧遥测、Plotly 曲线和实验报告 |
| 本地模型 | 用 JSON Schema 限定参数与动作输出。仿真复算参数效果，程序生成基于遥测的诊断，支持离线规则模式 |

在一组 ±0.296 m 的倒立摆轨道对照中，LQR 和 MPC 的小车峰值偏移分别为 0.307 m 和 0.282 m，MPC 在该仿真中无越界。在 30 组带深度噪声及短遮挡的 Panda 到达盲测中，RGB-D 全身控制加入逃逸策略后从 15 组完成增至 24 组，无碰撞场景从 30 组变为 29 组。

## 系统架构

```mermaid
flowchart LR
    User["CLI / Streamlit"] --> Experiment["实验配置与任务"]
    User -.-> Model["本地 Ollama / Qwen3"]
    Model --> Validation["JSON Schema 和动作校验"]
    Validation --> Experiment
    Experiment --> Control["PID / LQR / MPC / QP-CBF / 力矩控制"]
    Control --> Plant["滑台数值模型 / MuJoCo"]
    Plant --> State["状态或离屏 RGB-D"]
    State --> Estimate["状态估计"]
    Estimate --> Control
    Plant --> Trace["轨迹 / 碰撞与误差指标"]
    Control --> Trace
    Trace --> Review["时间轴 / 规则诊断 / 报告"]
    Review -.-> Model
```

## 技术栈

- **数值与优化**　Python 3.12、NumPy、SciPy、python-control。
- **物理与渲染**　MuJoCo 3.3.7、Pillow。Panda 模型由脚本从固定的 MuJoCo Menagerie 提交获取。
- **界面与测试**　Streamlit、Plotly、pytest。
- **可选本地推理**　Ollama 0.40.19、默认 `qwen3:8b`、jsonschema。项目不依赖 PyTorch。

完整的 Windows Python 依赖见 [锁文件](requirements-win-py312.lock)。程序、权重、缓存和实验产物由脚本放在项目目录下。

## 快速开始

### 1. 创建环境

使用 Windows 11 x64、Python 3.12 x64（含 `py` 启动器）和 PowerShell。从 GitHub 克隆后，在空间充足的盘符下进入项目根目录。准备模型权重时还需要额外的下载和磁盘空间。

如果本地脚本被 PowerShell 的执行策略拦截，且你已审阅脚本，可在当前会话运行 `Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned`。组织的组策略优先。[PowerShell 执行策略](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_execution_policies)

```powershell
. .\scripts\env.ps1
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --prefer-binary -r requirements-win-py312.lock
.\.venv\Scripts\python.exe -m pip check
```

### 2. 运行实验与网页

先跑无需模型服务的实验。Panda 的资产下载只需要执行一次。

```powershell
.\.venv\Scripts\python.exe -m control_lab axis --scenario compare
.\.venv\Scripts\python.exe -m control_lab cartpole --scenario compare
.\scripts\fetch-panda.ps1
.\.venv\Scripts\python.exe -m control_lab panda --demo dynamic-pick-place
.\.venv\Scripts\python.exe -m pytest -q
```

手动启动网页后，访问本机 `http://127.0.0.1:8501`。在侧栏选择「V5 高级实验」可切换到倒立摆和黑匣子。黑匣子读取 CLI 实验在 `artifacts/` 下生成的轨迹。

```powershell
.\.venv\Scripts\python.exe -m streamlit run web/app.py
```

### 3. 启用本地模型（可选）

在另一个 PowerShell 会话中运行安装脚本。脚本校验便携版 Ollama 下载、启动回环服务并准备 `qwen3:8b`。如果 11434 已被其他 Ollama 实例占用，先关闭该实例。

```powershell
. .\scripts\env.ps1
.\scripts\ollama-phase0.ps1
.\.venv\Scripts\python.exe -m control_lab axis --scenario compare --llm
```

完成第 3 步后，也可双击 `run.bat`，启动 Ollama 和 Streamlit，并在 Edge 或 Chrome 打开页面。仅运行仿真或使用预设时，可继续用第 2 步的 Streamlit 命令。

Ollama 固定使用本机回环地址 `127.0.0.1:11434`。启动前在 PowerShell 中设置 `$env:LAB_OLLAMA_MODEL`，可更改 CLI 模型和网页的默认选项。第 3 步的安装脚本准备的是 `qwen3:8b`。选用 `qwen3:4b` 时需在同一 Ollama 模型目录中另行准备权重。配置见 [.env.example](.env.example) 和 [scripts/env.ps1](scripts/env.ps1)。

### 4. 复现盲测（可选）

从空的产物目录依次生成冻结策略基准、独立盲测结果和逃逸配对结果。各命令的默认输出目录须尚未存在。产物包含 CSV、JSON 摘要及逐次轨迹。

```powershell
.\.venv\Scripts\python.exe -m control_lab.panda.benchmark --round 2 --palm-wings --standoff 0.032 --alpha 4.0 --tangent 0.12 --vision-buffer 0.012 --upward-bias -0.50
.\.venv\Scripts\python.exe -m control_lab.panda.validation_v4 ood
.\.venv\Scripts\python.exe -m control_lab.panda.validation_v5
```

## 效果展示

| 建议素材 | 放置位置 | 建议画面 |
| --- | --- | --- |
| Panda 动态抓放 GIF | `docs/media/panda-dynamic-pick-place.gif` | 夹爪带载绕开移动球并把方块放到目标区 |
| 倒立摆控制对照 | `docs/media/cartpole-mpc.png` | LQR 与 MPC 的位置曲线和轨道边界 |
| 黑匣子复盘截图 | `docs/media/telemetry-replay.png` | 时间轴、选中帧指标和对应的诊断 |

<!-- 素材准备好后可使用此引用。 ![Panda 动态抓放](docs/media/panda-dynamic-pick-place.gif) -->

运行时生成的日志、轨迹和报告保存在 `artifacts/`。发布展示图时，把已检查的精选素材放在 `docs/media/`。

## 许可证与第三方资产

本仓库的项目代码与文档采用 MIT 许可证。[LICENSE](LICENSE)

Franka Emika Panda 的 MJCF 和网格来自 Google DeepMind 的 MuJoCo Menagerie，沿用其 Apache-2.0 许可证。`scripts/fetch-panda.ps1` 从固定提交获取资产，写入 `assets/menagerie/franka_emika_panda/` 并保留上游 `LICENSE`。[Panda 模型来源](https://github.com/google-deepmind/mujoco_menagerie/tree/8161bba264d7fa7c99ca301e91e7fb44737676ad/franka_emika_panda)
