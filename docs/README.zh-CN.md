<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.svg">
    <img src="brand/logo.svg" width="390" alt="MiniCARLA">
  </picture>
</p>

<p align="center"><strong>面向驾驶决策的语义鸟瞰图仿真环境</strong></p>

<p align="center">
  <a href="../README.md">English</a> ·
  <a href="#使用指南">使用指南</a> ·
  <a href="#gymnasium">Gymnasium</a> ·
  <a href="#并行仿真">并行仿真</a> ·
  <a href="#原版-carla-验证">原版 CARLA 验证</a> ·
  <a href="#性能">性能</a>
</p>

**MiniCARLA** 把路网、交通信号和交通参与者状态编码成以自车为中心的语义鸟瞰图（BEV）。你的决策模块读取 BEV，输出转向、油门和制动。可以先在多个无渲染的 PhysX 环境中并行评估，再把同一个决策模块接到原版 CARLA 0.9.15 验证。全程无需相机或感知模型。

[![原版 CARLA Town01 路线 24721 第 42 帧的地图、自车视角和全部 88 个通道](overview.svg)](channels.svg)

**Bench2Drive 路线 24721，第 42 帧。** 前车的刹车灯刚亮。图中从左到右依次是 Town01 上的 64 米观察窗口、原版 CARLA 这一帧的语义叠加图和全部 88 个通道。其中 42 个通道有非零像素，圆点表示空通道。

[放大查看 88 个通道](channels.svg) · [通道名称与编号](bev_input.md#channel-order) · [运行环境与资产](gym_setup.md)

[**路线 24721 的闭环耗时**](#性能)按服务器结果文件的时间戳估算，原版 CARLA 约 **21.56 秒**，MiniCARLA 约 **3.42 秒**。两端均包含重置、决策与写盘。

## 使用指南

| 用途 | 从哪里开始 | 需要准备 |
| --- | --- | --- |
| 导出 BEV 图片和 NumPy 数组 | [离线示例](#快速开始) | CPU 和 C++ 编译器，仓库自带合成场景 |
| 接入自己的地图和逐帧数据 | [`DecisionEncoder`](bev_input.md) | 静态地图、自车包围盒和每步的状态快照 |
| 提取 Town01 路网、交通节点和两条场景路线 | [`--maps-only`](gym_setup.md#map-extraction-without-minicarla) | 原版地图文件和 Python 3.10 地图客户端 |
| 检查决策模块的输入输出 | [`MiniCARLA-Replay-v0`](#gymnasium) | 离线示例，动作会被记录，回放轨迹固定 |
| 控制车辆并检测首次碰撞 | [`MiniCARLA-v0`](#physx-闭环) | 原生库、实测车辆参数和路线碰撞几何 |
| 同时评估多个环境 | [`make_decision`](#并行仿真) | 已准备的 MiniCARLA 路线和 CPU 工作进程 |
| 在原版仿真器验证决策模块 | [`backend="carla"`](#原版-carla-验证) | 专用 CARLA 服务、匹配的客户端和 Bench2Drive 输入 |

### 快速开始

使用 `main` 分支，在仓库根目录执行以下命令。[离线示例](../examples/offline_bev.py)需要 64 位 Python 3.11 及以上版本、对应的开发头文件和 C++17 编译器。无需 GPU、UE、CARLA 服务或模型权重。

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-gym.txt
python tools/decision_build_encoder.py
export PYTHONPATH=python:tools
python examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

<details>
<summary><b>Windows</b> · PowerShell / Visual Studio x64 / Python 3.12</summary>

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-gym.txt
& $py tools/decision_build_encoder.py
$env:PYTHONPATH = "python;tools"
& $py examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

在当前 PowerShell 窗口中，下文的 `python` 命令用 `& $py` 执行。

</details>

示例用 21 帧合成状态覆盖 1 秒历史。打开 `offline_bev.png` 查看叠加图，或用 `np.load` 读取 `offline_bev.npy`，得到最后一帧的 `uint8[88, 128, 128]` 观测。车头朝上，每个像素代表 0.5 米。

### 选择决策输入

Gymnasium 示例固定返回 88 通道。需要其他输入时，使用 `DecisionEncoder` 或 `make_decision`。

| 设置 | 输出 |
| --- | --- |
| `channels=88` | 道路、导航、路权、信号、交通参与者、速度、朝向和历史轨迹 |
| `channels=["drivable", "route", "vehicle", "pedestrian"]` | 按指定顺序输出 4 个通道。需要 22 通道时传入 [22 个名称或编号](bev_input.md#select-channels)。整数预设只有 16、48 和 88。 |
| `size=0` | 跳过栅格化，直接读取 `obs["ego"]`、`obs["route"]` 和 `obs["actors"]` 等向量。 |

## Gymnasium

完成快速开始后，运行 `python -m examples.gym_bev` 即可回放 20 步。[示例模块](../examples/gym_bev.py)注册两个环境。下面的 `controller` 只处理路线上的红灯。接入自己的策略时，替换这个函数即可。

```python
import gymnasium as gym
import numpy as np
import examples.gym_bev
from carla_lite.decision import CHANNELS

def controller(bev):
    stop = bev[CHANNELS.index("route_red")].any()
    return np.array([0, 0, 1] if stop else [0, 0.25, 0], dtype=np.float32)

with gym.make("MiniCARLA-Replay-v0") as env:
    bev, info = env.reset(seed=0)
    while True:
        bev, reward, terminated, truncated, info = env.step(controller(bev))
        if terminated or truncated:
            print(info["frame"], bev.shape, terminated, truncated)
            break
```

回放输出 `20 (88, 128, 128) False True`。环境把动作记入 `info["requested_action"]`，然后读取脚本中的下一帧。

| Gymnasium 接口 | 格式 |
| --- | --- |
| 观测 | `uint8[88, 128, 128]` 单车语义鸟瞰图 |
| 动作 | `float32[3]` · 转向 `[-1, 1]` · 油门 `[0, 1]` · 制动 `[0, 1]` |
| 奖励 | 示例固定返回 `0.0`，可在自己的封装中定义任务奖励。 |

### PhysX 闭环

先[准备原生环境与路线 24721](gym_setup.md)。除了 UE 和 CARLA 下载包，目前还需要实测车辆参数、世界快照、碰撞几何和匹配的原生库。准备好后，运行 20 步闭环示例。

```bash
python -m examples.gym_bev --route 24721
```

接入自己的策略时，保留上面的循环，把 `with` 那一行替换为 `with gym.make("MiniCARLA-v0", route_id="24721", max_episode_steps=20) as env:`。PhysX 执行动作并生成下一帧观测。通过 `info["control"]` 查看实际控制量，通过 `info["collision"]` 检查碰撞。首次碰撞或路线完成时终止，达到时间上限时截断。

## 并行仿真

使用原生接口，以不同种子并行运行同一条已准备路线的两个独立副本。每行对应一个环境，传入形状为 `[N, 3]` 的动作数组。只重置已经结束的环境，其他环境保留历史。

```python
import numpy as np
from carla_lite import make_decision

with make_decision(["24721", "24721"], backend="mini", workers=2,
                   seeds=[0, 1], channels=88, size=128) as sim:
    obs = sim.reset()
    print(obs["bev"].shape)  # (2, 88, 128, 128)
    for _ in range(20):
        actions = np.array([[0, 0.25, 0], [0, 0.40, 0]], dtype=np.float32)
        obs, done, info = sim.step(actions)
        if done.any():
            print(info["frame"], info["collision"])
            obs = sim.reset(mask=done)
```

把固定动作替换成策略的批量输出。原生编码器会复用缓冲区，要保留的观测需先复制。使用 [`sim.asynchronous()`](../python/carla_lite/decision_async.py) 时，可用 `recv()` 取出先完成的进程批次，根据 `packet.rows` 确认对应环境，再用 `submit()` 提交动作。

## 原版 CARLA 验证

原生接口支持 `backend="mini"` 和 `backend="carla"`。[原版桥接接口](../python/carla_lite/decision_live.py)会重载地图并接管同步时钟。请使用专用 CARLA 0.9.15 服务，准备匹配的 Python 客户端、Bench2Drive 源码、`logs/b2d-stock/plan.json`、路线和车队资产。若客户端与策略使用不同的 Python 环境，通过 `CARLA_LIVE_PYTHON` 指定客户端解释器。

复用 Gymnasium 示例中的 `controller`。每个原版服务只运行一个环境，由一个工作进程同步推进，种子为 0。

```python
from carla_lite import make_decision

with make_decision(["24721"], backend="carla", channels=88, size=128,
                   host="127.0.0.1", port=2000, tm_port=8000) as sim:
    obs = sim.reset()
    while True:
        action = controller(obs["bev"][0])
        obs, done, info = sim.step(action[None, :])
        if done[0]:
            print(info["frame"][0], sim.details()[0]["reason"])
            break
```

若已有 CARLA 客户端负责推进世界，可使用[快照读取接口](../python/carla_lite/decision_live_snapshot.py)读取已完成的帧，避免重复推进。

## 性能

### 原版 CARLA 0.9.15 与 MiniCARLA 同路线对照

两端在同一台 RTX 4090 服务器上使用 `RasterDriver` 规则控制器，运行 **Bench2Drive 路线 24721**。它们分别根据各自的 88 × 128 × 128 观测、车速和限速独立决策，都在第 60 帧首次制动，无碰撞完成路线。

| 仿真器 | 交互步数 | 估算耗时 | 估算步数/秒 | 实时倍率 |
| --- | ---: | ---: | ---: | ---: |
| 原版 CARLA 0.9.15 | 601 | 21.56 s | 27.87 | 1.39× |
| MiniCARLA | 599 | 3.42 s | 174.94 | 8.75× |

这一轮 MiniCARLA 约节省 **18.14 秒**，每秒交互步数约为原版的 **6.28 倍**。根据前后两份结果文件的时间戳估算，包含重置、决策和写盘。每端各跑一次，原版重置时还会重载地图。两端报告任务完成的时刻相差两步。

### 多路线与并行吞吐

| 工作负载 | 总步数/秒（SPS） | 现实 1 秒内每个环境推进的仿真秒数 |
| --- | ---: | ---: |
| 原版 CARLA 0.9.15 · 44 条路线 · PID 与状态采集 | ≈31.44 | ≈1.57 |
| MiniCARLA · 44 条路线 · 单环境 BEV 决策 | 149.05 | 7.45 |
| MiniCARLA · 24 进程 · 24 环境 · 异步 | 3,610 | 7.52 |
| MiniCARLA · 24 进程 · 96 环境 · 异步 | 5,046 | 2.63 |

44 条路线的原版数据来自状态日志时间戳，采集时未在线生成 BEV。MiniCARLA 数据来自含 88 通道 BEV 的步进计时。两组硬件、控制器和步数不同，分别列出各自吞吐。并行测试使用路线 24721 的固定动作，每步推进 50 毫秒。[计时依据与原版单车测速](gym_setup.md#measurements)

<details>
<summary>验证与外部依赖</summary>

编译编码器并安装 `pytest` 后，可运行 `python -m pytest -q`。[通道检查](../tests/test_decision_channels.py)对照自选通道和完整张量，[离线检查](../tests/test_offline_bev.py)覆盖历史、重置和非法输入。CUDA 与真实地图检查需要额外依赖。

使用 `CARLA_LITE_TEST_CUDA=1` 检查 PyTorch 张量，或用 `CARLA_LITE_TEST_HOST_CUDA=1` 检查 CUDA 转 NumPy。两者都需要兼容的驱动和 NVRTC。路线 24721 检查需要[本地资产](external_inputs.md)。重建工具位于 `main`，在 `v0.1.0` 标签之后加入。

</details>

---

MiniCARLA 是独立研究项目。原创部分采用 [Apache 2.0](../LICENSE)，第三方条款见 [NOTICE](../NOTICE)。
