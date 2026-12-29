<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/logo-dark.svg">
  <img src="brand/logo.svg" width="420" alt="MiniCARLA">
</picture>

### 基于语义鸟瞰图的驾驶决策

[![CARLA 0.9.15](https://img.shields.io/badge/CARLA-0.9.15-1f6feb?style=flat-square)](#在原版-carla-中测试)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](#快速开始)
[![Gymnasium](https://img.shields.io/badge/API-Gymnasium-444?style=flat-square)](#gymnasium)
[![许可证](https://img.shields.io/badge/License-Apache%202.0-2ea44f?style=flat-square)](../LICENSE)

[快速开始](#快速开始) · [Gymnasium](#gymnasium) · [并行环境](#并行环境) · [在原版 CARLA 中测试](#在原版-carla-中测试) · [性能](#性能) · [English](../README.md)

<br>

<a href="channels.svg"><img src="overview.svg" width="100%" alt="原版 CARLA Town01，路线 24721 第 42 帧。地图、自车视角的语义鸟瞰图和全部 88 个通道。"></a>

<sub>Bench2Drive 路线 24721 · 第 42 帧 · Town01 地图、自车视角的语义鸟瞰图和 88 个通道</sub>

<br>

| 88 通道 | 约 6.28 倍吞吐量 | 每秒 5,046 步 | 同一套控制器 |
| :---: | :---: | :---: | :---: |
| 128 × 128 语义鸟瞰图 | 路线 24721，以原版 CARLA 为基准 | 96 个环境，24 个工作进程 | MiniCARLA 和 CARLA 通用 |

</div>

## 快速开始

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-gym.txt
python tools/decision_build_encoder.py

export PYTHONPATH=python:tools
python examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

离线示例只需 CPU。请准备 64 位 Python 3.11 或以上版本、对应的开发头文件和 C++17 编译器。

<details>
<summary>Windows PowerShell</summary>

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-gym.txt
& $py tools/decision_build_encoder.py

$env:PYTHONPATH = "python;tools"
& $py examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

</details>

## Gymnasium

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
    done = False
    while not done:
        bev, reward, terminated, truncated, info = env.step(controller(bev))
        done = terminated or truncated
```

| | |
| --- | --- |
| **观测** | `uint8[88, 128, 128]` · 每个像素代表 0.5 米 |
| **动作** | `float32[3]` · 转向 `[-1, 1]` · 油门 `[0, 1]` · 制动 `[0, 1]` |
| **奖励** | `0.0` · 可在环境封装中自定义 |
| **`MiniCARLA-Replay-v0`** | 固定轨迹，离线回放 |
| **`MiniCARLA-v0`** | PhysX 闭环，需要[运行环境和路线资产](gym_setup.md) |

```bash
python -m examples.gym_bev                  # 离线回放
python -m examples.gym_bev --route 24721    # 闭环仿真
```

## 并行环境

```python
import numpy as np
from carla_lite import make_decision

with make_decision(["24721", "24721"], backend="mini", workers=2,
                   seeds=[0, 1], channels=88, size=128) as sim:
    obs = sim.reset()                       # obs["bev"]: (2, 88, 128, 128)
    for _ in range(20):
        actions = np.array([[0, 0.25, 0], [0, 0.40, 0]], dtype=np.float32)
        obs, done, info = sim.step(actions)
        if done.any():
            obs = sim.reset(mask=done)
```

> [!NOTE]
> 编码器会复用观测缓冲区。需要保留的观测请先复制。

| 策略输入 | |
| --- | --- |
| `channels=88` | 完整语义鸟瞰图 · 支持 `16`、`48`、`88` 三种预设 |
| `channels=["drivable", "route", "vehicle"]` | 自选[通道](bev_input.md#channel-order)，按指定顺序输出 |
| `size=0` | 仅输出向量 · `obs["ego"]`、`obs["route"]`、`obs["actors"]` |
| `sim.asynchronous()` | 用 `recv()` 和 `submit()` 收发[异步批次](../python/carla_lite/decision_async.py) |

## 在原版 CARLA 中测试

在原版仿真器中复用上面的 `controller`。

```python
from carla_lite import make_decision

with make_decision(["24721"], backend="carla", channels=88, size=128,
                   host="127.0.0.1", port=2000, tm_port=8000) as sim:
    obs = sim.reset()
    done = [False]
    while not done[0]:
        action = controller(obs["bev"][0])
        obs, done, info = sim.step(action[None, :])
```

> [!IMPORTANT]
> 请使用专用 CARLA 0.9.15 服务。桥接接口会重载地图并接管仿真时钟。每个服务运行一个环境，使用一个工作进程，随机种子为 0。
> 需要版本匹配的 Python 客户端、Bench2Drive 源码、`logs/b2d-stock/plan.json`、路线和车队资产。若客户端使用另一个 Python 解释器，请设置 `CARLA_LIVE_PYTHON`。

## 性能

**Bench2Drive 路线 24721** · 同一套控制器 · 同一台 RTX 4090 服务器

| 仿真器 | 交互步数 | 耗时 | 每秒步数 | 实时倍率 |
| :--- | ---: | ---: | ---: | ---: |
| CARLA 0.9.15 | 601 | 21.56 s | 27.87 | 1.39× |
| **MiniCARLA** | 599 | **3.42 s** | **174.94** | **8.75×** |

<sub>两端各运行一次。耗时根据结果文件的时间戳估算，包含重置、控制和日志写入。</sub>

**并行吞吐量** · 路线 24721 · 固定动作 · 异步运行

| 工作进程数 | 环境数 | 总步数/秒 | 单环境实时倍率 |
| ---: | ---: | ---: | ---: |
| 24 | 24 | 3,610 | 7.52× |
| 24 | 96 | **5,046** | 2.63× |

<sub>每步推进 50 毫秒仿真时间。<a href="gym_setup.md#measurements">查看计时方法</a></sub>

## 文档

| | |
| --- | --- |
| [BEV 输入](bev_input.md) | 语义通道、`DecisionEncoder`、自定义地图和状态快照 |
| [运行环境配置](gym_setup.md) | PhysX、路线和[地图提取](gym_setup.md#map-extraction-without-minicarla) |
| [外部资产](external_inputs.md) | 路线 24721 所需的本地文件 |
| [CARLA 桥接接口](../python/carla_lite/decision_live.py) | 实时仿真后端 · 已有客户端可用[快照读取接口](../python/carla_lite/decision_live_snapshot.py) |
| [测试](../tests) | `pip install pytest && python -m pytest -q` |

## 许可证

原创部分采用 [Apache 2.0](../LICENSE) 许可证。第三方条款见 [NOTICE](../NOTICE)。
