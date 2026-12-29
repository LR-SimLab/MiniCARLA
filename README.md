<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-dark.svg">
  <img src="docs/brand/logo.svg" width="420" alt="MiniCARLA">
</picture>

### Driving decisions from semantic bird’s-eye views

[![CARLA 0.9.15](https://img.shields.io/badge/CARLA-0.9.15-1f6feb?style=flat-square)](#test-in-carla)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square&logo=python&logoColor=white)](#quick-start)
[![Gymnasium](https://img.shields.io/badge/API-Gymnasium-444?style=flat-square)](#gymnasium)
[![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f?style=flat-square)](LICENSE)

[Quick start](#quick-start) · [Gymnasium](#gymnasium) · [Parallel worlds](#parallel-worlds) · [Test in CARLA](#test-in-carla) · [Performance](#performance) · [中文](docs/README.zh-CN.md)

<br>

<a href="docs/channels.svg"><img src="docs/overview.svg" width="100%" alt="CARLA Town01, route 24721, frame 42. Map, ego-centred BEV and all 88 channels."></a>

<sub>Bench2Drive 24721 · frame 42 · Town01 map, ego-centred BEV, 88 channels</sub>

<br>

| 88 channels | 6.28× faster | 5,046 steps/s | One controller |
| :---: | :---: | :---: | :---: |
| 128 × 128 semantic BEV | than CARLA on route 24721 | 96 worlds, 24 workers | MiniCARLA and CARLA |

</div>

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-gym.txt
python tools/decision_build_encoder.py

export PYTHONPATH=python:tools
python examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

CPU only. Requires 64-bit Python 3.11+ with development headers and a C++17 compiler.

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
| **Observation** | `uint8[88, 128, 128]` · 0.5 m per pixel |
| **Action** | `float32[3]` · steering `[-1, 1]` · throttle `[0, 1]` · brake `[0, 1]` |
| **Reward** | `0.0` · define your own in a wrapper |
| **`MiniCARLA-Replay-v0`** | Fixed trajectory, runs offline |
| **`MiniCARLA-v0`** | PhysX closed loop, needs [runtime and route assets](docs/gym_setup.md) |

```bash
python -m examples.gym_bev                  # replay
python -m examples.gym_bev --route 24721    # closed loop
```

## Parallel worlds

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
> Observation buffers are reused. Copy anything you keep.

| Policy input | |
| --- | --- |
| `channels=88` | Full BEV · presets `16`, `48`, `88` |
| `channels=["drivable", "route", "vehicle"]` | Any [channels](docs/bev_input.md#channel-order), in your order |
| `size=0` | Vectors only · `obs["ego"]`, `obs["route"]`, `obs["actors"]` |
| `sim.asynchronous()` | [Asynchronous batches](python/carla_lite/decision_async.py) with `recv()` and `submit()` |

## Test in CARLA

Same `controller`, original simulator.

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
> Use a dedicated CARLA 0.9.15 server. The bridge reloads the world and owns the clock. One world, one worker, seed 0.
> Requires a matching Python client, Bench2Drive sources, `logs/b2d-stock/plan.json` and the route and fleet assets. Set `CARLA_LIVE_PYTHON` if the client uses another interpreter.

## Performance

**Bench2Drive 24721** · same controller · same RTX 4090 server

| Simulator | Steps | Wall time | Steps/s | Real-time factor |
| :--- | ---: | ---: | ---: | ---: |
| CARLA 0.9.15 | 601 | 21.56 s | 27.87 | 1.39× |
| **MiniCARLA** | 599 | **3.42 s** | **174.94** | **8.75×** |

<sub>One run each. Times estimated from result file timestamps, including reset, control and logging.</sub>

**Parallel throughput** · route 24721 · fixed actions · asynchronous

| Workers | Worlds | Total steps/s | Real-time factor per world |
| ---: | ---: | ---: | ---: |
| 24 | 24 | 3,610 | 7.52× |
| 24 | 96 | **5,046** | 2.63× |

<sub>50 ms per step. <a href="docs/gym_setup.md#measurements">Measurement details</a></sub>

## Documentation

| | |
| --- | --- |
| [BEV input](docs/bev_input.md) | Channels, `DecisionEncoder`, custom maps and snapshots |
| [Runtime setup](docs/gym_setup.md) | PhysX, routes, [map extraction](docs/gym_setup.md#map-extraction-without-minicarla) |
| [External assets](docs/external_inputs.md) | Local files for route 24721 |
| [CARLA bridge](python/carla_lite/decision_live.py) | Live backend · [snapshot reader](python/carla_lite/decision_live_snapshot.py) for existing clients |
| [Tests](tests) | `pip install pytest && python -m pytest -q` |

## License

[Apache 2.0](LICENSE) for original contributions. Third-party terms in [NOTICE](NOTICE).
