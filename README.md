<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-dark.svg">
    <img src="docs/brand/logo.svg" width="390" alt="MiniCARLA">
  </picture>
</p>

<p align="center"><strong>Bird’s-eye views for driving decisions</strong></p>

<p align="center">
  <a href="docs/README.zh-CN.md">中文说明</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#simulation-speed">Performance</a> ·
  <a href="#gymnasium">Gymnasium</a> ·
  <a href="docs/bev_input.md#channel-order">88 channels</a> ·
  <a href="docs/external_inputs.md">External inputs</a> ·
  <a href="LICENSE">Apache 2.0</a>
</p>

MiniCARLA gives a driving policy a semantic bird’s-eye view (BEV) directly from map geometry and simulator state. The policy can react to the car ahead without rendering camera images or running a perception model.

[![CARLA Town01 route 24721, original frame 42. The lead car's brake lights, ego vehicle and other traffic appear in an 88-channel BEV.](docs/overview.svg)](docs/channels.svg)

On **Bench2Drive route 24721**, the lead car’s brake lights come on in frame 42. The middle view combines the road, route, vehicles and recent motion from that CARLA frame. **42 of 88 channels** have nonzero pixels. The dots on the right mark empty planes. [Open the labeled 88-channel atlas](docs/channels.svg) · [Channel definitions](docs/bev_input.md#channel-order)

## Simulation speed

| MiniCARLA workload | Before → after (total steps/s) | Throughput gain | Simulated seconds per real second, per world |
| --- | ---: | ---: | ---: |
| 1 world · 44 routes · C++ optimization | 138.16 → 149.05 | +7.89% | 6.91 → **7.45** |
| 24 workers · 24 worlds · sync → async | 2,380 → 3,610 | +51.70% | 4.96 → **7.52** |
| 24 workers · 96 worlds · sync → async | 3,669 → 5,046 | +37.54% | 1.91 → **2.63** |

The single-world run saved **29.42 seconds** over 55,602 steps. All runs used 88 channels and 50 ms simulation steps. The first row includes rule-based decisions. Parallel runs used fixed controls on route 24721. These are historical MiniCARLA measurements on a shared RTX 4090 server. The original CARLA capture has no matching wall-clock baseline. [Measurement details](docs/gym_setup.md#measurements)

**Choose a starting point.** The CPU example below works from a clean checkout. With the official map files, [rebuild Town01 without a previous MiniCARLA installation](docs/gym_setup.md#map-extraction-without-minicarla). The [real Gymnasium world](docs/gym_setup.md) needs measured vehicle data, collision geometry and a compatible runtime. The setup tools are on `main`. The `v0.1.0` tag predates them.

## Quick start

The [example](examples/offline_bev.py) follows a lead car approaching a red light.
A pedestrian crosses ahead. The 21 scripted snapshots span one second at 20 Hz.

Use 64-bit Python 3.11+ with its development headers and a C++17 compiler.
The CPU example needs no GPU, simulator, camera or policy weights.

**Linux** · Run from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/decision_build_encoder.py
export PYTHONPATH=python:tools
python examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

<details>
<summary><b>Windows</b> · PowerShell with Visual Studio x64 build tools and Python 3.12</summary>

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py tools/decision_build_encoder.py
$env:PYTHONPATH = "python;tools"
& $py examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

Use `& $py` for subsequent Python commands in this shell.

</details>

| Output | What to inspect |
| --- | --- |
| `offline_bev.png` | A composite of selected masks. The ego car is cyan, the lead car amber and the pedestrian pink. |
| `offline_bev.npy` | All 88 planes as `uint8[88, 128, 128]`. Forward points up. Each pixel spans 0.5 m in this example. |

## Gymnasium

After [Quick start](#quick-start), run this from the repository root in the same environment.

```bash
python -m pip install "gymnasium>=1,<2"
python -m examples.gym_bev
```

The [example](examples/gym_bev.py) reads a single `uint8[88, 128, 128]` BEV and requests braking
when a red stop line overlaps the route. Actions are `[steer, throttle, brake]` with ranges
`[-1, 1]`, `[0, 1]` and `[0, 1]`. The adapter leaves reward at `0.0` for you to define.

```python
import gymnasium as gym
import numpy as np
import examples.gym_bev  # Registers both environments
from carla_lite.decision import CHANNELS

red = CHANNELS.index("route_red")
with gym.make("MiniCARLA-Replay-v0") as env:
    obs, info = env.reset(seed=0)
    while True:
        action = [0, 0, 1] if obs[red].any() else [0, 0.25, 0]
        obs, reward, terminated, truncated, info = env.step(np.array(action, np.float32))
        if terminated or truncated:
            print(info["frame"], obs.shape, terminated, truncated)
            break
```

- **Replay** prints `20 (88, 128, 128) False True`. Actions are recorded in `info["requested_action"]`. They cannot change the scripted trajectory. The clip ends after 20 steps.
- **Closed loop** requires the [native runtime and route assets](docs/gym_setup.md). Run `python -m examples.gym_bev --route 24721` or replace the call above with `gym.make("MiniCARLA-v0", route_id="24721", max_episode_steps=20)`. PhysX advances the vehicle and `info["control"]` reports the applied action. A collision or route completion terminates the episode. A time limit truncates it.

## Ask a question of the map

**Does a red stop line overlap the planned route?** Request `route_red` with four other planes.
Run this from the same directory and environment. The output keeps your requested order.

```python
from carla_lite.decision import DecisionEncoder
from examples.offline_bev import snapshot, straight_road

encoder = DecisionEncoder(
    ["demo"], capacity=3, size=128, cell=0.5,
    channels=["route", "vehicle", "pedestrian", "route_red", "ego_1000ms"],
    map_provider=straight_road,
    ego_box={"location": (0, 0, 0.75), "extent": (2, 1, 0.75)},
)
for tick in range(21):
    obs = encoder.encode(snapshot(tick))

bev = obs["bev"].copy()
assert bev.shape == (1, 5, 128, 128)
assert bev[0, 3].any()
```

The result describes the current scene. Your planner decides when to brake.
Use `channels=88` for the full layout or pass a list of names or IDs.
See the [22-channel example](docs/bev_input.md#select-channels) and [snapshot contract](docs/bev_input.md).
Copy arrays you need to keep because the encoder reuses its buffers.

## Where the world comes from

| Entry point | Who advances time? | Requirements |
| --- | --- | --- |
| [Offline encoder](python/carla_lite/decision.py) | Your code supplies each frame. | Built `_decision` extension and synthetic or user-supplied map and snapshots. |
| [CARLA frame reader](python/carla_lite/decision_live_snapshot.py) | An existing CARLA client owns the clock. | A live world, hero actor, completed snapshot and actor and signal mappings. |
| [CARLA decision bridge](python/carla_lite/decision_live.py) | A dedicated CARLA 0.9.15 server runs the scenario. | Matching Python client, Bench2Drive sources, route plan and prepared map and fleet inputs. |
| [Mini environment](examples/mini_decision.py) | Workers advance local physics worlds. | A separate PhysX, traffic and road runtime plus vehicle, collision and route assets. |

[Build scope and dependencies →](docs/external_inputs.md)

## Validation

Run `python -m pytest -q` after building the extension. GPU checks are opt-in.
The [channel tests](tests/test_decision_channels.py) compare ordered subsets with the corresponding full observation.
The [offline tests](tests/test_offline_bev.py) also exercise history, resets and invalid map inputs.

<details>
<summary>GPU checks and original route assets</summary>

Set `CARLA_LITE_TEST_CUDA=1` for PyTorch tensors or `CARLA_LITE_TEST_HOST_CUDA=1`
for CUDA-to-NumPy. Both need compatible NVIDIA drivers and NVRTC.
Three additional tests use separately prepared route 24721 data.
They compare encoders on a real map. They do not drive a vehicle or measure collision agreement.

</details>

---

Original contributions are covered by [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for third-party terms.
MiniCARLA is an independent research project.
