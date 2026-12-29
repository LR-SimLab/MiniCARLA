<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/logo-dark.svg">
    <img src="docs/brand/logo.svg" width="390" alt="MiniCARLA">
  </picture>
</p>

<p align="center"><strong>Driving decisions from semantic bird’s-eye views</strong></p>

<p align="center">
  <a href="docs/README.zh-CN.md">中文说明</a> ·
  <a href="#how-to-use">How to use</a> ·
  <a href="#gymnasium">Gymnasium</a> ·
  <a href="#parallel-worlds">Parallel worlds</a> ·
  <a href="#test-in-carla">Test in CARLA</a> ·
  <a href="#performance">Performance</a>
</p>

**MiniCARLA** turns road geometry, traffic signals and actor states into an ego-centred bird’s-eye view (BEV). Your controller reads the BEV and returns steering, throttle and brake commands. You can run headless PhysX worlds in parallel, then test the same controller in CARLA 0.9.15 without a camera or perception model.

[![CARLA Town01, route 24721, frame 42. Map, ego-centred BEV and all 88 channels.](docs/overview.svg)](docs/channels.svg)

**Bench2Drive route 24721, frame 42.** The lead car’s brake lights come on. Left to right, the original CARLA recording shows the 64 m observation window in Town01, the combined BEV and all 88 channels. This frame has 42 nonzero channels. Dots mark empty channels.

[View all 88 channels](docs/channels.svg) · [Channel names and IDs](docs/bev_input.md#channel-order) · [Runtime and assets](docs/gym_setup.md)

[**Estimated episode time on route 24721**](#performance) was **21.56 s in CARLA** and **3.42 s in MiniCARLA**. The estimate uses result file timestamps and includes resets, decisions and logging.

## How to use

| Goal | Start here | What you need |
| --- | --- | --- |
| Export a BEV as PNG and NumPy | [Offline example](#quick-start) | CPU and C++ compiler. A scripted scene is included. |
| Encode your own maps and snapshots | [`DecisionEncoder`](docs/bev_input.md) | A static map, ego bounding box and one snapshot per step |
| Extract Town01 roads, traffic waypoints and two scenarios | [`--maps-only`](docs/gym_setup.md#map-extraction-without-minicarla) | CARLA map files and the Python 3.10 map client |
| Check controller inputs and outputs | [`MiniCARLA-Replay-v0`](#gymnasium) | Offline example. Actions are logged and the trajectory is fixed. |
| Drive a vehicle and detect the first collision | [`MiniCARLA-v0`](#physx-closed-loop) | Native libraries, measured vehicle data and route geometry |
| Evaluate several worlds in parallel | [`make_decision`](#parallel-worlds) | Prepared MiniCARLA routes and CPU workers |
| Test a controller in the original simulator | [`backend="carla"`](#test-in-carla) | Dedicated CARLA server, matching client and Bench2Drive inputs |

### Quick start

Use the `main` branch and run these commands from the repository root. The [offline example](examples/offline_bev.py) needs 64-bit Python 3.11+, Python development headers and a C++17 compiler. It runs without a GPU, UE, a CARLA server or model weights.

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

In this PowerShell session, use `& $py` in place of `python` below.

</details>

The example encodes 21 scripted frames over one second. Open `offline_bev.png` to inspect the scene or load `offline_bev.npy` with `np.load` to get the final `uint8[88, 128, 128]` observation. Forward is up and each pixel represents 0.5 m.

### Choose the policy input

The Gymnasium example always returns 88 channels. For a different input, use `DecisionEncoder` or `make_decision`.

| Setting | Output |
| --- | --- |
| `channels=88` | Roads, navigation, right of way, signals, actors, velocities, headings and history |
| `channels=["drivable", "route", "vehicle", "pedestrian"]` | Four channels in the requested order. For 22 channels, pass [a list of 22 names or IDs](docs/bev_input.md#select-channels). Integer presets are 16, 48 and 88. |
| `size=0` | Skip rasterization and read vectors such as `obs["ego"]`, `obs["route"]` and `obs["actors"]`. |

## Gymnasium

After the quick start, run `python -m examples.gym_bev` for a 20-step replay. The [example](examples/gym_bev.py) registers both environments. Replace the `controller` function below with your own policy. The sample rule only reacts to red lights on the route.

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

The replay prints `20 (88, 128, 128) False True`. It records your action in `info["requested_action"]` and advances to the next scripted frame.

| Gymnasium interface | Format |
| --- | --- |
| Observation | `uint8[88, 128, 128]` for one vehicle |
| Action | `float32[3]` · steering `[-1, 1]` · throttle `[0, 1]` · brake `[0, 1]` |
| Reward | The example returns `0.0`. Define a task reward in your own wrapper. |

### PhysX closed loop

First [prepare the runtime and route 24721](docs/gym_setup.md). The current setup needs measured vehicle profiles, a world snapshot, collision geometry and matching native libraries in addition to the UE and CARLA downloads. With those inputs in place, run the 20-step example.

```bash
python -m examples.gym_bev --route 24721
```

To run your own controller, keep the loop above and replace its `with` line with `with gym.make("MiniCARLA-v0", route_id="24721", max_episode_steps=20) as env:`. PhysX applies the action and updates the next observation. Read `info["control"]` for the applied command and `info["collision"]` for contact. First collision or route completion terminates the episode. A time limit truncates it.

## Parallel worlds

Use the native interface to run two independent copies of the same prepared route with different seeds. Each row is one world. Send an `[N, 3]` action array and reset only the finished rows.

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

Replace the fixed actions with your policy’s batch output. Copy any observations you need to keep because the native encoder reuses buffers. For asynchronous execution, [`sim.asynchronous()`](python/carla_lite/decision_async.py) delivers completed worker batches through `recv()`. `packet.rows` identifies the worlds to send actions to with `submit()`.

## Test in CARLA

The native interface accepts `backend="mini"` and `backend="carla"`. The [CARLA bridge](python/carla_lite/decision_live.py) reloads the world and owns the synchronous clock. Use a dedicated CARLA 0.9.15 server with a matching Python client, Bench2Drive sources, `logs/b2d-stock/plan.json` and the route and fleet assets. Set `CARLA_LIVE_PYTHON` to the client interpreter if it differs from the one running your policy.

Reuse `controller` from the Gymnasium example. The bridge supports one world per server, one worker and seed 0.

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

If your existing CARLA client already advances the world, use the [snapshot reader](python/carla_lite/decision_live_snapshot.py) to collect completed frames without issuing another tick.

## Performance

### CARLA 0.9.15 vs MiniCARLA on route 24721

On **Bench2Drive 24721**, both simulators ran the same `RasterDriver` controller on the same RTX 4090 server. Each used its own 88 × 128 × 128 observations, speed and speed limit. Both first braked at frame 60 and finished without a collision.

| Simulator | Steps | Estimated wall time | Estimated steps/s | Real-time factor |
| --- | ---: | ---: | ---: | ---: |
| CARLA 0.9.15 | 601 | 21.56 s | 27.87 | 1.39× |
| MiniCARLA | 599 | 3.42 s | 174.94 | 8.75× |

For this run, MiniCARLA took about **18.14 s less** and processed **6.28× as many steps per second**. These estimates use the timestamps of consecutive result files, including reset, decision logic and logging. Each backend ran once. CARLA reloaded the town on reset. The two backends reported completion two steps apart.

### Route coverage and parallel throughput

| Workload | Total steps/s (SPS) | Simulated seconds per real second per world |
| --- | ---: | ---: |
| CARLA 0.9.15 · 44 routes · PID and state capture | ≈31.44 | ≈1.57 |
| MiniCARLA · 44 routes · 1 world · BEV driver | 149.05 | 7.45 |
| MiniCARLA · 24 workers · 24 worlds · asynchronous | 3,610 | 7.52 |
| MiniCARLA · 24 workers · 96 worlds · asynchronous | 5,046 | 2.63 |

The 44-route CARLA figure comes from state log timestamps, with no online BEV encoding. The MiniCARLA figure uses timed steps with 88-channel BEV. Hardware, drivers and step counts differed, so these rows describe separate workloads. Parallel runs used fixed actions on 24721. Each step advances 50 ms of simulation. [Timing details and the original single-car benchmark](docs/gym_setup.md#measurements)

<details>
<summary>Validation and dependencies</summary>

After building the encoder, install `pytest` and run `python -m pytest -q`. The [channel checks](tests/test_decision_channels.py) compare subsets to the full tensor. [Offline checks](tests/test_offline_bev.py) cover history, resets and invalid inputs. CUDA and real-map checks require additional dependencies.

Use `CARLA_LITE_TEST_CUDA=1` for PyTorch tensors or `CARLA_LITE_TEST_HOST_CUDA=1` for NumPy output from CUDA. Both need compatible drivers and NVRTC. Route 24721 checks need [local assets](docs/external_inputs.md). The setup tools are on `main` and were added after `v0.1.0`.

</details>

---

MiniCARLA is an independent research project. [Apache 2.0](LICENSE) covers original contributions. See [NOTICE](NOTICE) for third-party terms.
