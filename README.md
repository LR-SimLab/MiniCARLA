<p align="center">
  <img src="docs/overview.svg" width="100%" alt="MiniCARLA · A lead car approaches a red light and a pedestrian crossing. Detail of the synthetic bird's-eye view at frame 20.">
</p>

<p align="center">
  <a href="docs/README.zh-CN.md">中文说明</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/bev_input.md#channel-order">88 channels</a> ·
  <a href="docs/external_inputs.md">External inputs</a> ·
  <a href="LICENSE">Apache 2.0</a>
</p>

**MiniCARLA** turns road geometry and simulator state into a bird’s-eye view (BEV) for driving decisions.
Feed your planner the route, traffic lights and nearby actors without running camera perception on every tick.

> **v0.1.0 · Research preview**
>
> You can build the encoder and run the offline example from this repository alone.
> Full vehicle simulation needs a separate native runtime and prepared assets.
> Downloading CARLA and Unreal Engine alone will not produce them.

## Quick start

The [example](examples/offline_bev.py) follows a lead car approaching a red light.
A pedestrian crosses ahead. The 21 scripted snapshots span one second at 20 Hz.
The illustration above shows a crop of the final observation.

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
