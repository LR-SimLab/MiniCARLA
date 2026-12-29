# MiniCARLA

**Decision research from simulator state · v0.1.0 research preview**

MiniCARLA turns a road map and a sequence of world states into ego-centric
bird's-eye views (BEV). A planner can observe traffic, right of way and route
progress without running a camera or perception network at each step.

MiniCARLA 从地图和逐帧世界状态直接生成决策输入。这个版本可以独立运行语义编码器，
也提供对接 CARLA 0.9.15、Bench2Drive 和本地物理运行时的接口源码。
完整车辆仿真需要另行准备原版依赖、资产和本地物理模块。

## Run the offline example

Use Python 3.11 or newer with development headers, a C++17 compiler and a
64-bit environment. On Linux, install the development package matching your
Python version. On Windows, run the build from an x64 Visual Studio tools shell.
No car simulator, GPU, model weights or downloaded map is needed for this example.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/decision_build_encoder.py
export PYTHONPATH=python:tools
python examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
python -m pytest -q
```

In PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and use
`$env:PYTHONPATH = "python;tools"` in place of the two shell-specific commands.

The [example](examples/offline_bev.py) supplies a straight road, a lead
vehicle, a pedestrian and a red light. It feeds 21 scripted snapshots through
the same C++ rasterizer used for decision observations. Open the PNG for a
composite preview. The NPY file contains every channel at the final tick as
`uint8[88,128,128]`. Motion in this example is scripted.

## What you can build

| Path | Included in this release | Additional requirements |
| --- | --- | --- |
| Offline observations | C++ and Python encoder, synthetic scene, ordered channel subsets, history, vector inputs | CPU quick start above |
| GPU observations | CUDA kernels, PyTorch stream support and CUDA-to-NumPy adapter | Compatible NVIDIA driver and NVRTC, plus PyTorch for GPU tensors |
| Live CARLA | [Frame reader](python/carla_lite/decision_live_snapshot.py), [worker](tools/decision_live_worker.py) and [decision API](python/carla_lite/decision_live.py) | Dedicated CARLA world, matching Python client, local map and vehicle inputs. Bench2Drive additionally requires its code and route plan |
| Parallel simulation | [Worker pool](python/carla_lite/decision_pool.py), [asynchronous scheduling](python/carla_lite/decision_async.py), scenario and physics adapters | Separately provisioned native runtime, vehicle catalog, cooked geometry and route caches |

The public CMake target builds the observation extension only. The full
serverless PhysX runtime and tools to reproduce every private asset are
outside this preview. The included `make_decision` and `mini_decision.py`
integration paths need those external inputs. The offline demo is the
self-contained entry point. No performance or full-route equivalence claim
is implied by the encoder tests.

## Choose your observation

The [input guide](docs/bev_input.md) lists the 88 channels, geometry layout,
units and frame contract. The same input buffers support an arbitrary ordered
subset. The following example runs after the build with the repository root
on Python's import path.

```python
from carla_lite.decision import DecisionEncoder
from examples.offline_bev import snapshot, straight_road

encoder = DecisionEncoder(
    ["demo"], size=128, cell=0.5, capacity=3,
    channels=["route", "vehicle", "pedestrian", "route_red", "ego_1000ms"],
    map_provider=straight_road,
    ego_box={"location": (0, 0, 0.75), "extent": (2, 1, 0.75)},
)
for i in range(21):
    obs = encoder.encode(snapshot(i))
print(obs["bev"].shape)  # (1, 5, 128, 128)
```

Copy outputs you want to retain across calls. The encoder reuses its buffers.
Historical planes assume a 20 Hz clock. Missing weather is marked invalid.

## Integrations and testing

* A running CARLA world can supply a completed tick to `collect_frame`.
  This function reads actor state. Packing a compatible observation also
  requires episode bookkeeping, stable IDs, signal references and map data.
* For optional tests set `CARLA_LITE_TEST_CUDA=1` for CUDA tensors and
  `CARLA_LITE_TEST_HOST_CUDA=1` for GPU-to-NumPy. The three route 24721
  tests require locally prepared original assets. The other tests cover
  synthetic data and adapter contracts, including a mock CARLA world.
* See [external inputs](docs/external_inputs.md) before using any optional
  source or asset tools. Never commit generated engine code or project data.

## License

Original project contributions are released under [Apache-2.0](LICENSE).
See [NOTICE](NOTICE) for attribution and third-party scope. MiniCARLA is an
independent research project.
