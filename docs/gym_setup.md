# Route 24721 · real Gymnasium setup

`MiniCARLA-v0` sends steering, throttle and brake to a PhysX world. The example stops after 20 steps, or earlier on a terminal event. The controller is a simple red-light rule and the reward is zero. This checks the interface, not driving ability. Setup never starts a CARLA service and never falls back to replay.

**What works today.** A fresh Git checkout can build the encoder, extract Town01 from official map files, bake 88-channel observations and run the real Gym example **with local Win64 physics libraries, cooked geometry and measured inputs**. UE and CARLA downloads alone are insufficient. The native Win64 build path below still needs a full MSVC validation. It has a separate preflight for missing inputs.

## Prepare and run

Use a fresh checkout on `main`, 64-bit Python 3.11+, its C++ development headers, a C++17 compiler, and at least 8 GiB spare RAM. The example does not require training or camera sensors. Run commands at the repository root. Only point the installer at code and binaries you trust and have permission to use.

### Map extraction without MiniCARLA

Start here if you have CARLA files and no previous MiniCARLA installation. Use Python 3.10 with `carla==0.9.15`, NumPy 1.26, NetworkX and psutil for `MAP_PYTHON`. The launcher uses Python 3.11 or newer. Point `MAPS` at the original `CarlaUE4/Content/Carla/Maps` directory. The only map files it reads are `OpenDrive/Town01.xodr` and `TM/Town01.bin`.

```bash
python3 tools/bootstrap_gym.py --maps-only --checkout \
    --maps "$MAPS" --map-python "$MAP_PYTHON"
```

Alternatively, replace `--maps "$MAPS"` with `--carla-zip "$CARLA_ZIP"` for the original Windows 0.9.15 ZIP. On Windows, `py -3.12 tools/setup_map.py` installs the map client in `.mapenv`. Use `--map-python .mapenv/python.exe`. The embedded Windows worker uses Win32 memory and affinity checks.

This generates Town01 roads, traffic manager waypoints, routes 24721 and 25051 and their scenario trees. Check `data/b2d-map-assets/index.json` and `logs/gym-bootstrap/report.json`. The map-only report sets `maps_verified=true` and `validated=false`. No vehicle is driven. Use a separate checkout for the full run.

On the server the ten road arrays and the TM graph matched the ones from the snapshot-backed build byte for byte. Signal references differ. On 24721 the map alone listed four nearby light references, while the original world snapshot associated two. A map reference does not determine a signal's live phase or trigger geometry.

### Existing installation

For a local installation containing the matching modules and extracted data, the short command rebuilds the encoder and the BEV cache, then runs the real Gym example.

```powershell
py -3.12 tools/bootstrap_gym.py --install --prepared-root "D:\my-authorized-mini" --route 24721
```

On Linux the Win64 worker also needs an existing Wine environment. The next command **regenerates the Town01 map** instead of importing the previous road samples, routes, scenario trees, weather or TM graph. Use a Python 3.10 interpreter with `carla==0.9.15`, NumPy 1.26, NetworkX and psutil. `MAPS` contains `OpenDrive/Town01.xodr` and `TM/Town01.bin` from the CARLA distribution.

```bash
export WINELOADER=/path/to/wine64
export CARLA_LITE_WINE_PYTHON=/path/to/windows/python.exe
python3 tools/bootstrap_gym.py --install --checkout --route 24721 \
    --prepared-root "$LOCAL_INPUTS" --wine-packages "$WIN_PACKAGES" \
    --map-python "$MAP_PYTHON" --maps "$MAPS"
```

The script assumes a working Wine prefix, runtime DLL search path and compatible 64-bit Windows Python installation. `WIN_PACKAGES` contains that interpreter’s dependencies, including NumPy, psutil, networkx, py_trees and Shapely. The worker uses the **new** checkout’s Python and tools. The Linux build of `liblite_road.so` is a separate library and cannot replace a Windows DLL in that worker.

- `--install` creates `.venv-gym` and installs [the example dependencies](../requirements-gym.txt). Omit it for an already configured environment.
- In prepared mode `--checkout` obtains only the public CARLA and Bench2Drive subsets and XML. It leaves UE alone. Without this flag, those inputs come from the local installation.
- [The import list](../tools/route_inputs.py) selects only the required routes and shared catalogs. Local inputs include `build-cooked/cooked.exe`, decision PhysX, TM and signal DLLs, hybrid and road DLLs with their manifests, `data/fleet-vehicles`, cooked road and overlay streams, `data/exports/Town01`, motion and signal catalogs, and the pinned upstream source subsets and route XML. Rebuilding Town01 also needs the CARLA RPC weather header and four TM files from the source checkout.
- `--dry-run` checks dependencies without building or starting the example. Import refuses conflicting files. A new map build uses a clean output directory and keeps any existing map catalog intact.
- A successful run writes `logs/gym-bootstrap/report.json` with `validated=true`, completed commands and the SHA-256 of each imported input. An import checksum checks file integrity only.

### Win64 source build

Install Git, Visual Studio x64 C++ tools and the Windows SDK. Use a Git identity with access to the CARLA UE fork. Supply your own original CARLA 0.9.15 Win64 ZIP. The first command checks the archive directory and prints the plan without extracting files. The second starts the build. Prepare the measured inputs listed below first.

```powershell
py -3.12 tools/bootstrap_gym.py --carla-zip "D:\CARLA_0.9.15.zip" --checkout --fetch --install-map-env --dry-run
py -3.12 tools/bootstrap_gym.py --carla-zip "D:\CARLA_0.9.15.zip" --checkout --fetch --install-map-env --install
```

The ZIP selector checks the pinned central directory, then streams the requested files into an unused local folder. The official archive index selects two files (1.07 MiB) for map-only mode or 25,747 files (7,669.67 MiB) for native preparation. Allow an additional 6 GiB of free space. The CARLA server executable is excluded. For an existing `.sources/server/WindowsNoEditor` tree, omit `--carla-zip` and supply the original ZIP under `.sources/CARLA_0.9.15.zip` or its verified `.sources/dist.json` index.

1. [Public inputs](../tools/gym_sources.py) pin CARLA `d7b45c1` and Bench2Drive `55831bf` with Windows line endings. The official validation XML comes from [Bench2Drive c10a3a91](https://github.com/Thinklab-SJTU/Bench2Drive/blob/c10a3a91aef3625852a9ea58c0f13ecb327dcbe5/leaderboard/data/bench2drive_0.0.4_val.xml). The parser verifies its SHA-256, 220 route IDs and 44 scenario classes. Existing source folders are left in place.
2. [Native build](../tools/rebuild_native.py) uses [the UE dependency tool](../tools/ue_physics.py) for authorized UE 4.26 inputs at `e9d9e60`. It schedules the cooked mesh reader, vehicle and collision adapters, walkers, TM, signal, hybrid and OpenDRIVE libraries, the encoder and runtime checks. No renderer or UE editor is built.
3. [Asset extraction](../tools/rebuild_assets.py) builds the route metadata and vehicle asset inventory. [Town01 extraction](../tools/rebuild_town01.py) uses the offline LibCarla map interface. **The remaining missing inputs** include the frozen Town01 world export, the MKZ base vehicle and collision corridor, the measured fleet catalog and 12 Drive4W profiles, plus the signal, road filter, material and actor light registries. The preflight lists paths. These data cannot be inferred from the SDK headers. No placeholder measurements are used.

For a source-only check that needs no UE or simulator, run `python tools/gym_sources.py` and then `python tools/rebuild_assets.py --metadata-only`. To verify an existing Windows build, run `python tools/rebuild_native.py --check`.

## Verification

The server check used an isolated checkout, Python 3.12, a Python 3.10 CARLA map client, GCC 13 and one Wine worker. The 4090 node was restricted to device 2. The Gym example uses CPU encoding. No original server, renderer, policy training or new speed test was started. The runs used unpacked map files. ZIP selection was checked against the original index, and extraction was tested with a small fixture. Full Windows archive extraction and compilation remain unverified.

| Stage | Evidence |
| --- | --- |
| New compilation | CPU `_decision`, ABI 4. Independent Linux LibCarla road library, ABI 1 and 22 columns. |
| Map and behavior regeneration | 6,522 Town01 driving samples, 2,189 TM nodes, two route trees, 220 weather entries and 44 behavior bindings. |
| Local prerequisites | Previously built Win64 adapters and reader, trusted vehicle and scene measurements, cooked geometry and global catalogs. The original BEV cache was excluded. |
| Rebuilt BEV map | 134 of 134 sampled route positions had a matching driving surface. The four NPY array hashes matched the earlier map. |
| Short closed loop | A separate comparison used the same controls from reset through step 20. All 21 ego state and BEV hashes matched the installation using the earlier road samples. The time limit ended the example without a collision. |

Two TM waypoint coordinates differed by at most 0.000016 m. Landmark rows differed in order and matched after grouping by waypoint and sorting. This is a short test on one route. It does not establish full-route or cross-platform equivalence.

## Measurements

All figures below use previously recorded runs. A step advances 0.05 simulated seconds. Total SPS is the number of simulated steps divided by elapsed wall time. The average real-time factor per world is `total SPS × 0.05 ÷ number of worlds`.

### Route 24721 on the same server

Both backends ran the Town01 lead-vehicle braking scenario on the same RTX 4090 server, one world at a time. Each run used seed 0, the same rule-based driver, an independent `uint8[88, 128, 128]` BEV, speed and speed limit. The CARLA 0.9.15 server ran with two logical cores, NullRHI and no cameras. Both runs first braked at observation frame 60 and finished without contact. MiniCARLA ended at step 599. CARLA reported success after the scenario tree completed and the world advanced, at step 601.

The original server kept consecutive result files for each backend. After ten fixed-action replays the collector immediately ran one independent closed loop. It saved `fixed-09.json` at the end of the last replay and `closed.json` at the end of the closed loop. The timestamps below come from those original files, before archiving.

| Backend | Last replay result (UTC) | Closed-loop result (UTC) | Interval | Steps | Estimated SPS |
| --- | --- | --- | ---: | ---: | ---: |
| CARLA 0.9.15 | 07:41:03.394469 | 07:41:24.957872 | 21.563403 s | 601 | 27.87 |
| MiniCARLA | 07:43:31.803214 | 07:43:35.227277 | 3.424063 s | 599 | 174.94 |

The interval estimates the cost of a whole episode, including reset, decision logic, simulator calls, observation transfer, consistency checks and result writes. CARLA reloads the map during reset. The server was already running. File timestamps can include scheduling and filesystem delays. The estimated throughput ratio is `(599 / 3.424063) ÷ (601 / 21.563403) ≈ 6.28`. This is a single-route observation with one closed loop per backend. It cannot isolate physics latency or predict a speedup across the suite.

### Route coverage and parallel throughput

| Run | Steps | Time | Total SPS | Timing method |
| --- | ---: | ---: | ---: | --- |
| CARLA 0.9.15, 44 routes | 15,044 | ≈478.48 s | ≈31.44 | Sum of per-route state log write windows |
| MiniCARLA, 44 routes | 55,602 | 373.03 s | 149.05 | Timed decision and simulation steps |
| MiniCARLA, 24 workers, 24 worlds | 5,760 | 1.595 s | 3,610 | Timed asynchronous steps |
| MiniCARLA, 24 workers, 96 worlds | 23,040 | 4.566 s | 5,046 | Timed asynchronous steps |

- **CARLA across 44 routes.** For each original `frames.jsonl` file, subtract the first frame ID from the last and measure from file creation to its last write. Sum counts and durations separately. These captures include background traffic, PID control and state logging. They exclude server startup and town loading. The recorder did not build the 88-channel BEV online.
- **MiniCARLA across 44 routes.** The single-world run used two logical cores, five physics substeps, full 88-channel transfer and a rule-based driver. Including loading, resets and logging gives 118.57 SPS. The CARLA and MiniCARLA runs used different hardware, controllers and termination points. Their aggregate rates do not establish a controlled speedup.
- **Parallel MiniCARLA.** Both tests used route 24721, seed 0, 21 warm-up steps and three trials of 80 timed steps per world with fixed controls and all 88 channels. The shared server can affect these short measurements. The reported rates apply to the benchmark, with no policy training.

### Original CARLA single-car timing

A separate Town01 benchmark used one ego car, no background traffic, no image sensors and a 16-channel 128 × 128 BEV. After ten warm-up steps, the client measured three groups of 50 steps with a wall-clock timer, synchronizing CUDA after each step and excluding resets. Median rates were **365.53 SPS** with rendering disabled and **287.48 SPS** with offscreen rendering enabled. This earlier workload differs from the Bench2Drive traffic scenarios.

### Observation shown in the README

The [atlas](channels.svg) uses original CARLA 0.9.15 frame 42. Its `uint8[88,128,128]` payload has SHA-256 `633fb0d74b96f41a470695bfe2b7307123c661ec06d5db4a25c56e1ebe3e2de4`. The context map uses OpenDRIVE lane samples and static bounding boxes. The center is a color composite, and thumbnails use independent intensity scales. Dots denote zero-valued planes, not missing data.
