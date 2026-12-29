<p align="center">
  <img src="overview.svg" width="100%" alt="MiniCARLA 合成场景第 20 帧语义鸟瞰图局部，前车驶向红灯，一名行人正在横穿">
</p>

<p align="center">
  <a href="../README.md">English</a> ·
  <a href="#运行示例">运行示例</a> ·
  <a href="bev_input.md#channel-order">88 通道索引</a> ·
  <a href="external_inputs.md">外部依赖</a> ·
  <a href="../LICENSE">Apache 2.0</a>
</p>

**MiniCARLA** 把道路几何、导航路线和逐帧车辆状态转成以自车为中心的语义鸟瞰图（BEV）。
研究决策时，可以直接向规划器提供前车位置、行人轨迹和路权信息，省去每一步的相机渲染和感知推理。

> **v0.1.0 研究预览版**
>
> 下载后可以编译编码器、运行离线示例，也可以接入自己的地图和快照。
> 完整闭环还需要原生仿真模块、车辆配置与路线资产。仅下载 UE 和 CARLA 无法一键重建。

## 运行示例

[合成场景](../examples/offline_bev.py)中，前车正在接近红灯，一名行人横穿道路。
程序按 20 Hz 输入 21 帧脚本生成的状态，覆盖 1 秒历史。上图取自最后一帧。
示例使用 CPU，不需要显卡、策略权重或仿真服务。

准备 64 位 Python 3.11 及以上版本、对应开发头文件和 C++17 编译器。从仓库根目录执行。

**Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/decision_build_encoder.py
export PYTHONPATH=python:tools
python examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

<details>
<summary><b>Windows</b> · 使用装有 Visual Studio x64 编译工具和 Python 3.12 的 PowerShell</summary>

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
& $py tools/decision_build_encoder.py
$env:PYTHONPATH = "python;tools"
& $py examples/offline_bev.py --png offline_bev.png --npy offline_bev.npy
```

此 PowerShell 窗口中后续命令使用 `& $py` 调用虚拟环境中的 Python。

</details>

| 输出 | 如何查看 |
| --- | --- |
| `offline_bev.png` | 部分通道的合成预览。青色表示自车，橙色表示前车，粉色表示行人。 |
| `offline_bev.npy` | 全部 88 个通道。数组为 `uint8[88, 128, 128]`，车头朝上，本例分辨率为 0.5 米/像素。 |

## 判断红灯停止线是否与路线相交

只取路线、车辆、行人、路线内红灯和一秒前的自车位置。输出顺序与请求顺序相同。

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

第四个通道非空，说明路线与红灯停止线有交集。何时制动由你的决策模块判断。

- 完整观测设置 `channels=88`。自选通道传入名称或编号列表，例如[22 通道示例](bev_input.md#select-channels)。
- 接入自己的场景时，需要提供[静态地图与逐帧快照](bev_input.md)。保留历史输出时要复制数组，编码器会复用缓冲区。
- 构建后可运行 `python -m pytest -q`。GPU 与原版地图测试需要[额外输入](../README.md#validation)。

## 谁在推进世界

| 入口 | 时间由谁推进 | 所需条件 |
| --- | --- | --- |
| [离线编码](../python/carla_lite/decision.py) | 由调用者逐帧提供状态 | 编译 `_decision`，使用合成输入或自有数据 |
| [读取原版快照](../python/carla_lite/decision_live_snapshot.py) | 已有的 CARLA 客户端 | 运行中的世界、自车、已完成的帧和对象映射 |
| [原版决策接口](../python/carla_lite/decision_live.py) | 专用 CARLA 0.9.15 服务 | 匹配的客户端、Bench2Drive、路线计划和车辆地图数据 |
| [Mini 闭环](../examples/mini_decision.py) | 本地工作进程独立推进各自的物理世界 | 另行准备 PhysX、交通、路网模块和车辆、碰撞、路线资产 |

本版的 [CMake 工程](../CMakeLists.txt) 只构建语义编码扩展。
[授权依赖工具](../tools/ue_physics.py)负责拉取与校验部分上游依赖，无法生成全部仿真输入。
详见[外部依赖清单](external_inputs.md)。

---

项目原创部分采用 [Apache 2.0](../LICENSE)。第三方材料适用各自的条款，见 [NOTICE](../NOTICE)。
