"""Build and check the Win64 CPU runtime using the user's local UE and CARLA.

Place CRLF CARLA 0.9.15 sources in .sources/carla, unpack WindowsNoEditor into
.sources/server/WindowsNoEditor and provide the pinned .sources/ue4-carla-physics
Git tree. Use --checkout --fetch to provision missing authorized UE inputs and
Boost 1.80. The build never launches a simulator or copies proprietary inputs
into tracked directories. Vehicle measurements and route baking are separate.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

if __package__:
    from . import ue_physics as ue
else:
    import ue_physics as ue


ROOT = ue.ROOT
BOOST = ROOT / ".sources/boost_1_80_0"
CARLA = ROOT / ".sources/carla"
PLUGIN = CARLA / "Unreal/CarlaUE4/Plugins/Carla/Source/Carla"
WALKERS = ROOT / "data/decision-walkers.json"
COOKED = ROOT / "build-cooked"
SERVER_DLL = ue.SERVER / ue.DLL_PATH


def plan(args):
    """Only allow an initial checkout. Never change an existing UE worktree."""
    if not args.check:
        flags = []
        if args.checkout and not ue.REPO.exists():
            flags.append("--checkout")
        if args.fetch:
            flags.append("--fetch")
        yield ("ue_physics.py", *flags)
        if not (BOOST / "boost/geometry.hpp").is_file():
            yield ("fleet_boost.py",)
        # Check the CARLA dependency closure and Boost before expensive builds.
        yield ("decision_road_sdk.py", "--prepare")
        yield ("cooked.exe",)
        # ue_character_source.py consumes the complete compact catalog at build time.
        yield ("decision_walkers.py", "--compact", "--out", "data/decision-walkers.json")
        yield ("build_stock_core.py", "--target", "decision")
        yield ("build_mini_signals.py",)
        yield ("hybrid_source.py",)
        yield ("decision_road_sdk.py",)
        if not args.skip_encoder:
            yield ("decision_build_encoder.py",)
    yield ("verify",)


def blockers(args, steps):
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        yield "Win64 CPython required for the CARLA 0.9.15 DLLs"
    if sys.version_info < (3, 11):
        yield "Python 3.11+ required"
    for module in ("numpy", "psutil"):
        if importlib.util.find_spec(module) is None:
            yield "Missing Python package: " + module
    if args.check:
        return
    if not args.skip_encoder and importlib.util.find_spec("pybind11") is None:
        yield "Missing Python package: pybind11"
    for exe in ("git", "cmake"):
        if not shutil.which(exe):
            yield "Missing on PATH: " + exe
    if sys.platform == "win32":
        vswhere = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        if not vswhere.is_file():
            yield "Install Visual Studio x64 C++ build tools and Windows SDK"
    for name, *_ in steps:
        if name.endswith(".py") and not (ROOT / "tools" / name).is_file():
            yield "Missing build tool: tools/" + name
    inputs = [
        ROOT / "core/physics/physx/CMakeLists.txt", ROOT / "core/road_sdk/CMakeLists.txt",
        ROOT / "core/probe/cooked.cpp", CARLA / "LibCarla/source/carla/trafficmanager/ALSM.cpp",
        CARLA / "LibCarla/source/third-party/pugixml/pugixml.cpp",
        PLUGIN / "Sensor/CollisionSensor.cpp", PLUGIN / "Walker/WalkerController.cpp",
        PLUGIN / "Traffic/StopSignComponent.cpp", PLUGIN / "Vehicle/VehicleVelocityControl.cpp",
        ue.SERVER / "Engine/Config/BaseEngine.ini", ue.SERVER / "CarlaUE4/Config/DefaultEngine.ini",
        ue.SERVER / "CarlaUE4/Content/Carla/Blueprints/Walkers/WalkerFactory.uasset",
        *(SERVER_DLL / (name + "_x64.dll") for name in ue.DLLS),
    ]
    if not args.checkout or ue.REPO.exists():
        inputs.extend([ue.REPO / ".git", ue.REPO / ue.XML,
                       ue.REPO / ue.PHYSX / "PhysX_3.4/Include/PxSceneDesc.h"])
    if not args.fetch:
        inputs.extend(ue.REPO / ue.LIB_PATH / (name + "_x64.lib") for name in ue.LIBS)
    if ("fleet_boost.py",) in steps:
        inputs.append(CARLA / "Util/BuildTools/Setup.bat")
        if not args.fetch:
            inputs.append(ROOT / ".sources/boost_1_80_0.tar.bz2")
    for path in inputs:
        if not path.exists():
            yield "Missing: " + path.relative_to(ROOT).as_posix()


def build_reader():
    """Link cooked.cpp against the same verified UE SDK as lite_physx.

    The older standalone cooked_geometry.build uses a second vc14 SDK.
    Its reader protocol is unchanged, but UE names the extensions lib differently.
    """
    project = COOKED / "project"
    project.mkdir(parents=True, exist_ok=True)
    (project / "CMakeLists.txt").write_text(
        """cmake_minimum_required(VERSION 3.20)
project(cooked_reader LANGUAGES CXX)
add_executable(cooked "${LITE_ROOT}/core/probe/cooked.cpp")
target_compile_features(cooked PRIVATE cxx_std_17)
target_include_directories(cooked PRIVATE "${PX}/PhysX_3.4/Include" "${PX}/PxShared/include")
foreach(name PhysX3Extensions PhysX3 PhysX3Common PhysX3Cooking PxFoundation PxPvdSDK)
  target_link_libraries(cooked PRIVATE "${PX}/Lib/Win64/VS2015/${name}_x64.lib")
endforeach()
set_target_properties(cooked PROPERTIES RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}")
""", encoding="utf8")
    subprocess.run(["cmake", "-S", project, "-B", COOKED, "-A", "x64",
                    "-DLITE_ROOT:PATH=" + ROOT.as_posix(),
                    "-DPX:PATH=" + (ue.REPO / ue.PHYSX).as_posix()], check=True)
    subprocess.run(["cmake", "--build", COOKED, "--config", "Release",
                    "--target", "cooked", "--parallel", "1"], check=True)


def verify():
    """Use the actual runtime loaders so ABI and digest failures are fatal."""
    sys.path.insert(0, str(ROOT / "python"))
    from carla_lite import _decision, b2d_hybrid, b2d_lights, b2d_tm, decision_walkers, physx, road_sdk

    if _decision.abi != 4 or _decision.max_channels != 88 or not _decision.select_channels:
        raise ValueError("Rebuild _decision with tools/decision_build_encoder.py")
    if physx.FLEET_LIBRARY != physx.DECISION_PHYSX:
        raise RuntimeError("The decision adapter is missing or disabled")
    meta = json.loads(physx.DECISION_PHYSX.with_name("runtime.json").read_bytes())
    if meta.get("variant") != "fleet" or meta.get("pose_audit"):
        raise ValueError("Expected the decision fleet variant")
    generated = physx.DECISION_PHYSX.parents[1] / "ue_private"
    for key, filename in (("collision_source", "collision.inl"), ("spawn_filter", "spawn_filter.inl"),
                          ("character", "character.inl"), ("walker_input", "walker_input.inl")):
        if meta[key]["header"] != ue.sha256(generated / filename):
            raise ValueError("Unexpected generated adapter: " + filename)
    # The character extractor stores host-native relative paths.
    files = {Path(k).as_posix(): v for k, v in meta["character"]["files"].items()}
    if files["data/decision-walkers.json"] != ue.sha256(WALKERS):
        raise ValueError("Character adapter and walker catalog disagree")
    decision_walkers.catalog()
    physx.select_runtime("carla-0.9.15", fleet=True)
    physx._load()
    b2d_tm._load(b2d_tm.DECISION_LIBRARY)
    b2d_hybrid._load(b2d_hybrid.LIBRARY)
    b2d_lights._load(physx.DECISION_PHYSX.with_name("lite_lights.dll"))
    signals = b2d_lights._load(b2d_lights.SIGNALS)
    if not all(hasattr(signals, name) for name in ("ll_tick_physical", "ll_vehicles_mask")):
        raise ValueError("Missing physical signal callbacks")
    road_sdk._library()
    # An empty stream initializes and tears down the packaged PhysX runtime.
    subprocess.run([COOKED / "cooked.exe"], cwd=SERVER_DLL, input=b"", check=True, timeout=30,
                   env=dict(os.environ, PATH=str(SERVER_DLL) + os.pathsep + os.environ["PATH"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="print plan and missing inputs without side effects")
    parser.add_argument("--checkout", action="store_true", help="allow initial authorized UE sparse checkout")
    parser.add_argument("--fetch", action="store_true", help="allow fetching missing UE libraries and Boost")
    parser.add_argument("--skip-encoder", action="store_true", help="reuse an already built Win64 _decision")
    parser.add_argument("--check", action="store_true", help="only verify an existing Win64 build")
    args = parser.parse_args(argv)
    if args.check and (args.checkout or args.fetch or args.skip_encoder):
        parser.error("--check cannot be combined with build flags")
    steps = list(plan(args))
    problems = list(blockers(args, steps))
    if args.dry_run:
        for step in steps:
            print("PLAN", *step)
        for problem in problems:
            print("BLOCKED", problem)
        return
    if problems:
        parser.error("\n".join(problems))
    import psutil
    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:1])
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    os.environ.update(CMAKE_BUILD_PARALLEL_LEVEL="1", CL="/MP1", OMP_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1",
                      PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=os.pathsep.join(
                          (str(ROOT / "python"), str(ROOT / "tools"))))
    for name, *flags in steps:
        print("==>", name, *flags, flush=True)
        if psutil.virtual_memory().available < (6 if args.check else 8) * 2**30:
            raise MemoryError("Insufficient free RAM for " + name)
        if name == "cooked.exe":
            build_reader()
        elif name == "verify":
            verify()
        else:
            subprocess.run([sys.executable, "-B", ROOT / "tools" / name, *flags], cwd=ROOT, check=True)
    print("Verified native runtime. Fleet measurements and route assets require separate preparation.")


if __name__ == "__main__":
    main()
