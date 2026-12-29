"""Import local Win64 inputs for route 24721. Never take a previously baked BEV.

Use only a trusted installation you are authorized to run. Native libraries and
upstream scenario Python are executable inputs. Checksums check copy integrity,
not provenance. Imported files stay in ignored directories.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

ASSETS = "data/b2d-map-assets"
XML = "logs/b2d-coverage/official-c10a3a91/bench2drive_0.0.4_val.xml"
DLLS = {
    "build-physx-decision/Release": (
        "lite_lights", "lite_tm", "lite_physx", "PhysX3Common_x64",
        "PhysX3Cooking_x64", "PhysX3_x64", "PxFoundation_x64", "PxPvdSDK_x64"),
    "build-hybrid/Release": ("lite_hybrid",),
    "build-mini-signals": ("lite_signals",),
    "build-road-sdk/Release": ("lite_road",),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paths(source, *, rebuild_town=False, import_sources=True):
    """Collect only Town01 and 24721, plus shared fleet and behavior inputs."""
    files = {XML, "data/xodr/Town01.xodr", "data/fleet-vehicles/runtime.json",
             "build-cooked/cooked.exe",
             "docs/b2d_semantics/behavior_bindings.csv",
             "docs/b2d_semantics/traffic_anchors.json",
             "docs/b2d_semantics/behavior_cache/24721.json.gz",
             ASSETS + "/index.json", ASSETS + "/routes/24721.npz",
             ASSETS + "/routes/24721.json.gz", ASSETS + "/sources/24721.json.gz",
             ASSETS + "/junction_handoff/24721.json.gz",
             ASSETS + "/road_starts/24721.json.gz", ASSETS + "/cooked/24721/scene.npz",
             "data/decision-weather.json", "data/decision-blueprint-order.json"}
    for folder, names in DLLS.items():
        files.add(folder + "/runtime.json")
        files.update(f"{folder}/{name}.dll" for name in names)
    for pattern in ("data/decision-*.json", ASSETS + "/*.json"):
        files.update(p.relative_to(source).as_posix() for p in source.glob(pattern))
    for layer in ("overlays", "road_extensions"):
        name = f"{ASSETS}/{layer}/24721.json"
        files.add(name)
        for shape in json.loads((source / name).read_bytes())["shapes"]:
            key = shape.get("sha256")
            if key:
                if not re.fullmatch("[0-9a-f]{64}", key):
                    raise ValueError("Invalid stream identifier in " + name)
                files.add(f"{ASSETS}/{layer}/streams/{key}.bin")
    folders = ["data/fleet-vehicles", "data/maps/Town01", "data/exports/Town01",
               "data/cooked-mkz-town01", ASSETS + "/towns/Town01", ASSETS + "/cooked/24721"]
    folders.extend("data/decision-" + p for p in ("bikes", "doors", "parked", "props", "props-fixed"))
    for folder in folders:
        for path in (source / folder).rglob("*"):
            if path.is_file() and path.suffix in {".json", ".jsonl", ".npy", ".npz", ".bin", ".gz", ".px", ".xodr"}:
                files.add(path.relative_to(source).as_posix())
    for folder in ("Bench2Drive/scenario_runner/srunner", "Bench2Drive/leaderboard/leaderboard",
                   "Bench2Drive/tools", "carla/PythonAPI/carla/agents",
                   "carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla"):
        if not import_sources:
            break
        for path in (source / ".sources" / folder).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".h", ".cpp"}:
                files.add(path.relative_to(source).as_posix())
    if rebuild_town:
        generated = ("docs/b2d_semantics/", "data/maps/", "data/xodr/",
                     "data/decision-weather.json", ASSETS + "/index.json",
                     *(ASSETS + "/" + k + "/" for k in
                       ("routes", "towns", "sources", "junction_handoff", "road_starts")))
        files = {f for f in files if not f.startswith(generated)}
        base = ".sources/carla/LibCarla/source/carla/"
        files.add(base + "rpc/WeatherParameters.h")
        for name in ("CachedSimpleWaypoint.cpp", "InMemoryMap.cpp", "LocalizationStage.cpp", "Constants.h"):
            files.add(base + "trafficmanager/" + name)
    if not import_sources:
        files = {f for f in files if f != XML and not f.startswith(".sources/")}
    return sorted(files)


def transfer(source, dest, names, *, dry_run=False):
    """Refuse conflicting files and redirected targets before copying anything."""
    dest = dest.resolve()
    pending, manifest = [], {}
    for name in names:
        src, out = source / name, dest / name
        if not out.is_relative_to(dest) or out.resolve() != out or ".." in Path(name).parts:
            raise ValueError(f"Unsafe destination {name}")
        if not src.is_file():
            raise FileNotFoundError(f"Missing input {name}")
        sha = digest(src)
        if out.exists():
            if not out.is_file() or digest(out) != sha:
                raise FileExistsError(f"Refusing to replace {name}. Use a clean checkout.")
        else:
            pending.append((src, out, sha))
        manifest[name] = sha
    if not dry_run:
        for src, out, sha in pending:
            out.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
                staged = Path(tmp.name)
            try:
                shutil.copyfile(src, staged)
                if digest(staged) != sha:
                    raise OSError(f"Input changed during copy: {src.name}")
                out.hardlink_to(staged)
            finally:
                staged.unlink(missing_ok=True)
    return manifest
