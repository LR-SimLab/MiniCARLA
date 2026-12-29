"""Offline Town01 extraction for the 24721 Gymnasium example (Win64).

Run after rebuild_native.py. Supply unpacked WindowsNoEditor under
.sources/server, the original .sources/CARLA_0.9.15.zip (or its dist.json),
.sources/carla, .sources/Bench2Drive and .sources/ue4-carla-physics.
Use --dry-run to see outstanding measured inputs. A fresh checkout cannot
infer those inputs from source code. Never launches a CARLA server.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / ".sources"
TOOLS = ROOT / "tools"
DATA = ROOT / "data"
MAP = DATA / "b2d-map-assets"
DOC = ROOT / "docs/b2d_semantics"
CONTENT = SRC / "server/WindowsNoEditor/CarlaUE4/Content/Carla"
ARCHIVE = SRC / "CARLA_0.9.15.zip"
DIST = SRC / "dist.json"
XML = ROOT / "logs/b2d-coverage/official-c10a3a91/bench2drive_0.0.4_val.xml"
XODR = DATA / "xodr/Town01.xodr"
PY310 = ROOT / ".mapenv/python.exe"
ASSET_READER = ROOT / "build-cooked/cooked.exe"
STOCK = ROOT / "logs/fleet-models/stock"
FLEET = DATA / "fleet-vehicles"
SCENE = MAP / "cooked/24721"
EXTERNAL_MANIFESTS = [
    MAP / "stock_signals.json", MAP / "road_filters.json", MAP / "road_materials.json",
    MAP / "signal_defaults.json", MAP / "light_areas.json", MAP / "stop_areas.json",
    MAP / "crosswalk_zones.json", DATA / "decision-blueprint-order.json",
    DATA / "decision-actor-lights.json", DATA / "decision-walkers.json",
]
ZIP_INDEX_SHA = "b0d119c0607536e8b1682b849d5789d72e83bf62bd72d26dd995b729d72f4719"
XML_SHA = "f9bce9fd9315a8c96e2df66cb4626438fc3f3a38e18a8de0f0fcf66d564497e3"
XODR_SHA = "97a7f6ac67812567e5c8ee0599cd823b23f80f30f3f97c502212e38b72e2b709"
MEASURED = [
    *(DATA / "exports/Town01" / f for f in ("world.json", "objects.jsonl", "boxes.npy")),
    *(DATA / "mkz-route2-corridor" / f for f in (
        "manifest.json", "vehicle.json", "filters.json", "scene.npz", "ue_static.npz")),
    STOCK / "catalog.json",
    DATA / "cooked-mkz-town01/manifest.json",
    DATA / "cooked-mkz-town01/vehicle.json",
]


def checked(raw, expected, name):
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected source revision: {name}")
    return raw


def put(path, raw):
    """Publish immutable inputs without replacing user files."""
    if path.is_file():
        if path.read_bytes() != raw:
            raise FileExistsError(f"Conflicting input at {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)


def ensure_xml(fetch=False):
    if XML.exists():
        checked(XML.read_bytes(), XML_SHA, XML)
        return
    src = SRC / "Bench2Drive/leaderboard/data" / XML.name
    if src.is_file():
        raw = src.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() == XML_SHA:
            put(XML, raw)
            return
    if not fetch:
        raise FileNotFoundError("Expected the c10a3a91 validation XML. Supply it under logs/b2d-coverage/"
                                "official-c10a3a91 or run tools/gym_sources.py")
    # Read the validation blob from its own revision without updating the
    # behavior checkout. Git returns original bytes regardless of autocrlf.
    rev = "c10a3a91aef3625852a9ea58c0f13ecb327dcbe5"
    with tempfile.TemporaryDirectory(dir=SRC) as tmp:
        git = ["git", "-C", tmp]
        subprocess.run([*git, "init", "-q"], check=True)
        subprocess.run([*git, "remote", "add", "origin",
                        "https://github.com/Thinklab-SJTU/Bench2Drive.git"], check=True)
        subprocess.run([*git, "fetch", "--no-tags", "--depth=1", "--filter=blob:none",
                        "origin", rev], check=True, timeout=120)
        raw = subprocess.check_output([*git, "show", rev + ":leaderboard/data/" + XML.name],
                                      timeout=120)
        put(XML, checked(raw, XML_SHA, XML.name))


def archive_index(archive):
    rows = [[f.filename, f.header_offset, f.compress_size, f.file_size,
             f.compress_type, f.CRC] for f in archive.infolist()]
    return checked(json.dumps(rows).encode(), ZIP_INDEX_SHA, "CARLA 0.9.15 Win64 ZIP directory")


def install_index():
    if DIST.exists():
        checked(DIST.read_bytes(), ZIP_INDEX_SHA, DIST)
        return
    with zipfile.ZipFile(ARCHIVE) as archive:
        put(DIST, archive_index(archive))


def selected_member(name, maps_only):
    if not name.startswith("WindowsNoEditor/") or name.endswith("/"):
        return False
    if "\\" in name or ":" in name or any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError(f"Unsafe ZIP path: {name}")
    rel = name.split("/", 1)[1]
    if rel.startswith("CarlaUE4/Content/Carla/Maps/"):
        member = rel[len("CarlaUE4/Content/Carla/Maps/"):]
        return member in ("OpenDrive/Town01.xodr", "TM/Town01.bin") or (
            not maps_only and member in ("Town01.umap", "Town01.uexp"))
    if maps_only:
        return False
    if rel.startswith("Engine/Binaries/ThirdParty/PhysX3/Win64/VS2015/"):
        return rel.rsplit("/", 1)[1] in {n + "_x64.dll" for n in (
            "PhysX3", "PhysX3Common", "PhysX3Cooking", "PxFoundation", "PxPvdSDK")}
    if rel in ("Engine/Config/BaseEngine.ini", "CarlaUE4/Config/DefaultEngine.ini"):
        return True
    return rel.startswith(("Engine/Content/EngineMeshes/Cylinder.", "CarlaUE4/Content/Carla/")) and (
        rel.endswith((".uasset", ".uexp")))


def unpack_distribution(path, *, maps_only, dry_run=False):
    """Stage verified members outside Git. Do not extract or run the server."""
    destination = SRC / ("town01-inputs" if maps_only else "server")
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Use a clean checkout. Refusing to overwrite {destination}")
    with zipfile.ZipFile(path) as archive:
        index = archive_index(archive)
        items = [m for m in archive.infolist() if selected_member(m.filename, maps_only)]
        total = sum(m.file_size for m in items)
        print(f"CARLA archive: {len(items)} members, {total / 2**20:.1f} MiB")
        if maps_only and len(items) != 2:
            raise ValueError("Missing Town01 OpenDRIVE or TM data")
        if not dry_run:
            if shutil.disk_usage(ROOT).free < total + 6 * 2**30:
                raise OSError("Insufficient space to unpack and preserve 6 GiB")
            SRC.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=SRC) as tmp:
                stage = Path(tmp) / "inputs"
                for member in items:
                    out = stage / member.filename
                    out.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(member) as reader, out.open("xb") as writer:
                        shutil.copyfileobj(reader, writer, length=1024**2)
                if not maps_only:
                    put(DIST, index)
                stage.rename(destination)
    return destination / "WindowsNoEditor/CarlaUE4/Content/Carla/Maps"


def route_rows():
    routes = ET.fromstring(checked(XML.read_bytes(), XML_SHA, XML))
    rows = [dict(id=r.attrib["id"], town=r.attrib["town"],
                 scenario=r.find("scenarios/scenario").attrib["type"]) for r in routes.findall("route")]
    if (len(rows) != 220 or len({r["id"] for r in rows}) != 220
            or len({r["scenario"] for r in rows}) != 44
            or dict(id="24721", town="Town01", scenario="HardBreakRoute") not in rows):
        raise ValueError("Unexpected Bench2Drive 0.0.4 task set")
    return rows


def behavior_bindings(rows):
    """Reuse the source dependency walker without requiring editorial data.json."""
    import b2d_behavior_bindings as b

    index = b.source_index()
    classes = index[0]
    records = []
    for name in sorted({r["scenario"] for r in rows}):
        owners = b.inheritance(classes, name)
        path, method = next((classes[owner][0], fn) for owner in owners
                            for fn in classes[owner][1].body
                            if isinstance(fn, ast.FunctionDef) and fn.name == "_create_behavior")
        fields = b.trace(index, dict(name=name, behavior=f"{path.name}#L{method.lineno}"))
        records.append(dict(scenario=name, **fields))
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    file = DOC / "behavior_bindings.csv"
    if file.exists():
        with file.open(encoding="utf-8-sig", newline="") as stream:
            existing = {r["scenario"]: r for r in csv.DictReader(stream)}
        for r in records:
            for field in ("behavior_file", "behavior_sha256_lf", "atomic_behaviors",
                          "atomic_trigger_conditions", "background_manager"):
                if existing[r["scenario"]][field] != r[field]:
                    raise ValueError(f"Unmatched existing binding {r['scenario']}: {field}")
    else:
        put(file, output.getvalue().encode("utf-8-sig"))


def run(script, *args, python=sys.executable):
    command = [str(python), "-B", str(TOOLS / script), *map(str, args)]
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def job(outputs, script, *args, **kwargs):
    """Skip completed stages. Reject partial outputs rather than overwrite."""
    if all(p.is_file() and p.stat().st_size for p in outputs):
        return
    if any(p.exists() for p in outputs):
        raise FileExistsError(f"Partial {script} outputs. Inspect {outputs} in a clean checkout")
    run(script, *args, **kwargs)
    for path in outputs:
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"{script} did not produce {path}")


def sources_worker():
    """Use the actual 220-row XML for scheduling, never invent coverage for other towns."""
    import b2d_sources_export as sources
    import decision_road_start

    plan = route_rows()
    # The stock scheduler reads the 220-route inventory or a 44-route capture
    # report. Both are unavailable on a one-town build. Only id/town/scenario
    # are used by these two workers, all three come from the pinned XML.
    sources.junction_plan = lambda all_routes: plan
    sources.junction_worker("Town01", all_routes=True)
    decision_road_start.worker("Town01")


def maps(install):
    if not PY310.is_file() and not install:
        raise FileNotFoundError("Use --install-map-env for the isolated CARLA 0.9.15 Python 3.10 client")
    run("setup_map.py", *([] if install else ["--check"]))
    # The full-suite controller summarizes every town even for --towns Town01.
    # Use the same two-route worker as the Linux rebuild, including traffic anchors.
    if not (DATA / "exports/Town01/world.json").is_file():
        return
    job([MAP / "index.json", MAP / "towns/Town01/complete.json",
         DOC / "behavior_cache/24721.json.gz", DOC / "traffic_anchors.json",
         MAP / "routes/24721.npz", MAP / "routes/24721.json.gz",
         MAP / "sources/24721.json.gz", MAP / "junction_handoff/24721.json.gz",
         MAP / "road_starts/24721.json.gz", MAP / "towns/Town01/tm_graph.npy",
         MAP / "towns/Town01/tm_graph.meta.json", MAP / "towns/Town01/tm_graph.landmarks.npz"],
        "rebuild_town01.py", "--sources", "--xodr", XODR,
        "--tm-bin", CONTENT / "Maps/TM/Town01.bin", python=PY310)


def physics():
    # The original corridor exporter handles both Town01 routes together.
    job([SCENE / f for f in ("manifest.json", "ue_static.npz", "scene.npz", "vehicle.json", "filters.json")],
        "b2d_map_cooked.py")
    for folder, script in (("overlays", "b2d_map_overlay.py"),
                           ("road_extensions", "b2d_town01_road_extensions.py")):
        job([MAP / folder / "24721.json"], script, "--towns", "Town01")
    job([FLEET / "runtime.json"], "fleet_model_pack.py")
    if len(json.loads((FLEET / "runtime.json").read_bytes())["models"]) != 12:
        raise ValueError("Need all 12 measured Drive4W models")
    job([ROOT / "build-decision-wheels/wheels.json"], "decision_wheel_source.py", "--build")
    job([FLEET / "derived.json"], "decision_fleet.py", "--publish")
    job([DATA / "decision-spawn.json"], "decision_spawn_asset.py")
    job([DATA / "decision-wheel-bones.json"], "decision_wheel_bones.py", "--publish")
    job([ROOT / "build-decision-bikes/wheels.json"], "decision_wheel_source.py", "--build", "--bikes")
    job([DATA / "decision-bikes/derived.json", DATA / "decision-bikes/Cylinder.bin"],
        "decision_bike_assets.py", "--publish")
    job([DATA / "decision-rates.json"], "decision_rates.py", "--write")


def missing():
    absent = [str(p.relative_to(ROOT)) for p in MEASURED if not p.is_file()]
    captures = [p for p in STOCK.glob("vehicle.*") if (p / "physx.json").is_file()
                and (p / "vehicle.json").is_file()]
    if len(captures) != 12:
        absent.append(f"logs/fleet-models/stock/vehicle.*/physx.json + vehicle.json ({len(captures)}/12)")
    return absent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", default="24721", choices=["24721"])
    parser.add_argument("--dry-run", action="store_true", help="show plan and missing inputs without writing")
    parser.add_argument("--metadata-only", action="store_true",
                        help="extract the pinned XML, 220 weather records and 44 bindings on any OS")
    parser.add_argument("--install-map-env", action="store_true", help="allow setup_map.py to download pinned packages")
    parser.add_argument("--sources-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sources_worker:
        sources_worker()
        return
    if args.dry_run:
        print("24721 | Bench2Drive XML -> weather, behavior bindings")
        needed = [SRC / "Bench2Drive/scenario_runner/srunner/scenarios",
                  SRC / "Bench2Drive/leaderboard/leaderboard/utils/route_parser.py",
                  SRC / "carla/LibCarla/source/carla/rpc/WeatherParameters.h"]
        if not XML.exists():
            needed.append(SRC / "Bench2Drive/leaderboard/data" / XML.name)
        for p in needed:
            if not p.exists():
                print("Missing source:", p.relative_to(ROOT))
        if args.metadata_only:
            return
        print("Win64 | OpenDRIVE -> LibCarla map, scenario trees, TM, roads -> verified PhysX hulls and fleet -> BEV")
        needed = [SRC / "ue4-carla-physics", CONTENT / "Maps/TM/Town01.bin", ASSET_READER]
        if not XODR.exists():
            needed.append(CONTENT / "Maps/OpenDrive/Town01.xodr")
        if not DIST.exists():
            needed.append(ARCHIVE)
        if not args.install_map_env:
            needed.append(PY310)
        for p in needed:
            if not p.exists():
                print("Missing prerequisite:", p.relative_to(ROOT))
        for item in missing():
            print("Missing measured input:", item)
        for p in EXTERNAL_MANIFESTS:
            if not p.is_file():
                print("Missing runtime manifest:", p.relative_to(ROOT))
        return
    os.environ.update(PYTHONPATH=os.pathsep.join(map(str, (ROOT / "python", TOOLS))),
                      OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
    ensure_xml()
    rows = route_rows()
    DATA.mkdir(exist_ok=True)
    run("decision_weather.py", *([] if (DATA / "decision-weather.json").exists() else ["--write"]))
    behavior_bindings(rows)
    print("Metadata: 220 routes, 44 scenario bindings. No simulator has been started.")
    if args.metadata_only:
        return
    source = XODR if XODR.is_file() else CONTENT / "Maps/OpenDrive/Town01.xodr"
    put(XODR, checked(source.read_bytes(), XODR_SHA, source))
    install_index()
    if os.name != "nt":
        raise OSError("Cooked extraction uses Win64 CARLA DLLs and the Win64 map job controller")
    if not ASSET_READER.is_file():
        raise FileNotFoundError("Build build-cooked/cooked.exe with tools/rebuild_native.py first")
    job([FLEET / "factory.json", FLEET / "index.json", FLEET / "vehicle.lincoln.mkz_2020/vehicle.json"],
        "fleet_vehicle_assets.py")
    absent = missing()
    maps(args.install_map_env)
    if absent:
        raise FileNotFoundError("Cannot infer measured inputs from cooked source:\n  " + "\n  ".join(absent))
    physics()
    outstanding = [str(p.relative_to(ROOT)) for p in EXTERNAL_MANIFESTS if not p.is_file()]
    if outstanding:
        raise FileNotFoundError("Additional runtime manifests required: " + ", ".join(outstanding))
    if (DATA / "decision-maps/catalog/index.json").exists():
        raise FileExistsError("Preserving existing BEV catalog. Use a clean output directory")
    run("decision_maps.py", "--ids", args.route)
    print("Asset stages completed. Validate the actual world using python -m examples.gym_bev --route 24721")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Asset preparation stopped: {error}") from error
