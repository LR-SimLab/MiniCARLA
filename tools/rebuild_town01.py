"""Bake Town01 geometry and scenario trees with the offline CARLA 0.9.15 wheel.

Use a clean checkout and Python 3.10 with carla, numpy, networkx and (on Linux) psutil.
No CARLA client, service, rendering, UE DLLs or unpickling. A town inventory
describes only the two routes actually built, not the full validation suite.
"""
import argparse
import gzip
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

import rebuild_assets as prep


WORLD = prep.DATA / "exports/Town01/world.json"
PLANNER = prep.SRC / "carla/PythonAPI/carla/agents/navigation/global_route_planner.py"
PLANNER_SHA_LF = "9b164a2de723d91d55cd1203543747580c1c6c509ed0294a6de17b001f7db8d0"
PEDESTRIAN_SHA_LF = "40cc141f22c11ef54d991426280971529afc357819ac39f0da10df475ba000c2"


def available():
    if os.name == "nt":
        from b2d_traffic_anchors import check_ram
        return check_ram()
    import psutil
    free = psutil.virtual_memory().available
    if free < 6 * 2**30:
        raise MemoryError("Town01 extraction requires a 6 GiB memory reserve")
    return free


def configure():
    if sys.version_info[:2] != (3, 10) or version("carla") != "0.9.15":
        raise RuntimeError("Use CPython 3.10 with carla==0.9.15")
    for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    if os.name == "nt":
        # The embedded Windows map client has no psutil. Use the same
        # process-local limits as the original cooked geometry worker.
        import ctypes as ct
        kernel, handle = ct.windll.kernel32, ct.c_void_p(-1)
        mask, system = ct.c_size_t(), ct.c_size_t()
        if not (kernel.GetProcessAffinityMask(handle, ct.byref(mask), ct.byref(system))
                and kernel.SetProcessAffinityMask(handle, ct.c_size_t(mask.value & -mask.value))
                and kernel.SetPriorityClass(handle, 0x4000)):
            raise ct.WinError()
    else:
        import psutil
        proc = psutil.Process()
        if hasattr(proc, "cpu_affinity"):
            proc.cpu_affinity(proc.cpu_affinity()[:1])
        proc.nice(max(10, proc.nice()))
    available()
    sys.path.insert(0, str(prep.ROOT / "python"))


def inputs(args):
    prep.checked(PLANNER.read_text(encoding="utf8").encode(), PLANNER_SHA_LF, PLANNER)
    prep.ensure_xml()
    rows = prep.route_rows()
    ids = {r["id"] for r in rows if r["town"] == "Town01"}
    if ids != {"24721", "25051"}:
        raise ValueError("Unexpected Town01 routes")
    if args.opendrive_only:
        if args.world != WORLD or WORLD.exists():
            raise ValueError("OpenDRIVE-only extraction requires a clean directory without a snapshot")
    else:
        raw = args.world.read_bytes()
        world = json.loads(raw)
        if (world["town"] != "Town01" or world["versions"] != ["0.9.15", "0.9.15"]
                or world["xodr_sha256"] != prep.XODR_SHA or not world["lights"]):
            raise ValueError("Town01 world snapshot and original OpenDRIVE must match")
        prep.put(WORLD, raw)
    prep.put(prep.XODR, prep.checked(args.xodr.read_bytes(), prep.XODR_SHA, args.xodr))
    if not (prep.DOC / "behavior_bindings.csv").exists():
        prep.behavior_bindings(rows)
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xodr", type=Path, default=prep.XODR)
    ap.add_argument("--world", type=Path, default=WORLD)
    ap.add_argument("--opendrive-only", action="store_true",
                    help="use only map references, without live signal geometry or a drivable world")
    ap.add_argument("--sources", action="store_true", help="also bake background and junction paths")
    ap.add_argument("--tm-bin", type=Path, help="also decode the original Town01 TM cache")
    args = ap.parse_args()
    configure()
    import b2d_traffic_anchors as anchors
    import build_map

    # Never replace a previous full or partial bake.
    outputs = [prep.DATA / "maps/Town01", prep.MAP / "towns/Town01",
               prep.MAP / "index.json", anchors.OUTPUT, prep.ROOT / "logs/b2d-behavior/Town01.json"]
    for rid in ("24721", "25051"):
        outputs += [prep.MAP / "routes" / (rid + s) for s in (".json.gz", ".npz", ".part")]
        outputs.append(prep.DOC / "behavior_cache" / (rid + ".json.gz"))
    if args.sources:
        outputs += [prep.MAP / p for p in ("sources", "junction_handoff", "road_starts")]
    for path in outputs:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Use a clean output directory. Refusing to replace {path}")
    pedestrian = anchors.SOURCE.read_bytes()
    prep.checked(pedestrian.replace(b"\r\n", b"\n"), PEDESTRIAN_SHA_LF, anchors.SOURCE)
    ids = inputs(args)
    import b2d_map_assets as assets  # Reads the XML at import time.
    # Only the Win32 memory query is platform-specific. Keep the worker's
    # native SDK, version checks, navigation code and map digest checks.
    if os.name != "nt":
        assets.check_ram = available
        anchors.check_ram = available
    for folder in (assets.OUT / "routes", assets.OUT / "towns", assets.DOC, assets.LOG):
        folder.mkdir(exist_ok=True, parents=True)
    build_map.build(prep.XODR)
    available()
    assets.worker("Town01", hook="b2d_behavior_export")
    town = json.loads((assets.OUT / "towns/Town01/complete.json").read_bytes())
    meta = town["meta"]
    if (meta["town"] != "Town01" or meta["snapshot"] != (not args.opendrive_only)
            or meta["xml_sha256"] != prep.XML_SHA
            or meta["xodr_sha256"] != prep.XODR_SHA or {r["id"] for r in town["routes"]} != ids):
        raise ValueError("Incomplete Town01 map")
    from carla_lite.b2d_map_assets import load_route_assets
    for rid in sorted(ids):
        route = load_route_assets(rid)
        tree = json.loads(gzip.decompress((assets.DOC / "behavior_cache" / (rid + ".json.gz")).read_bytes()))
        if tree.get("route_id") != rid or tree.get("scenario") != route.scenario or not tree.get("tree"):
            raise ValueError(f"Invalid behavior cache for {rid}: {tree.get('error')}")
        print(rid, route.scenario, route.route.shape, hashlib.sha256(route.route.tobytes()).hexdigest())
    available()
    points = anchors.extract("Town01")
    if points["xodr_sha256"] != prep.XODR_SHA or set(points["routes"]) != {"24721"}:
        raise ValueError("Inconsistent traffic anchors")
    assets.save_json(anchors.OUTPUT, dict(carla="0.9.15", xml_sha256=prep.XML_SHA,
                     scenario_sha256=hashlib.sha256(pedestrian).hexdigest(), units="CARLA world metres, radians",
                     xodr_sha256={"Town01": prep.XODR_SHA}, routes=points["routes"]))
    if args.sources:
        (assets.OUT / "sources").mkdir()
        assets.worker("Town01", hook="b2d_sources_export", hook_only=True)
        prep.sources_worker()
    if args.tm_bin:
        from fleet_tm_prepare import compact
        available()
        compact("Town01", binary=args.tm_bin)
    assets.save_json(assets.OUT / "index.json", dict(schema=assets.VERSION,
                     xml_sha256=prep.XML_SHA, towns=[meta], routes=town["routes"]))
    print("Town01 map, anchors and behavior trees verified. No vehicle simulation was run.")


if __name__ == "__main__":
    main()
