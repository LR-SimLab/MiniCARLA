"""Prepare the 220 Bench2Drive decision maps, one route at a time, without a server.

Run .venv/Scripts/python.exe -B tools/decision_maps.py --out data/decision-maps
Use --ids 24721 4104 for a subset. catalog/audit.csv describes the requested run.
"""
import argparse
from contextlib import contextmanager
import csv
import gc
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

PROJECT = Path(__file__).resolve().parents[1]
GIB = 1 << 30


def _guard(out):
    import psutil
    spare = psutil.virtual_memory().available - 6*GIB
    if spare <= 0:
        raise MemoryError("Available RAM below 6 GiB")
    if shutil.disk_usage(out).free < 6*GIB:
        raise OSError("Insufficient disk space to preserve 6 GiB")
    return spare


def _pin():
    import psutil
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else 19)
    proc.cpu_affinity(proc.cpu_affinity()[:1])


def _plan(rows,ids):
    by_id = {r["id"]:r for r in rows}
    if len(by_id)!=len(rows) or (ids is not None and
            (len(ids)!=len(set(ids)) or not set(ids).issubset(by_id))):
        raise ValueError("Unknown or duplicate route ID")
    return sorted((by_id[key] for key in ids or by_id),key=lambda r:(r["town"],int(r["id"])))


def audit(view,manifest,*,z_tol=.5):
    """Count GRP samples over a driving surface in the same pixel and elevation."""
    import numpy as np
    from carla_lite.decision_map import BIT
    spec,sources = manifest["spec"],manifest["sources"]
    ev = view.evidence
    width,height = view.size
    points = np.floor(view.path[:,:2].astype(float)/view.cell).astype(np.int64) - view.origin
    if (points<0).any() or (points[:,0]>=width).any() or (points[:,1]>=height).any():
        raise ValueError("Route lies outside the baked map")
    slots = points[:,1]*width + points[:,0]
    misses,visible = [],[]
    flags = view.spans[:,2]
    z = view.spans.view(np.float32)[:,:2]
    for i,slot in enumerate(slots):
        lo,hi = view.starts[slot:slot+2]
        empty = (flags[lo:hi] & BIT["road"]) == 0
        if empty.all():
            misses.append(i)
            continue
        floor = z[lo:hi][~empty]
        level = float(view.path[i,2])
        dz = float(np.maximum(0,np.maximum(floor[:,0]-level,level-floor[:,1])).min())
        visible.append(dz)
        if dz>z_tol:
            misses.append(i)
    road = np.flatnonzero(flags & BIT["road"])
    stacked = 0
    if len(road):
        cells = np.searchsorted(view.starts,road,side="right")-1
        where = np.r_[0,np.flatnonzero(np.diff(cells))+1]
        spread = np.maximum.reduceat(z[road,1],where)-np.minimum.reduceat(z[road,0],where)
        stacked = int(np.count_nonzero(spread>2.))
    counts = {key:ev[key] for key in ("lanes","extra_samples","parking_objects","crosswalks",
              "town_crosswalk_data","sign_refs","signals","speed_fallback","overlay_present",
              "overlay_shapes","solid_shapes","query_only_shapes","faces_in_crop","tm_graph",
              "junction_handoff")}
    counts.update({"mesh_"+key:ev.get("surface_shapes",{}).get(key,0)
                   for key in ("sidewalk","curb","marking","pole")})
    counts["mesh_candidate_faces"] = ev.get("surface_candidate_faces",0)
    for key in ("verified_no_tile_props","neighbor_gutter_min_m","xodr_crosswalks",
                "cooked_crosswalk_zones","crosswalk_source"):
        counts[key]=ev.get(key)
    gaps = []
    for key in ("overlay_present","tm_graph","junction_handoff","town_crosswalk_data"):
        if key=="overlay_present" and ev.get("verified_no_tile_props"):continue
        if not ev[key]:
            gaps.append(key)
    if not sources["landmarks"]: gaps.append("tm_landmarks")
    if sources["unknown_order"]: gaps.append("light_order")
    if sources["unknown_durations"]: gaps.append("light_durations")
    if sources.get("signal_status") == "source_candidate_no_stock_capture" and (
            sources.get("generated_order") or sources.get("generated_durations")
            or sources.get("preplaced_order") or sources.get("preplaced_durations")):
        gaps.append("light_defaults_unverified")
    if ev["speed_fallback"]: gaps.append("speed_limit")
    if misses: gaps.append("route_road")
    return dict(id=view.rid,town=view.town,scenario=sources["scenario"],
                margin_m=spec["margin"],cell_m=view.cell,cells=width*height,spans=len(view.spans),
                bytes=view.nbytes,npy_bytes=sum(v["bytes"] for v in manifest["arrays"].values()),
                route_points=len(slots),same_height_points=len(slots)-len(misses),
                same_height_fraction=1-len(misses)/len(slots),z_tolerance_m=z_tol,
                no_road_xy=len(slots)-len(visible),max_dz_m=max(visible,default=None),
                missing_indices=json.dumps(misses),stacked_road_cells_gt_2m=stacked,
                missing_lane_friction=int(np.count_nonzero(view.lanes[:,10]==0)),
                route_sign_refs=sources["sign_refs"],light_ids=sources["light_ids"],
                signal_status=sources.get("signal_status"),
                signal_registration=sources.get("signal_registration"),
                light_actors=sources.get("light_actors",sources["light_ids"]),
                junction_only=sources.get("junction_only",0),
                measured_order=sources.get("measured_order",0),
                measured_durations=sources.get("measured_durations",0),
                generated_order=sources.get("generated_order",0),
                generated_durations=sources.get("generated_durations",0),
                preplaced_order=sources.get("preplaced_order",0),
                preplaced_durations=sources.get("preplaced_durations",0),
                unknown_order=sources["unknown_order"],unknown_durations=sources["unknown_durations"],
                tm_landmarks=sources["landmarks"],gaps="|".join(gaps),
                xodr_sha256=ev["xodr_sha256"],route_sha256=ev["route_sha256"],**counts)


def _commit(path,data):
    if path.resolve()!=path:
        raise ValueError("Catalog path must not be redirected")
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
    try:
        # An open Windows reader (including an indexer) may briefly deny
        # delete sharing. Preserve the last committed catalog on failure.
        for delay in (0., .025, .05, .1, .2, .4, .8):
            if delay:
                time.sleep(delay)
            try:
                tmp.replace(path)
                break
            except PermissionError as exc:
                if getattr(exc, "winerror", None) not in (5,32) or delay == .8:
                    raise
    finally:
        tmp.unlink(missing_ok=True)


def _catalog(folder,rows,requested):
    csv_text = io.StringIO(newline="")
    writer = csv.DictWriter(csv_text,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    binary = csv_text.getvalue().encode("utf-8-sig")
    total = sum(r["route_points"] for r in rows)
    covered = sum(r["same_height_points"] for r in rows)
    summary = dict(schema=1,requested=requested,complete=len(rows)==len(requested),
                   towns=len({r["town"] for r in rows}),scenarios=len({r["scenario"] for r in rows}),
                   count=len(rows),npy_bytes=sum(r["npy_bytes"] for r in rows),
                   route_points=total,same_height_points=covered,same_height_fraction=covered/total,
                   audit_sha256=hashlib.sha256(binary).hexdigest(),routes=rows)
    _commit(folder/"audit.csv",binary)
    _commit(folder/"index.json",json.dumps(summary,indent=2,allow_nan=False).encode())


@contextmanager
def _reader():
    """Run the same PhysX reader against a prepared runtime on Windows or Wine."""
    from carla_lite import decision_static as meshes
    reader, sdk = meshes._READER, meshes._SDK
    prepared = PROJECT / "build-physx-decision/Release"
    if not sdk.is_dir() and (prepared / "PhysX3_x64.dll").is_file():
        meshes._SDK = prepared
    try:
        if sys.platform == "linux" and os.environ.get("WINELOADER"):
            with tempfile.TemporaryDirectory(dir=PROJECT / "build-cooked") as folder:
                launcher = Path(folder) / "run-reader"
                launcher.write_text('#!/bin/sh\nexec "$WINELOADER" "$MINICARLA_READER"\n', encoding="ascii")
                launcher.chmod(0o700)
                os.environ["MINICARLA_READER"] = str(reader)
                meshes._READER = launcher
                yield
        else:
            yield
    finally:
        meshes._READER, meshes._SDK = reader, sdk


def _worker(args):
    from carla_lite.b2d_map_assets import coverage
    from carla_lite import decision_cache as cache
    root = args.out.resolve()
    catalog = cache._child(root,"catalog")
    catalog.mkdir(exist_ok=True)
    plan = _plan(coverage()["routes"],args.ids)
    requested = [r["id"] for r in plan]
    rows = []
    for source in plan:
        _guard(root)
        rid = source["id"]
        kwargs = dict(margin=args.margin,cell=args.cell,cache_dir=root)
        view = cache.prepare(rid,**kwargs)
        m = cache.metadata(rid,**kwargs)
        if source["town"]!=view.town or source["xodr_sha256"]!=view.evidence["xodr_sha256"]:
            raise ValueError("Index disagrees with baked map "+rid)
        row = audit(view,m)
        file = cache._folder(root,m["spec"])/"manifest.json"
        row.update(manifest=file.relative_to(root).as_posix(),manifest_sha256=cache._sha(file))
        rows.append(row)
        del view,m
        gc.collect()
        print(f'{len(rows)}/{len(plan)} {row["town"]} {rid} road {row["same_height_points"]}/'
              f'{row["route_points"]} {row["npy_bytes"]/2**20:.2f} MiB',flush=True)
    # Each route has already been published independently. Only publish the
    # aggregate after the whole request succeeds. Resume uses route manifests.
    _catalog(catalog,rows,requested)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=PROJECT/"data/decision-maps")
    ap.add_argument("--ids",nargs="+")
    ap.add_argument("--cell",type=float,default=.25)
    ap.add_argument("--margin",type=float,default=56.)
    ap.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        if sys.stdin.readline().strip()!="go":
            raise RuntimeError("Missing job limits")
        sys.path.insert(0,str(PROJECT/"python"))
        with _reader():
            _worker(args)
        return
    _pin()
    args.out.mkdir(parents=True,exist_ok=True)
    cap = min(2*GIB,_guard(args.out))
    if cap < GIB//2:
        raise MemoryError("Not enough room for map processing above the 6 GiB reserve")
    env = dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="-1",PYTHONUTF8="1")
    child = subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),*sys.argv[1:],"--worker"],
                             stdin=subprocess.PIPE,env=env,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    job = None
    try:
        if os.name=="nt":
            from b2d_traffic_anchors import place_in_job
            lib,job = place_in_job(child,cap)
        child.stdin.write(b"go\n")
        child.stdin.close()
        while child.poll() is None:
            _guard(args.out)
            time.sleep(.15)
        if child.returncode:
            raise SystemExit(child.returncode)
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        if job is not None:
            lib.CloseHandle(job)


if __name__=="__main__":
    main()
