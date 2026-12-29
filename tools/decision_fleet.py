"""Build a separate asset-derived Drive4W registry. No renderer or server.

Run decision_wheel_source.py --verify first. Only --publish installs new
models. Never replace a captured model or modify a historical reference.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"python"))
import decision_body as body
import decision_drivetrain as drive
from decision_tire_table import resolve
from decision_vehicle_filters import extract as filters
from carla_lite import fleet_models as fm

WHEELS = ROOT/"build-decision-wheels/wheels.json"
AUDIT = ROOT/"logs/decision/fleet-audit.json"


def checked_json(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def guard():
    if psutil.virtual_memory().available < 6.5*2**30:
        raise MemoryError("Keeping 6.5 GiB available")


def derive(v, ws, *, bikes=False):
    key = v["blueprint"]
    model = body.extract(v, ws, bikes=bikes)
    d = drive.extract(v, bikes=bikes)
    p = model["physx"]
    p.update(d["physx"])
    c = d["physics_control"]
    table = resolve(v, bikes=bikes)
    if ws["friction"] != table["cooked_friction"] or ws["tire_paths"] != table["tire_paths"]:
        raise ValueError(f"Mixed tire assets for {key}")
    masks = filters(v, bikes=bikes)
    wheel_mask = masks.pop("wheel_filter")
    for s in p["shapes"]:
        s.update(masks)
    p.update(wheels=[dict(w, filter=wheel_mask, type=t)
                     for w, t in zip(ws["wheels"], table["type"], strict=True)], mass=ws["mass"])
    c["wheels"] = [dict(tire_friction=f) for f in table["friction"]]
    # PxRigidBody stores the reciprocal in binary32. A second reciprocal
    # through getMass() need not recover the original CDO float.
    if np.float32(1.)/np.float32(c["mass"]) != ws["inverse_mass_inertia"][3]:
        raise ValueError(f"Mass mismatch for {key}")
    model.update(physics_control=c, drag_size_cm=d["drag_size_cm"], source="ue426_cooked",
                 tire_assets=table["tire_paths"], tire_friction_before_begin_play=table["cooked_friction"])
    fm.encode(model)
    return model


def compare(model, capture):
    a = fm.encode(model)
    b = fm.encode(capture)
    # Earlier packs use zero as the native constructor default for drag size.
    b[2:4] = np.where(b[2:4] == 0, np.array([180.,140.],np.float32), b[2:4])
    np.testing.assert_allclose(a, b, rtol=2.e-6, atol=2.e-5)
    actual, expected = model["physx"], capture["physx"]
    for group in ("query_filter", "simulation_filter"):
        assert actual["shapes"][0][group] == expected["shapes"][0][group]
    assert [w["filter"] for w in actual["wheels"]] == [w["filter"] for w in expected["wheels"]]
    assert model["sha256"] == capture["sha256"] and model["hull"] == capture["hull"]
    aa, bb = model["bounding_box"], capture["bounding_box"]
    assert aa["extent"] == bb["extent"] and aa["rotation"] == bb["rotation"]
    diff = np.asarray(aa["location"])-bb["location"]
    inv = np.asarray(actual["inverse_mass_inertia"])/expected["inverse_mass_inertia"]-1.
    np.testing.assert_allclose(actual["inverse_mass_inertia"], expected["inverse_mass_inertia"],
                               rtol=2.e-6, atol=0)
    # World-space placement and inverse transform are absent from local geometry.
    np.testing.assert_allclose(aa["location"],bb["location"],atol=2.e-5,rtol=0)
    return dict(exact_fields=int((a==b).sum()), total_fields=int(a.size),
                different_indices=np.flatnonzero(a!=b).tolist(), delta_location_m=diff.tolist(),
                max_relative_inverse_mass_inertia=float(np.abs(inv).max()))


def read_back(models):
    from carla_lite.mini import MKZWorld
    from carla_lite.fleet import Fleet
    from carla_lite.physx import FLEET_LIBRARY, DECISION_PHYSX
    if FLEET_LIBRARY != DECISION_PHYSX:
        raise RuntimeError("Build the decision fleet DLL with body extensions first")
    out = {}
    with MKZWorld(route_id=24721, fleet=True) as world:
        fleet = Fleet(world)
        fleet.model_ids = fm.install(fleet, models=models)
        for j, (name, model) in enumerate(models.items(), 1):
            guard()
            fleet.control(np.array([[j,*world.route[15,:4],0.,0.,0.]]),models=[name])
            p = model["physx"]
            ref = np.array([*(100*x for x in p["com"]), *p["inverse_mass_inertia"],
                            *(w["wheel"][0] for w in p["wheels"]),
                            *(w["suspension"][0] for w in p["wheels"]),
                            *(w["suspension"][4] for w in p["wheels"]),
                            p["engine"][1], p["latency"], j, 0], np.float32)
            observed = fm.profile(fleet,0)
            count = fm.hull_count(fleet,0)
            if count != len(p["shapes"]):
                raise ValueError(f"Wrong number of chassis hulls for {name}: {count}")
            # Both compiled paths must agree exactly, separately from the
            # measured CARLA comparison with pre-existing capture tolerances.
            np.testing.assert_array_equal(observed,ref,err_msg=name)
            out[name] = dict(hulls=count, profile=observed.tolist(), exact=int((observed==ref).sum()),
                             differing=np.flatnonzero(observed!=ref).tolist())
    return out


def build():
    guard()
    stock, measured_sha256 = checked_json(fm.ROOT/"runtime.json")
    ws, _ = checked_json(WHEELS)
    if set(ws["validation"]) != set(stock["models"]) or any(
            v["mismatches"] for v in ws["validation"].values()):
        raise ValueError("Wheel capture validation incomplete")
    from decision_wheel_source import generate
    if generate()[1]["revision"] != ws["revision"]:
        raise ValueError("Run the matching private wheel bake first")
    models, audit = {}, {}
    for key, table in ws["models"].items():
        guard()
        v, digest = checked_json(fm.ROOT/key/"vehicle.json")
        if v["blueprint"] != key or digest != ws["manifest"]["assets"][key]:
            raise ValueError(f"Stale wheel bake for {key}")
        model = models[key] = derive(v,table)
        model["vehicle_json_sha256"] = digest
        if key in stock["models"]:
            audit[key] = compare(model, stock["models"][key])
    if set(audit) != set(stock["models"]):
        raise ValueError("All previously captured models must be audited")
    profiles = read_back(models)
    additional = {k: v for k,v in models.items() if k not in stock["models"]}
    pack = dict(schema=1, measured_sha256=measured_sha256, vehicle_revision=ws["manifest"]["commit"],
                wheel_revision=ws["revision"], bbox_source=body.BOX_SHA, ini_sha256=body.INI_SHA,
                scope="Original cooked Drive4W. Physics enabled at BeginPlay, no friction trigger or physics override.",
                models=additional, excluded=ws["excluded"])
    report = dict(measured=audit, readback=profiles, added=list(additional), excluded=ws["excluded"],
                  wheel_revision=ws["revision"], measured_sha256=measured_sha256)
    return pack, report


def publish(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--publish", action="store_true")
    args=ap.parse_args()
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:1])
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name=="nt" else max(10,proc.nice()))
    pack, report=build()
    publish(AUDIT, report)
    if args.publish:
        publish(fm.ROOT/"derived.json",pack)
    print(len(report["measured"]), "matched captures,",len(report["readback"]),"SDK profiles,",
          sum(x["hulls"] for x in report["readback"].values()),"hulls,",
          len(pack["models"]), "published" if args.publish else "eligible")
