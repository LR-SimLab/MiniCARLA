"""Build a private, source-backed bicycle pack from decision_wheel_source --bikes --verify."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess

import psutil

from cooked_geometry import BASE, APP, SDK
from decision_bike_source import BIKES, is_bike_4w
from decision_fleet import ROOT, body, checked_json, derive, drive, fm
from decision_spawn_asset import ASSETS, Package, f32, path_for, require, transform
from decision_wheel_source import CPP, REPO, WHEEL

OUT = ROOT / "data/decision-bikes"
BUILD = ROOT / "build-decision-bikes"
PARENT = "Blueprints/Vehicles/2Wheeled/BP_Base2wheeledNew"


def guard():
    if psutil.virtual_memory().available < 7600 * 2**20:
        raise MemoryError("Keeping 7600 MiB free")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cylinder():
    """Read only the packaged UE default wheel mesh. SDK reports the consumed stream length."""
    guard()
    root = BASE / "Engine/Content"
    name = Path("EngineMeshes/Cylinder")
    pkg = Package(root, name)
    setup, = [pkg.read(i) for i, e in enumerate(pkg.exports, 1) if pkg.obj(e[0]) == "BodySetup"]
    mesh, = [pkg.read(i) for i, e in enumerate(pkg.exports, 1) if pkg.obj(e[0]) == "StaticMesh"]
    entry, = [e for e in pkg.result["exports"].values() if e["class_name"] == "BodySetup"]
    require(not setup.get("AggGeom") and pkg.result["uexp_sha256"] ==
            "9ea2a95b548e02dc516c419db976b0848f0169b5555158edf8ad5aa858d1c61c", "Unexpected wheel geometry")
    raw = pkg.e[entry["tagged_end"]:entry["end"]]
    require(raw.count(b"NXS\x01MESH") == 1 and b"NXS\x01CVXM" not in raw, "Unexpected cooked streams")
    pos = raw.index(b"NXS\x01MESH")
    stream = raw[pos:]
    env = dict(os.environ, PATH=str(SDK) + os.pathsep + os.environ["PATH"])
    response = subprocess.run([str(APP)], cwd=SDK, env=env, input=struct.pack("<I", len(stream))+stream,
                              capture_output=True, timeout=10, check=True).stdout
    n, vertices, triangles = struct.unpack_from("<III", response)
    require(12 <= n <= len(stream) and vertices > 2 and triangles > 0 and
            len(response) == 12+12*vertices+20*triangles, "Invalid SDK mesh response")
    data = stream[:n]
    bounds = mesh["ExtendedBounds"]
    require(all(math.isfinite(x) and x > 0 for x in bounds["BoxExtent"]), "Invalid bounds")
    return data, dict(file="Cylinder.bin", sha256=sha(data), bytes=n, vertices=vertices,
                      triangles=triangles, source_offset=entry["tagged_end"]+pos,
                      origin_cm=bounds["Origin"], extent_cm=bounds["BoxExtent"],
                      package={k: pkg.result[k] for k in ("path", "uasset_sha256", "uexp_sha256")})


def bone_spheres(v):
    rec = v["packages"][v["skeletal_mesh"]]
    poses = rec["bones"]
    root = poses["Bike_Rig"]
    require(root["parent"] == -1 and root["index"] == 0, "Unexpected root")
    bodies = {e["values"]["BoneName"]: e["values"] for e in
              v["packages"][v["physics_asset"]]["exports"].values() if e["class_name"] == "SkeletalBodySetup"}
    names = [w["bone"] for w in v["wheel_positions"]]
    require(set(bodies) == {"Bike_Rig", *names}, "Extra skeletal shapes")
    spheres, responses = [], []
    for name in names:
        pose, b = poses[name], bodies[name]
        require(pose["parent"] == 0 and set(b["AggGeom"]) == {"SphereElems"}, "Unexpected bone")
        elem, = b["AggGeom"]["SphereElems"]
        require(elem["CollisionEnabled"] == "ECollisionEnabled::QueryAndPhysics", "Unexpected sphere flags")
        centre = transform(root, transform(pose, elem["Center"]))
        scale = min(a*b for a, b in zip(root["scale"], pose["scale"], strict=True))
        s = [f32(x) for x in (*centre, scale * elem["Radius"])]
        require(all(map(math.isfinite, s)) and s[3] > 0, "Invalid sphere")
        spheres.append(s)
        responses.append(b.get("CollisionReponse"))
    return spheres, responses


def check_cdo(v):
    require(is_bike_4w(v), "Unsupported 4W bicycle")
    packages = v["packages"]
    child = packages[v["package"]]["exports"]["MovementComp"]["values"]
    parent = packages[PARENT]["exports"]["MovementComp"]["values"]
    source = v["package"] if "WheelSetups" in child else PARENT
    require(v["wheel_setup_source"] == source and v["parent_movement"] == parent
            and v["movement"] == dict(child, WheelSetups=child.get("WheelSetups", parent["WheelSetups"])),
            "Movement inheritance mismatch")
    for w, path, setup in zip(v["wheel_defaults"], v["wheel_sources"], v["movement"]["WheelSetups"], strict=True):
        e = packages[path]["exports"]["Default__"+setup["WheelClass"]]
        require(e["template_path"] == ["/Script/PhysXVehicles", "Default__VehicleWheel"] and
                e["values"] == w and not {"CollisionMesh", "bDontCreateShape", "bAutoAdjustCollisionSize"} & w.keys(),
                "Unexpected wheel override")
    return dict(parent=PARENT, parent_fields=sorted(parent), child_fields=sorted(child),
                wheel_setup_source=source, wheel_sources=v["wheel_sources"],
                bones=[w["bone"] for w in v["wheel_positions"]])


def check_files(v):
    manifest = {}
    for path, package in v["packages"].items():
        guard()
        record = manifest[path] = {}
        for suffix in ("uasset", "uexp"):
            p = (ASSETS/path_for(path)).with_suffix("."+suffix)
            require(p.resolve().is_relative_to(ASSETS.resolve()), "Outside cooked content")
            with p.open("rb") as fp:
                h = hashlib.sha256()
                for chunk in iter(lambda: fp.read(65536), b""):
                    h.update(chunk)
            require(h.hexdigest() == package[suffix+"_sha256"], "Stale package "+path)
            record[suffix+"_sha256"] = h.hexdigest()
    for i, row in enumerate(v["convexes"]):
        h = row["chassis"]
        require(row["transform_baked"] and h["file"] == f"chassis_{i}.bin", "Unexpected hull path")
        data = (fm.ROOT/v["blueprint"]/h["file"]).read_bytes()
        require(data.startswith(b"NXS\x01CVXM") and sha(data) == h["sha256"], "Stale chassis")
    return manifest


def build():
    guard()
    ws, digest = checked_json(BUILD/"wheels.json")
    stock, measured = checked_json(fm.ROOT/"runtime.json")
    require(set(ws["validation"]) == set(stock["models"]) and len(ws["validation"]) >= 12 and
            not any(row["mismatches"] for row in ws["validation"].values()), "Missing stock comparison")
    require(ws["revision"] in (BUILD/"wheel_setup.cpp").read_text(encoding="utf-8"), "Stale wheel build")
    for name in (WHEEL, CPP):
        raw = (REPO/name).read_bytes()
        require(hashlib.sha1(b"blob %d\0" % len(raw)+raw).hexdigest() == ws["manifest"]["sources"][name],
                "Stale wheel source")
    require('TEXT("/Engine/EngineMeshes/Cylinder")' in (REPO/WHEEL).read_text(encoding="utf-8-sig"),
            "Unexpected default wheel")
    models, evidence = {}, {}
    for key in BIKES:
        guard()
        v, vehicle_sha = checked_json(fm.ROOT/key/"vehicle.json")
        require(v["blueprint"] == key and vehicle_sha == ws["manifest"]["assets"][key], "Stale bicycle")
        e = evidence[key] = check_cdo(v)
        e["packages"] = check_files(v)
        row = ws["models"][key]
        model = models[key] = derive(v, row, bikes=True)
        model["vehicle_json_sha256"] = vehicle_sha
        model["spheres_cm"], e["body_responses"] = bone_spheres(v)
        d = drive.extract(v, centres_cm=[w["centre"] for w in row["wheels"]], bikes=True)
        model["physx"]["ackermann"] = d["physx"]["ackermann"]
        e["drive_sources"] = d["source_sha256_lf"]
        e["idle_brake_input"] = d["idle_brake_input"]
        fm.encode(model)
    stream, mesh = cylinder()
    return dict(schema=1, measured_sha256=measured, vehicle_revision=ws["manifest"]["commit"],
                wheel_revision=ws["revision"], wheels_sha256=digest, bbox_source=body.BOX_SHA,
                ini_sha256=body.INI_SHA, models=models, evidence=evidence, cylinder=mesh,
                scope="Cooked bicycle Drive4W + original SDK wheel bake. Unmeasured in CARLA. "
                      "No Blueprint script execution, trigger overrides or rider animation. "
                      "Hulls relative to data/fleet-vehicles. Spheres are reference-pose overlap inputs only."), stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    p = psutil.Process()
    p.cpu_affinity(p.cpu_affinity()[:1])
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    pack, data = build()
    raw = (json.dumps(pack, indent=2, allow_nan=False)+"\n").encode()
    if args.publish:
        OUT.mkdir(exist_ok=True)
        for path, content in ((OUT/"Cylinder.bin", data), (OUT/"derived.json", raw)):
            if path.exists():
                require(path.read_bytes() == content, "Refusing to overwrite "+str(path))
            else:
                with path.open("xb") as fp:
                    fp.write(content)
    print(list(pack["models"]), pack["cylinder"], sha(raw))


if __name__ == "__main__":
    main()
