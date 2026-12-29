"""Read cooked four-wheel bone poses and PhysicsAsset spheres, offline.

Run with --publish once, then --check.  The reference is not an animation
capture. The mesh pose is checked by small seeks, not by loading render data.
"""
import argparse
import json
import math
from pathlib import Path
import struct

import psutil

if __package__:
    from . import decision_spawn_asset as spawn
else:
    import decision_spawn_asset as spawn


OUTPUT = spawn.ROOT / "data/decision-wheel-bones.json"
SPAWN_SHA = "32ec4ed5d1ac663f4d91780a5228adb78679c58f8987dd86151542086d2ffbe3"
ROOT_BONE = "Vehicle_Base"
require = spawn.require


def guard():
    if psutil.virtual_memory().available < 8500 * 2**20:
        raise MemoryError("Need at least 8500 MiB available physical memory")


def geometry(root, pose, elem, expected):
    """Retain local geometry as well as component-space animation inputs."""
    center = elem["Center"]
    radius = elem["Radius"]
    require(len(center) == 3 and all(map(math.isfinite, center)) and
            math.isfinite(radius) and radius > 0, "Invalid sphere")
    # Same nested transforms and final binary32 rounding as decision_spawn_asset.
    point = spawn.transform(root, spawn.transform(pose, center))
    scale = min(a*b for a, b in zip(root["scale"], pose["scale"], strict=True))
    reference = [spawn.f32(x) for x in (*point, scale*radius)]
    require(struct.pack("<4f", *reference) == struct.pack("<4f", *expected),
            "Component-space sphere differs from decision-spawn.json")
    pivot = spawn.transform(root, pose["xyz_cm"])
    # WheelHandler left-multiplies the component-space bone rotation and
    # translates the pivot along component Z. Do not add WheelSetup offsets.
    lever = [a-b for a, b in zip(point, pivot, strict=True)]
    return dict(center_cm=center, radius_cm=radius, reference_cm=reference,
                pivot_cm=pivot, lever_cm=lever)


def extract(name, ref):
    require(name.startswith("vehicle.") and Path(name).name == name, "Invalid vehicle ID")
    raw = (spawn.FLEET / name / "vehicle.json").read_bytes()
    require(spawn.digest(raw) == ref["vehicle_json_sha256"], "Stale vehicle export")
    v = json.loads(raw)
    # FName is case-insensitive. Cooper S uses 'left' in the setup and
    # 'Left' in the mesh. Retain the mesh spelling for the binary lookup.
    setup_names = [w["BoneName"].casefold() for w in v["movement"]["WheelSetups"]]
    bones = ref["bones"]
    require(v["blueprint"] == name and len(set(bones)) == len(bones) == 4
            and setup_names == [b.casefold() for b in bones]
            and bones == [p["bone"] for p in v["wheel_positions"]],
            "WheelSetups order differs from spawn asset")
    poses = spawn.reference(v, bones)
    root = poses[ROOT_BONE]
    require(root == v["root_pose"] and root["index"] == 0, "Wrong reference root")
    mesh = v["packages"][v["skeletal_mesh"]]
    require(v["skeletal_mesh"] == ref["mesh"] and
            mesh["uexp_sha256"] == ref["mesh_export_uexp_sha256"], "Wrong mesh export")
    path = v["physics_asset"]
    pkg = spawn.Package(spawn.ASSETS, spawn.path_for(path))
    require(path == ref["physics_asset"] and all(
        pkg.result[key] == v["packages"][path][key] == ref["physics_asset_"+key]
        for key in ("uasset_sha256", "uexp_sha256")), "Wrong PhysicsAsset")
    # The array order, the export order and the Drive4W order are distinct.
    assets, bodies = [], {}
    for j, entry in enumerate(pkg.exports, 1):
        kind = pkg.obj(entry[0])
        if kind == "PhysicsAsset":
            assets.append(pkg.read(j)["SkeletalBodySetups"])
        elif kind == "SkeletalBodySetup":
            bodies[pkg.obj(j)] = (j, pkg.read(j))
    order, = assets
    require(set(order) == bodies.keys() and len(order) == 5 and
            {b["BoneName"] for _, b in bodies.values()} == {ROOT_BONE, *bones},
            "Unsupported PhysicsAsset hierarchy")
    wheels = []
    for i, (bone, idx, response, expected) in enumerate(zip(
            bones, ref["body_indices"], ref["body_responses"], ref["spheres_cm"], strict=True)):
        require(0 <= idx < len(order), "Invalid body index")
        j, body = bodies[order[idx]]
        require(body["BoneName"] == bone and body.get("CollisionReponse") == response,
                "Wrong body or collision response")
        geom = body["AggGeom"]
        require([key for key, val in geom.items() if val] == ["SphereElems"],
                "Unsupported wheel geometry")
        elem, = geom["SphereElems"]
        require(elem["CollisionEnabled"] == "ECollisionEnabled::QueryAndPhysics",
                "Unsupported element collision mode")
        wheels.append(dict(wheel=i, bone=bone, body_index=idx, body_export_index=j,
                           body_export_name=order[idx], pose=poses[bone],
                           physics_type=body.get("PhysicsType"), body_response=response,
                           collision_enabled=elem["CollisionEnabled"],
                           **geometry(root, poses[bone], elem, expected)))
    evidence = {key: ref[key] for key in ("vehicle_json_sha256", "physics_asset",
                "physics_asset_uasset_sha256", "physics_asset_uexp_sha256", "mesh",
                "mesh_export_uexp_sha256")}
    return dict(root=root, wheels=wheels, anim_class=v["vehicle_mesh"].get("AnimClass"),
                evidence=evidence)


def build():
    guard()
    raw = spawn.OUTPUT.read_bytes()
    require(spawn.digest(raw) == SPAWN_SHA, "Review updated spawn asset first")
    source = json.loads(raw)
    require(source["ue_commit"] == spawn.UE and len(source["models"]) == 33, "Fleet mismatch")
    models = {}
    for name, ref in source["models"].items():
        guard()
        models[name] = extract(name, ref)
    missing = {key: {name: [w["wheel"] for w in v["wheels"] if w[key] is None]
                     for name, v in models.items() if any(w[key] is None for w in v["wheels"])}
               for key in ("physics_type", "body_response")}
    return dict(schema=1, ue_commit=spawn.UE, spawn_sha256=SPAWN_SHA, models=models,
                missing_serialized_fields=missing, verified_spheres=sum(len(v["wheels"]) for v in models.values()),
                scope="Four-wheel reference bones only. No runtime animation, tick or hybrid state measured.",
                units="UE cm, quaternion xyzw. Pose relative to Vehicle_Base. Sphere center in wheel bone.",
                usage="Component center = pivot_cm + [0,0,jounce_cm] + WheelHandlerRotation(lever_cm). "
                      "Use reference_cm [x,y,z,r] at rest. Null means absent from the serialized body.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity([proc.cpu_affinity()[0]])
    guard()
    if args.publish and OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    result = build()
    data = (json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()
    guard()
    if args.publish:
        with OUTPUT.open("xb") as fp:
            fp.write(data)
    else:
        require(data == OUTPUT.read_bytes(), "Wheel bone asset differs from cooked input")
    print(len(result["models"]), result["verified_spheres"], spawn.digest(data),
          result["missing_serialized_fields"])


if __name__ == "__main__":
    main()
