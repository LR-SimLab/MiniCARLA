"""Offline spawn-overlap geometry for the source-backed four-wheel fleet.

This reads cooked body setups and the original 40-byte mesh reference poses.
It never constructs a PhysX scene. Wheel bone bodies and Vehicle SDK shapes
are distinct. Ignore-all filters affect scene targets, not the shapes iterated
by FBodyInstance::OverlapMulti on the querying component.
"""
from ctypes import Structure, byref, c_uint32, c_uint64, sizeof, windll
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess

if __package__:
    from .decision_vehicle_filters import ASSETS, Package, ROOT, require
else:
    from decision_vehicle_filters import ASSETS, Package, ROOT, require


FLEET = ROOT / "data/fleet-vehicles"
OUTPUT = ROOT / "data/decision-spawn.json"
REPO = ROOT / ".sources/ue4-carla-physics"
UE = "e9d9e60c85f643e10eeb03f42f61554d18dcb30f"
WHEEL = Path("Blueprints/Vehicles/Wheel_Shape")
STREAM = "995646ad4a9498f778c4acfa6e92fff3395eb274378592cc696ddccc33ba7d94"


class MemoryStatus(Structure):
    _fields_ = [("length", c_uint32), ("load", c_uint32), ("total", c_uint64),
                ("available", c_uint64), ("remaining", c_uint64 * 5)]


def guard():
    status = MemoryStatus()
    status.length = sizeof(status)
    if not windll.kernel32.GlobalMemoryStatusEx(byref(status)) or status.available < 7 * 2**30:
        raise MemoryError("Need at least 7 GiB available physical memory")


def digest(data):
    return sha256(data).hexdigest()


def code_sources():
    private = "Engine/Source/Runtime/Engine/Private/"
    code = [private + path for path in (
        "LevelActor.cpp", "SkeletalMeshComponentPhysics.cpp", "PhysicsEngine/BodyInstance.cpp",
        "PhysicsEngine/BodySetup.cpp")]
    code.extend((
        "Engine/Plugins/Runtime/PhysXVehicles/Source/PhysXVehicles/Private/WheeledVehicleMovementComponent.cpp",
        "Engine/Plugins/Runtime/PhysXVehicles/Source/PhysXVehicles/Private/VehicleWheel.cpp",
        "Engine/Source/ThirdParty/PhysX3/PhysX_3.4/Source/PhysXVehicle/src/PxVehicleWheels.cpp",
    ))
    sources = {}
    for path in code:
        guard()
        raw = subprocess.check_output(["git", "-C", str(REPO), "show", UE + ":" + path],
                                      env=dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="none"))
        sources[path] = digest(raw)
    return sources


def wheel_shape():
    package = Package(ASSETS, WHEEL)
    setup, mesh = package.read(1), package.read(3)
    require(len(setup["AggGeom"]["ConvexElems"]) == 1, "Expected UE convex wheel branch")
    ref = json.loads((ROOT / "data/cooked-mkz-town01/manifest.json").read_bytes())["wheel"]
    off, size = ref["offset"], ref["length"]
    body = package.result["exports"][package.obj(1)]
    require(ref["asset"] == WHEEL.with_suffix(".uexp").as_posix() and ref["kind"] == "CVXM"
            and body["tagged_end"] <= off < off + size <= body["end"], "Wheel stream provenance")
    data = package.e[off:off+size]
    require(data.startswith(b"NXS\x01CVXM") and digest(data) == ref["sha256"] == STREAM
            and package.e.find(b"NXS\x01CVXM") == off, "Expected the first unmirrored CVXM")
    extent = mesh["ExtendedBounds"]["BoxExtent"]
    require(len(extent) == 3 and all(math.isfinite(x) and x > 0 for x in extent), "Wheel bounds")
    return dict(asset=ref["asset"], offset=off, length=size, sha256=STREAM, box_extent_cm=extent,
                uasset_sha256=package.result["uasset_sha256"], uexp_sha256=package.result["uexp_sha256"])


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def path_for(asset):
    name = Path(asset)
    require(not name.anchor and ".." not in name.parts and not name.suffix, "Invalid cooked package")
    (ASSETS / name).resolve().relative_to(ASSETS.resolve())
    return name


def reference(v, bones):
    """Validate mesh pose bytes via random access. Avoid reading entire skeletal meshes."""
    rec = v["packages"][v["skeletal_mesh"]]
    path = ASSETS / path_for(v["skeletal_mesh"])
    require(rec["path"] == v["skeletal_mesh"] and v["mesh_pose"] == dict(
        xyz_cm=[0, 0, 0], pyr_deg=[0, 0, 0], scale=[1, 1, 1]), "Nonidentity mesh attachment")
    poses = {}
    with path.with_suffix(".uexp").open("rb") as fp:
        for bone in ["Vehicle_Base", *bones]:
            row = rec["bones"][bone]
            require(row["parent"] == (-1 if bone == "Vehicle_Base" else 0), "Unexpected hierarchy")
            fp.seek(row["pose_offset"])
            data = fp.read(40)
            require(struct.unpack("<10f", data) == tuple(row["xyzw"] + row["xyz_cm"] + row["scale"]),
                    "Mesh pose differs from the fleet export")
            require(abs(sum(x*x for x in row["xyzw"]) - 1) < 1.e-5 and min(row["scale"]) > 0,
                    "Invalid reference transform")
            poses[bone] = row
    return poses


def transform(pose, point):
    # FTransform::TransformPosition, using xyzw and positive component scales.
    x, y, z = [a*b for a, b in zip(pose["scale"], point, strict=True)]
    a, b, c, w = pose["xyzw"]
    u, v, t = 2*(b*z-c*y), 2*(c*x-a*z), 2*(a*y-b*x)
    p = (x+w*u+b*t-c*v, y+w*v+c*u-a*t, z+w*t+a*v-b*u)
    return [x+y for x, y in zip(p, pose["xyz_cm"], strict=True)]


def extract(name, model, extent, measured):
    require(name.startswith("vehicle.") and Path(name).name == name, "Bad blueprint")
    raw = (FLEET / name / "vehicle.json").read_bytes()
    v = json.loads(raw)
    require(v["blueprint"] == name and digest(raw) == model.get("vehicle_json_sha256", digest(raw)),
            "Fleet vehicle identity")
    bones = [row["bone"] for row in v["wheel_positions"]]
    require(len(bones) == len(set(bones)) == 4, "Expected four distinct wheel bones")
    poses = reference(v, bones)
    path = v["physics_asset"]
    pkg = Package(ASSETS, path_for(path))
    rec = v["packages"][path]
    require(all(rec[k] == pkg.result[k] for k in ("path", "uasset_sha256", "uexp_sha256")),
            "PhysicsAsset digest mismatch")
    assets, bodies = [], {}
    for i, entry in enumerate(pkg.exports, 1):
        if pkg.obj(entry[0]) == "PhysicsAsset":
            assets.append(pkg.read(i)["SkeletalBodySetups"])
        elif pkg.obj(entry[0]) == "SkeletalBodySetup":
            bodies[pkg.obj(i)] = pkg.read(i)
    order, = assets
    index = {bodies[key]["BoneName"]: i for i, key in enumerate(order)}
    require(len(index) == len(order) == len(bodies) and set(order) == bodies.keys()
            and index.keys() == {"Vehicle_Base", *bones}, "Unexpected extra or missing skeletal body")
    physics = model["physx"]
    if measured:
        require(len(physics["shapes"]) == 5, "Measured wheel shape count")
    spheres, responses = [], []
    for i, (bone, cdo, wheel) in enumerate(zip(bones, v["wheel_defaults"], physics["wheels"], strict=True)):
        require(cdo["CollisionMesh"] == "Wheel_Shape" and not cdo.get("bDontCreateShape")
                and cdo.get("bAutoAdjustCollisionSize", True), "Unsupported wheel mesh")
        body = bodies[order[index[bone]]]
        geom = body["AggGeom"]
        require([key for key, value in geom.items() if value] == ["SphereElems"], "Unexpected bone shape")
        elem, = geom["SphereElems"]
        require(elem["CollisionEnabled"] == "ECollisionEnabled::QueryAndPhysics", "Sphere flags")
        root, pose = poses["Vehicle_Base"], poses[bone]
        # FKSphereElem::GetFinalScaled uses the smallest absolute axis.
        scale = min(a*b for a, b in zip(root["scale"], pose["scale"], strict=True))
        centre = transform(root, transform(pose, elem["Center"]))
        spheres.append([f32(x) for x in (*centre, scale*elem["Radius"])])
        require(spheres[-1][3] > 0 and all(map(math.isfinite, spheres[-1])), "Invalid sphere")
        responses.append(body.get("CollisionReponse"))  # UE serialized spelling
        if measured:
            radius, width = wheel["wheel"][:2]
            shape = physics["shapes"][i+1]
            require(shape["geometry"] == "convex" and shape["flags"] == 11
                    and shape["simulation_filter"] == [0]*4 and shape["query_filter"] == wheel["filter"]
                    and shape["mesh_scale"] == [f32(x/y) for x, y in zip((radius, width, radius), extent)],
                    "Mismatch with measured wheel geometry or filter")
    return dict(spheres_cm=spheres, bones=bones, body_indices=[index[b] for b in bones],
                body_responses=responses, other_bodies=[], vehicle_json_sha256=digest(raw),
                physics_asset=path, physics_asset_uexp_sha256=rec["uexp_sha256"],
                physics_asset_uasset_sha256=rec["uasset_sha256"], mesh=v["skeletal_mesh"],
                mesh_export_uexp_sha256=v["packages"][v["skeletal_mesh"]]["uexp_sha256"])


def build():
    guard()
    wheel = wheel_shape()
    sources = code_sources()
    models = {}
    for file, count in (("runtime.json", 12), ("derived.json", 21)):
        raw = (FLEET / file).read_bytes()
        sources[file] = digest(raw)
        rows = json.loads(raw)["models"]
        require(len(rows) == count and not (models.keys() & rows.keys()), "Unexpected model list")
        for name, row in rows.items():
            guard()
            models[name] = extract(name, row, wheel["box_extent_cm"], file == "runtime.json")
    return dict(schema=1, ue_commit=UE, sources=sources, wheel_shape=wheel, models=models,
                scope="Reference-pose wheel bone spheres in component cm [x,y,z,r]. "
                      "p.RagdollPhysics default 1. No animation or world spawn outcomes measured. "
                      "Mesh SHA is from the fleet export; original pose bytes independently checked.")


if __name__ == "__main__":
    import psutil
    process = psutil.Process()
    process.nice(psutil.IDLE_PRIORITY_CLASS)
    process.cpu_affinity(process.cpu_affinity()[:1])
    doc = build()
    encoded = json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    guard()
    OUTPUT.write_bytes(encoded)
    require(json.loads(OUTPUT.read_bytes()) == doc, "Spawn manifest verification failed")
    print(len(doc["models"]), "models", len(encoded), "bytes", digest(encoded))
