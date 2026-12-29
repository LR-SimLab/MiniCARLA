"""Extract original CARLA walker assets offline. Bone transforms are REST poses.

Only serialized overrides are reported. An absent filter is not a blocking
filter. Neither the query capsule nor an overlap trigger is a sensor hit.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "python")]
from b2d_map_cooked import ASSETS, Extra
from b2d_traffic_anchors import check_ram
from cooked_town import i32

BLUEPRINTS = ASSETS / "Blueprints/Walkers"
CARLA = ROOT / ".sources/carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla"
PREFIX = "walker.pedestrian."


def _package(path, hashes):
    path = path.with_suffix(".uasset").resolve()
    path.relative_to(ASSETS.resolve())
    if os.name == "nt":
        check_ram()
    for src in (path, path.with_suffix(".uexp")):
        if src.stat().st_size > 64 * 1024**2:
            raise ValueError(f"Unexpected walker asset size: {src.name}")
    p = Extra(path)
    for name, digest in p.hashes.items():
        key = path.with_name(name).relative_to(ASSETS).as_posix()
        if hashes.setdefault(key, digest) != digest:
            raise ValueError(f"Source changed: {key}")
    return p


def _name(p, raw):
    i, n = struct.unpack("<ii", raw)
    if i < 0 or n < 0:
        raise ValueError("Invalid FName")
    return p.names[i] + (f"_{n-1}" if n else "")


def _props(p, raw, start=0):
    # UE puts the bool in the tag, not the zero-length value.
    result = {}
    while True:
        key, kind, pos, start = p.tag(raw, start)
        if key == "None":
            return result, start
        if key in result:
            raise ValueError(f"Duplicate field {key}")
        result[key] = bool(raw[pos-2]) if kind == "BoolProperty" else raw[pos:start]


def _array(p, raw):
    count = i32(raw, 0)
    _, kind, offset, end = p.tag(raw, 4)
    if not 0 <= count <= 4096 or kind != "StructProperty" or end != len(raw):
        raise ValueError("Unexpected serialized struct array")
    for _ in range(count):
        v, offset = _props(p, raw, offset)
        yield v
    if offset != end:
        raise ValueError("Trailing struct data")


def _filter(p, raw):
    v, _ = _props(p, raw)
    out = {k: _name(p, v[k]) for k in ("ObjectType", "CollisionEnabled", "CollisionProfileName")
           if k in v}
    if "bNotifyRigidBodyCollision" in v:
        out["bNotifyRigidBodyCollision"] = v["bNotifyRigidBodyCollision"]
    if "CollisionResponses" in v:
        r, _ = _props(p, v["CollisionResponses"])
        if "ResponseArray" in r:
            out["responses"] = {_name(p, a["Channel"]): _name(p, a["Response"])
                                for a in _array(p, r["ResponseArray"])}
    return out


def _values(v, scalar, vector):
    out = {k: struct.unpack("<f", v[k])[0] for k in scalar if k in v}
    out.update({k: list(struct.unpack("<3f", v[k])) for k in vector if k in v})
    return out


def _components(p):
    components = {}
    for j, e in p.exports.items():
        cls = p.name(e[0])
        if cls not in ("BoxComponent", "SkeletalMeshComponent", "CharacterMovementComponent",
                       "CapsuleComponent", "SCS_Node", "ComponentDelegateBinding"):
            continue
        v, _ = _props(p, p.data(j))
        if cls == "SCS_Node":
            if "ParentComponentOrVariableName" in v:
                target = p.name(i32(v["ComponentTemplate"], 0))
                components.setdefault(target, {})["parent"] = _name(p, v["ParentComponentOrVariableName"])
            continue
        if cls == "ComponentDelegateBinding":
            for entry in _array(p, v["ComponentDelegateBindings"]):
                target = _name(p, entry["ComponentPropertyName"]) + "_GEN_VARIABLE"
                components.setdefault(target, {})["event"] = _name(p, entry["DelegatePropertyName"])
            continue
        c = components.setdefault(p.name(j), {})
        c["class"] = cls
        c.update(_values(v, ("CapsuleRadius", "CapsuleHalfHeight", "MaxAcceleration",
                             "BrakingDecelerationWalking", "MaxWalkSpeed"),
                         ("RelativeLocation", "RelativeRotation", "RelativeScale3D", "BoxExtent")))
        if "AttachParent" in v:
            c["parent"] = p.name(i32(v["AttachParent"], 0))
        if "SkeletalMesh" in v:
            c["mesh"] = p.asset(i32(v["SkeletalMesh"], 0)).relative_to(ASSETS).as_posix()
        if "BodyInstance" in v:
            c["body"] = _filter(p, v["BodyInstance"])
        if "bGenerateOverlapEvents" in v:
            c["bGenerateOverlapEvents"] = v["bGenerateOverlapEvents"]
    return components


def _merge(base, child):
    return {**base, **{k: _merge(base.get(k, {}), value)
                       if isinstance(value, dict) and k != "responses" else value
                       for k, value in child.items()}}


def factory(hashes):
    p = _package(BLUEPRINTS / "WalkerFactory", hashes)
    code = p.data(p.named("GenerateDefinitions"))
    out = {}
    # EX_StringConst with four-digit id, EX_ObjectConst with imported BP class.
    for key, obj in re.findall(rb"\x1f(\d{4})\x00\x20(.{4})", code, re.S):
        ref = i32(obj, 0)
        path = p.asset(ref)
        if path.parent != BLUEPRINTS or p.name(ref) != path.name + "_C" or key in out:
            raise ValueError("Inconsistent WalkerFactory entry")
        out[key] = path
    if set(out) != {f"{n:04d}".encode() for n in range(1, 52)}:
        raise ValueError("Unexpected CARLA 0.9.15 walker catalog")
    return {PREFIX + k.decode(): path for k, path in out.items()}


def movement_orientation(asset_hashes):
    """Read inherited CDO movement flags separately from the rest-pose skeleton."""
    checked = {}
    catalog = factory(checked)
    def flags(path):
        p = _package(path, checked)
        pawn, _ = _props(p, p.data(p.named("Default__"+p.path.stem+"_C")))
        component = i32(pawn["CharacterMovement"], 0)
        if p.name(p.exports[component][0]) != "CharacterMovementComponent":
            raise ValueError("Unexpected movement component class")
        movement, _ = _props(p, p.data(component))
        out = {k: movement[k] for k in ("bOrientRotationToMovement", "bUseControllerDesiredRotation",
                                        "RotationRate") if k in movement}
        if "bUseControllerRotationYaw" in pawn:
            out["bUseControllerRotationYaw"] = pawn["bUseControllerRotationYaw"]
        return out

    base = flags(BLUEPRINTS/"BP_Walker")
    common = {"bUseControllerRotationYaw": False, "bOrientRotationToMovement": True}
    for key,path in catalog.items():
        if {**base,**flags(path)} != common:
            raise ValueError(f"Review walker rotation for {key}")
    if any(asset_hashes.get(k)!=v for k,v in checked.items()):
        raise ValueError("Walker rotation package mismatch")
    return dict(**common, models=len(catalog), verified_files=len(checked))


def _reference(p, data, start):
    # UE4.26: GUID presence flag, strip flags, FBoxSphereBounds, material array.
    if i32(data, start) != 0:
        raise ValueError("Unexpected serialized mesh GUID")
    materials = start + 4 + 2 + 28
    count = i32(data, materials)
    if not 0 <= count <= 512:
        raise ValueError("Invalid material count")
    pos = materials + 4 + count * 40
    bones = i32(data, pos)
    pos += 4
    if not 1 <= bones <= 2048 or i32(data, pos + 12*bones) != bones:
        raise ValueError("Invalid reference skeleton")
    pose = pos + 12*bones + 4
    table = pose + 40*bones
    if i32(data, table) != bones:
        raise ValueError("Invalid bone lookup count")
    result = []
    for index in range(bones):
        i = pos + index * 12
        name, parent = _name(p, data[i:i+8]), i32(data, i+8)
        q = struct.unpack_from("<10f", data, pose + 40*index)
        if (not (-1 if index == 0 else 0) <= parent < index or
                not all(map(math.isfinite, q)) or abs(math.hypot(*q[:4]) - 1) > 1e-4):
            raise ValueError(f"Invalid bone {name}")
        result.append(dict(name=name, parent=parent, quat_xyzw=q[:4], cm=q[4:7], scale=q[7:]))
    lookup = {_name(p, data[i:i+8]): i32(data, i+8)
              for i in range(table+4, table+4+12*bones, 12)}
    if len(lookup) != bones or any(lookup.get(b["name"]) != i for i, b in enumerate(result)):
        raise ValueError("Bone table mismatch")
    return result


def _physics(path, hashes):
    p = _package(path, hashes)
    bodies = []
    for j, e in p.exports.items():
        if p.name(e[0]) != "SkeletalBodySetup":
            continue
        v, _ = _props(p, p.data(j))
        agg, _ = _props(p, v["AggGeom"])
        shapes = []
        for kind, raw in agg.items():
            if kind not in ("SphylElems", "SphereElems", "BoxElems"):
                raise ValueError(f"Unsupported skeletal body element {kind}")
            for a in _array(p, raw):
                shape = _values(a, ("Radius", "Length", "X", "Y", "Z", "RestOffset"),
                                ("Center", "Rotation"))
                shape["kind"] = kind
                if "CollisionEnabled" in a:
                    shape["CollisionEnabled"] = _name(p, a["CollisionEnabled"])
                shapes.append(shape)
        body = dict(bone=_name(p, v["BoneName"]), export=j, shapes=shapes)
        if "DefaultInstance" in v:
            body["body"] = _filter(p, v["DefaultInstance"])
        if "PhysicsType" in v:
            body["PhysicsType"] = _name(p, v["PhysicsType"])
        bodies.append(body)
    if not bodies:
        raise ValueError("Empty PhysicsAsset")
    return bodies


def _mesh(path, hashes):
    p = _package(path, hashes)
    j, = [j for j, e in p.exports.items() if p.name(e[0]) == "SkeletalMesh"]
    data = p.data(j)
    v, start = p.properties(data)
    asset = p.asset(i32(v["PhysicsAsset"], 0))
    rest = _reference(p, data, start)
    del data, p
    bodies = _physics(asset, hashes)
    indices = {b["name"]: i for i, b in enumerate(rest)}
    for body in bodies:
        body["bone_index"] = indices[body["bone"]]
    return dict(physics_asset=asset.relative_to(ASSETS).as_posix(), rest_local=rest, bodies=bodies)


def _sources():
    files = {"Walker/WalkerController.h": "return4096.0f;",
             "Walker/WalkerController.cpp": "Control.Speed/GetMaximumWalkSpeed()",
             "Sensor/CollisionSensor.cpp": "NewOwner->OnActorHit.AddDynamic(",
             "Util/BoundingBoxCalculator.cpp": "GetCapsuleComponent()"}
    result = {}
    for name, marker in files.items():
        raw = (CARLA / name).read_bytes()
        if marker not in "".join(raw.decode("utf-8-sig").split()):
            raise ValueError("Check CARLA source: " + name)
        result[name] = hashlib.sha256(raw).hexdigest()
    return result


def extract(ids=None):
    hashes, meshes, walkers = {}, {}, {}
    catalog = factory(hashes)
    base = _components(_package(BLUEPRINTS / "BP_Walker", hashes))
    selected = catalog if ids is None else sorted({i if i.startswith(PREFIX) else PREFIX+i for i in ids})
    if not selected or set(selected) - catalog.keys():
        raise ValueError("Expected WalkerFactory ids, e.g. 0011 0048")
    for key in selected:
        p = _package(catalog[key], hashes)
        cls = p.named(p.path.stem + "_C")
        if p.name(p.exports[cls][1]) != "BP_Walker_C":
            raise ValueError(f"Unsupported walker inheritance: {key}")
        c = _merge(base, _components(p))
        mesh = c["CharacterMesh0"]["mesh"]
        if mesh not in meshes:
            meshes[mesh] = _mesh(ASSETS / mesh, hashes)
        walkers[key] = dict(blueprint=p.path.stem, components=c)
    return dict(schema=1, units="cm, s, UE pitch/yaw/roll degrees", dynamic_pose=False,
                filter_scope="serialized overrides only", controller_max_walk_speed_cm_s=4096.,
                source_sha256=_sources(), asset_sha256=hashes, walkers=walkers, meshes=meshes)


def compact(payload):
    """Keep the actual factory order, distinct from the client filter order."""
    expected = {PREFIX + f"{i:04d}" for i in range(1, 52)}
    if payload["schema"] != 1 or set(payload["walkers"]) != expected:
        raise ValueError("Compact export requires the complete CARLA 0.9.15 catalog")
    # The full output has sorted JSON keys. Recover Kismet order from source.
    hashes = {}
    order = list(factory(hashes))
    if any(payload["asset_sha256"][k] != v for k, v in hashes.items()):
        raise ValueError("WalkerFactory package mismatch")
    out = {k: payload[k] for k in ("schema", "units", "filter_scope", "source_sha256",
                                  "asset_sha256", "controller_max_walk_speed_cm_s")}
    out.update(factory_order=order, walkers={})
    for key in order:
        c = payload["walkers"][key]["components"]
        capsule = c["CollisionCylinder"]
        move = c["CharMoveComp"]
        out["walkers"][key] = dict(
            radius_cm=capsule["CapsuleRadius"], half_height_cm=capsule["CapsuleHalfHeight"],
            acceleration_cm_s2=move["MaxAcceleration"],
            braking_cm_s2=move["BrakingDecelerationWalking"],
            filters={name: part["body"] for name, part in c.items() if "body" in part})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ids", nargs="+", help="defaults to all 51 WalkerFactory IDs")
    ap.add_argument("--compact", action="store_true", help="small runtime catalog without bones")
    ap.add_argument("--from-full", type=Path, help="compact a prior local extraction")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if os.name == "nt":
        import psutil
        proc = psutil.Process()
        proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        proc.cpu_affinity(proc.cpu_affinity()[:1])
        check_ram()
    if a.from_full and (not a.compact or a.ids):
        ap.error("--from-full requires --compact without --ids")
    if a.from_full and a.from_full.resolve() == a.out.resolve():
        ap.error("Use a separate compact output path")
    payload = json.loads(a.from_full.read_bytes()) if a.from_full else extract(a.ids)
    if a.compact:
        payload = compact(payload)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=a.out.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        temp.write_text(json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")),
                        encoding="utf8")
        os.replace(temp, a.out)
    finally:
        temp.unlink(missing_ok=True)
    print(len(payload["walkers"]), "walkers,", len(payload.get("meshes", {})), "skeletal meshes")


if __name__ == "__main__":
    main()
