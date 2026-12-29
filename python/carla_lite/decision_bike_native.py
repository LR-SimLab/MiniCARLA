"""Opt-in scenario bicycles from the local UE Drive4W export.

The background selector and the base fleet catalog stay unchanged. A scene
that needs a scenario bicycle appends all three IDs before its first overlap.
"""
import ctypes as C
from functools import lru_cache
import hashlib
import json

import numpy as np

from . import fleet_models as fm


ROOT = fm.ROOT.parent / "decision-bikes"
BIKES = ("vehicle.bh.crossbike", "vehicle.diamondback.century", "vehicle.gazelle.omafiets")


def _prepare(name, model):
    raw = (fm.ROOT / name / "vehicle.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != model["vehicle_json_sha256"]:
        raise ValueError(f"Stale bicycle export for {name}")
    source = json.loads(raw)
    shapes = model["physx"]["shapes"]
    if (source["blueprint"] != name or source["chassis"]["BoneName"] != "Bike_Rig"
            or model["source"] != "ue426_cooked" or len(shapes) != len(source["convexes"])
            or not 1 <= len(shapes) <= 250 or len(model["physics_control"]["wheels"]) != 4
            or [w["bone"] for w in source["wheel_positions"]] !=
                ["Wheel_F_L", "Wheel_F_R", "Wheel_R_R", "Wheel_R_L"]):
        raise ValueError(f"Unsupported bicycle body for {name}")
    for shape, item in zip(shapes, source["convexes"]):
        cooked = item["chassis"]
        if (not item["transform_baked"] or shape["geometry"] != "convex"
                or shape["hull"] != name + "/" + cooked["file"] or shape["sha256"] != cooked["sha256"]
                or not np.isfinite(shape["contact_offset_m"]) or shape["contact_offset_m"] <= 0):
            raise ValueError(f"Unexpected bicycle hull for {name}")
    if any(model[k] != shapes[0][k] for k in ("hull", "sha256")):
        raise ValueError(f"Missing primary bicycle hull for {name}")
    scale = np.asarray(model["inertia_scale"], np.float32)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid vehicle inertia scale")
    extra = []
    record = fm._record(name, model, appended=extra)
    return record, tuple(extra)


@lru_cache(1)
def _pack():
    from .fleet_spawn import REVISION
    doc = json.loads((ROOT / "derived.json").read_bytes())
    if (doc["schema"] != 1 or doc["vehicle_revision"] != REVISION
            or doc["measured_sha256"] != hashlib.sha256((fm.ROOT / "runtime.json").read_bytes()).hexdigest()
            or set(doc["models"]) != set(BIKES)):
        raise ValueError("Incomplete bicycle Drive4W pack")
    cyl = doc["cylinder"]
    if cyl["file"] != "Cylinder.bin":
        raise ValueError("Unexpected cylinder filename")
    mesh = (ROOT / cyl["file"]).read_bytes()
    digest = hashlib.sha256(mesh).digest()
    if (len(mesh) != cyl["bytes"] or not mesh.startswith(b"NXS\x01MESH")
            or digest.hex() != cyl["sha256"]):
        raise ValueError("Bicycle wheel mesh hash mismatch")
    bounds = np.asarray(cyl["extent_cm"], np.float32)
    models = {name: doc["models"][name] for name in BIKES}
    bones = np.asarray([m["spheres_cm"] for m in models.values()], np.float32)
    if (bounds.shape != (3,) or not np.isfinite(bounds).all() or np.any(bounds <= 0) or
            bones.shape != (len(BIKES), 4, 4) or not np.isfinite(bones).all() or np.any(bones[:,:,3] <= 0)):
        raise ValueError("Invalid bicycle wheel geometry")
    records, extras = zip(*(_prepare(k, m) for k, m in models.items()))
    return models, records, extras, mesh, digest, bounds, bones


def models():
    """Verified bicycle models in registration order, independent of BA draws."""
    return _pack()[0]


def install(fleet):
    physics = fleet.world.physics
    if not physics._free.alive:
        raise RuntimeError("Closed scene")
    if fleet._bikes:
        return {k: fleet.model_ids[k] for k in BIKES}
    if fleet.n or getattr(fleet, "_spawn_ready", False):
        raise RuntimeError("Enable bicycles before spawn checks or fleet actors")
    try:
        append = physics.lib.px_fleet_hull_append
        bike = physics.lib.px_fleet_bike_mesh
        transaction = physics.lib.px_fleet_bike_transaction
    except AttributeError as exc:
        raise RuntimeError("Bicycles require the decision Drive4W runtime") from exc
    append.argtypes = [C.c_void_p,C.c_int,C.c_int,C.c_char_p,C.c_int,C.c_float,C.c_char_p,C.c_int]
    bike.argtypes = [C.c_void_p,C.c_int,C.c_int,C.c_char_p,C.c_int,C.c_char_p,C.c_int,C.c_void_p,C.c_int]
    transaction.argtypes = [C.c_void_p, C.c_int, C.c_int]
    append.restype = bike.restype = transaction.restype = C.c_int
    pack, records, extras, mesh, digest, bounds, _ = _pack()
    ids = fleet._ensure_models()
    if ids.keys() & pack.keys() or len(ids)+len(records) > 256:
        raise ValueError("Invalid base catalog for bicycle registration")
    first = len(ids)+1
    if transaction(physics.handle, first, 0):
        raise RuntimeError("Cannot begin bicycle registration in this scene")
    try:
        codes = fm._register(fleet, records, start=first)
        for (name, code), additional in zip(codes.items(), extras):
            for args in additional:
                rc = append(physics.handle, code, *args)
                if rc:
                    raise RuntimeError(f"Cannot attach {name} hull {args[0]} ({rc})")
            count = len(pack[name]["physx"]["shapes"])
            rc = bike(physics.handle, code, count, mesh, len(mesh), digest, 32, bounds.ctypes.data, 3)
            if rc:
                raise RuntimeError(f"Cannot register {name} wheels ({rc})")
        updated = {**ids, **codes}
        if transaction(physics.handle, first, 1):
            raise RuntimeError("Incomplete bicycle models")
    except BaseException:
        if transaction(physics.handle, first, -1):
            raise RuntimeError("Cannot roll back bicycle registration, discard this scene")
        raise
    fleet.model_ids = updated
    fleet._bikes = True
    return codes


@lru_cache(1)
def spawn_assets():
    from .fleet_spawn import assets
    data, bounds, bones, keys, order = assets()
    _, records, _, _, _, _, spheres = _pack()
    # The fixed-width base ABI takes the first two keys. The remaining
    # verified keys are passed to px_fleet_hull_append at registration.
    for _, _, body, _, extra in records:
        keys += hashlib.sha256(body).digest()
        keys += hashlib.sha256(extra[0]).digest() if extra and extra[0] else bytes(32)
    combined = np.concatenate((bones, spheres))
    combined.setflags(write=False)
    return data, bounds, combined, keys, order+BIKES


def wheels(fleet, slot):
    """Return SDK indices, xyz mesh scale, local xyz (cm), and flags."""
    p = fleet.world.physics
    if not p._free.alive:
        raise RuntimeError("Closed scene")
    fn = p.lib.px_fleet_bike_wheels
    fn.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int]
    fn.restype = C.c_int
    out = np.empty((4, 8), np.float32)
    rc = fn(p.handle, slot, out.ctypes.data, out.size)
    if rc != 4:
        raise ValueError(f"Expected four mapped bicycle wheels in slot {slot} ({rc})")
    return out
