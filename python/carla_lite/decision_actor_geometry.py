"""On-demand 3D actor metadata for the observed decision frame.

World positions are CARLA metres at the actor origin. The packed observation
may already have moved its XY centre to the vehicle box. Do not apply a local
box offset to that centre a second time. A local OBB is a bounding volume,
not a replacement for the original collision meshes.
"""
import math

from . import fleet_models


def _vehicle_data():
    if not (fleet_models.ROOT / "runtime.json").is_file():
        return {}, {}, ()
    data = fleet_models.catalog()
    labels = {row["id"]: row for row in data["catalog"]["catalog"]}
    return labels, data["models"], data.get("derived_ids", ())


def _bike(name):
    from . import decision_bike_native as bikes
    if name in bikes.BIKES and (bikes.ROOT / "derived.json").is_file():
        return bikes.models().get(name)
    return None


def _number(value):
    return float(value) if value is not None and math.isfinite(value) else None


def _triple(values):
    if values is None or len(values) != 3 or any(v is None or not math.isfinite(v) for v in values):
        return None
    return [float(v) for v in values]


def _box(model, derived):
    box = model.get("bounding_box")
    if not box:
        return None
    center = _triple(box.get("location"))
    half = _triple(box.get("extent"))
    rotation = _triple(box.get("rotation"))
    if center is None or not half or min(half) <= 0 or rotation is None:
        return None
    return dict(shape="local_obb", center_m=center, half_extent_m=half,
                rotation_pyr_deg=rotation,
                source="ue426_cooked" if derived else "carla_actor_bounding_box")


def _capsule(frame, index):
    pair = frame.get("walker_capsules", {}).get(index)
    if pair is None or len(pair) != 2:
        return None
    radius, height = map(_number, pair)
    if radius is None or height is None or not 0 < radius <= height:
        return None
    return dict(shape="capsule", source="observed_walker_capsule",
                radius_m=radius, half_height_m=height)


def enrich(host, result):
    """Add current-frame facts to matching UID records and return result.

    The latched roster is authoritative even if a slot has been recycled
    during the tree tick. A legacy frame without a roster is left unchanged.
    Unknown labels, dimensions and motion components are represented by None.
    """
    from .decision_snapshot import observed_frame

    if not getattr(host, "output", None):
        return result
    frame = observed_frame(host)
    actors = frame.get("actors")
    rotations = frame.get("rotations")
    vz = frame.get("vz")
    data = None
    for slot, (kind, uid, name) in frame.get("roster", {}).items():
        info = result.get(uid)
        if info is None or info.get("slot") != slot or info.get("type_id") != name:
            continue
        geometry = None
        label = {}
        if isinstance(name, str) and name.startswith("vehicle."):
            if data is None:
                data = _vehicle_data()
            labels, models, derived = data
            label = labels.get(name, {})
            model = models.get(name)
            if model is not None:
                geometry = _box(model, name in derived)
            elif label.get("base_type") == "bicycle":
                model = _bike(name)
                if model is not None:
                    geometry = _box(model, True)
        elif (kind == 2 and isinstance(name, str) and name.startswith("walker.pedestrian.")
              and slot >= host.background_slots):
            geometry = _capsule(frame, slot - host.background_slots)

        row = actors[slot] if actors is not None else None
        pitch, roll = rotations[slot] if rotations is not None else (None, None)
        info.update(base_type=label.get("base_type") or None,
                    special_type=label.get("special_type") or None,
                    actor_origin_m=_triple(row[:3]) if row is not None else None,
                    yaw_rad=_number(row[3]) if row is not None else None,
                    pitch_rad=_number(pitch), roll_rad=_number(roll),
                    vz_mps=_number(vz[slot]) if vz is not None else None,
                    geometry=geometry)
    return result
