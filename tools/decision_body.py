"""Recover the local CARLA vehicle box and UE body settings from verified cooked assets.

The vertex stream is used only for UBoundingBoxCalculator's local LOD0 bounds.
The physics shape is the separate PhysX convex stream, never the visual bounds.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import struct

import numpy as np

from ue_vehicle_source import INI, INI_SHA

ROOT = Path(__file__).resolve().parents[1]
CONTENT = ROOT / ".sources/server/WindowsNoEditor/CarlaUE4/Content/Carla"
BOX_SOURCE = ROOT / ".sources/carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Util/BoundingBoxCalculator.cpp"
BOX_SHA = "974c2f4f66775f0c914e5644e0eafe8a498b000bbc10c101c610c92bbc89e5b9"
_POSITION = re.compile(rb"\x0c\x00\x00\x00(.{4})\x0c\x00\x00\x00\1", re.S)


def digest(data):
    return hashlib.sha256(data).hexdigest()


@lru_cache(1)
def settings():
    raw = INI.read_bytes()
    if digest(raw) != INI_SHA or digest(BOX_SOURCE.read_bytes()) != BOX_SHA:
        raise ValueError("CARLA body configuration or bounding box source changed")
    keys = ("MaxAngularVelocity", "ContactOffsetMultiplier", "MinContactOffset", "MaxContactOffset")
    ini = raw.decode("utf-8-sig")
    return {k: np.float32(re.search(r"^"+k+r"=([0-9.]+)", ini, re.M).group(1)) for k in keys}


def position_bounds(data):
    # FPositionVertexBuffer serializes the vertex stride and count twice
    # (metadata, then TArray::BulkSerialize). Require the following
    # FStaticMeshVertexBuffer metadata to agree, including its vertex count.
    for head in _POSITION.finditer(data):
        n, = struct.unpack_from("<I", data, head.start()+4)
        end = head.end() + 12*n
        if not 200 <= n < 5_000_000 or end+10 > len(data):
            continue
        tex32, high_precision, uv_channels, repeated = struct.unpack_from("<BBII", data, end)
        if repeated != n or tex32 > 1 or high_precision > 1 or not 1 <= uv_channels <= 8:
            continue
        points = np.frombuffer(data, dtype="<f4", count=n*3, offset=head.end()).reshape(n, 3)
        low, high = points.min(0), points.max(0)
        if not (np.all(np.isfinite([low, high])) and np.all(high > low)):
            raise ValueError("Invalid LOD0 bounds")
        extent = (high-low)*np.float32(.5)
        location = low+extent
        cm = np.float32(.01)
        return dict(location=(location*cm).tolist(), extent=(extent*cm).tolist(),
                    rotation=[0., 0., 0.]), dict(count=n, offset=head.end())
    raise ValueError("Verified LOD0 position array missing")


def box(v):
    if v["mesh_pose"] != dict(xyz_cm=[0]*3, pyr_deg=[0]*3, scale=[1]*3):
        raise ValueError("Non-identity mesh transform")
    path = v["skeletal_mesh"]
    mesh = (CONTENT/path).with_suffix(".uexp").resolve()
    if not mesh.is_relative_to(CONTENT.resolve()):
        raise ValueError("Unexpected skeletal mesh path")
    blob = mesh.read_bytes()
    sha = digest(blob)
    if sha != v["packages"][path]["uexp_sha256"]:
        raise ValueError("Skeletal mesh digest mismatch")
    bb, source = position_bounds(blob)
    source.update(uexp_sha256=sha, mesh=path)
    return bb, source


def contact_offset(hull, cfg):
    extent = (np.asarray(hull["max_cm"], np.float32)-np.asarray(hull["min_cm"], np.float32))*.5
    if np.any(extent <= 0) or not np.all(np.isfinite(extent)):
        raise ValueError("Invalid convex geometry")
    return float(np.clip(extent.min()*cfg["ContactOffsetMultiplier"],
                         cfg["MinContactOffset"], cfg["MaxContactOffset"]))/100.


def extract(v, wheel_setup, *, bikes=False):
    cfg = settings()
    if __package__:
        from .decision_bike_source import is_bike_4w
    else:
        from decision_bike_source import is_bike_4w
    allowed = (1, 5) if bikes and is_bike_4w(v) else (1, 2)
    if len(v["convexes"]) not in allowed or not all(x["transform_baked"] for x in v["convexes"]):
        raise ValueError("Expected body-space cooked convex hulls")
    hulls = [x["chassis"] for x in v["convexes"]]
    shapes = [dict(contact_offset_m=contact_offset(h,cfg), geometry="convex",
                   hull=v["blueprint"]+"/"+h["file"], sha256=h["sha256"]) for h in hulls]
    # FBodyInstance defaults and the per-asset FBodyInstance override.
    body = v["chassis"]["DefaultInstance"]
    if body.get("bOverrideMaxAngularVelocity") or body.get("bOverrideMass"):
        raise ValueError("Unsupported per-body override")
    if body.get("InertiaTensorScale", [1.]*3) != [1.]*3 or body.get("MassScale", 1.) != 1.:
        raise ValueError("Unsupported inertia or mass scaling")
    # UWheeledVehicleMovementComponent / PxVehicleTireLoadFilterData.
    cdo = {**v["parent_movement"], **v["movement"]}
    load = [float(np.float32(cdo.get(k, value))) for k, value in (
        ("MinNormalizedTireLoad", 0.), ("MinNormalizedTireLoadFiltered", .2308),
        ("MaxNormalizedTireLoad", 3.), ("MaxNormalizedTireLoadFiltered", 3.))]
    physx = dict(com=[x/100. for x in wheel_setup["com_cm"]],
        inverse_mass_inertia=wheel_setup["inverse_mass_inertia"],
        solver_iterations=[body.get("PositionSolverIterationCount", 8),
                           body.get("VelocitySolverIterationCount", 1)],
        damping=[body.get("LinearDamping", .01), body.get("AngularDamping", 0.)],
        max_angular_rad_s=float(cfg["MaxAngularVelocity"]*np.float32(np.pi/180.)),
        antiroll=[], load_filter=load, min_slip=400.,
        substeps=[float(np.float32(cdo.get("ThresholdLongitudinalSpeed", 5.))*100),
                  cdo.get("LowForwardSpeedSubStepCount", 3), cdo.get("HighForwardSpeedSubStepCount", 1)],
        shapes=shapes)
    bb, source = box(v)
    return dict(nudge=v["COMNudge_cm"], bounding_box=bb, box_source=source, physx=physx,
                hull=shapes[0]["hull"], sha256=shapes[0]["sha256"],
                inertia_scale=cdo.get("InertiaTensorScale", [1.,1.,1.]))
