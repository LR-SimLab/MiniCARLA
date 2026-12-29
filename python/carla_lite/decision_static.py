"""Offline triangle extraction for the route-local CARLA environment overlays.

Use at map preparation, never in the step loop. Each shape keeps its simulation
and query flags and original asset/actor identifiers. No engine or renderer is
started. The existing cooked reader only deserializes PhysX streams.
"""
from collections import OrderedDict
from functools import lru_cache
import hashlib
import json
import os
import re
import struct
import subprocess
from threading import Lock

import numpy as np

from .b2d_map_assets import PROJECT, ROOT
from .b2d_speed_limits import _axes

_READER = PROJECT / "build-cooked/cooked.exe"
_SDK = PROJECT / ".sources/server/WindowsNoEditor/Engine/Binaries/ThirdParty/PhysX3/Win64/VS2015"
_MESHES = OrderedDict()
_LOCK = Lock()
_TAGGER = PROJECT / ".sources/carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Game/Tagger.cpp"
SURFACE_LAYERS = ("road_extensions","border_roads","gutters","terrain")
# Outward-facing pairs of triangles for x-, x+, y-, y+, z-, z+.
_BOX = np.array([[-1,-1,-1], [1,-1,-1], [1,1,-1], [-1,1,-1],
                 [-1,-1,1], [1,-1,1], [1,1,1], [-1,1,1]], dtype=np.float64)
_BOX_FACES = np.array([[0,4,7],[0,7,3],[1,2,6],[1,6,5],
                       [0,1,5],[0,5,4],[3,7,6],[3,6,2],
                       [0,3,2],[0,2,1],[4,5,6],[4,6,7]], dtype=np.int32)
_BOX_FACES.setflags(write=False)


def _deserialize(streams):
    """The binary protocol of core/probe/cooked.cpp, shared with tools/cooked_geometry.py."""
    request = b"".join(struct.pack("<I", len(raw)) + raw for raw in streams.values())
    proc = subprocess.run([str(_READER)], input=request, cwd=_SDK, capture_output=True,
                          env=dict(os.environ, PATH=str(_SDK) + os.pathsep + os.environ.get("PATH","")),
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=30)
    if proc.returncode:
        raise RuntimeError(f"PhysX reader exited with status {proc.returncode}")
    data, offset, result = proc.stdout, 0, {}
    for key, raw in streams.items():
        used, nv, nf = struct.unpack_from("<III", data, offset)
        offset += 12
        if used != len(raw) or not 0 < nv <= used // 12 or not 0 < nf <= used:
            raise ValueError("Unexpected PhysX geometry sizes")
        vertices = np.frombuffer(data, "<f4", 3*nv, offset).reshape(nv, 3)
        offset += 12*nv
        faces = np.frombuffer(data, "<i4", 3*nf, offset).reshape(nf, 3)
        offset += 20*nf  # three indices, remap and material per triangle
        if raw.startswith(b"NXS\x01CVXM"):
            offset += 52  # volume, centre of mass and inertia
        if not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= nv:
            raise ValueError("Invalid PhysX vertices or indices")
        # Do not retain the whole reader response (including other towns'
        # streams, remap tables and materials) through a single cached slice.
        vertices, faces = vertices.copy(), faces.copy()
        vertices.setflags(write=False)
        faces.setflags(write=False)
        result[key] = vertices, faces
    if offset != len(data):
        raise ValueError("Unexpected PhysX reader output length")
    return result


def _load_meshes(shapes, layer="overlays"):
    """One reader call for uncached meshes in a route. The cache owns local geometry only."""
    result, streams, keys = {}, {}, {}
    with _LOCK:
        for shape in shapes:
            kind, sha = shape["kind"], shape["sha256"]
            if kind not in ("MESH", "CVXM"):
                if kind in ("BOX", "CAPSULE") and sha is not None:
                    raise ValueError("Unexpected stream for primitive")
                continue
            if not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{64}", sha):
                raise ValueError("Invalid PhysX stream digest")
            if sha in keys:
                if keys[sha][0] != kind:
                    raise ValueError("Inconsistent stream type")
                continue
            path = ROOT / layer / "streams" / (sha + ".bin")
            try:
                stat = path.stat()
            except FileNotFoundError:
                result[sha] = "missing_stream"
                continue
            key = keys[sha] = (kind, path, stat.st_size, stat.st_mtime_ns)
            if key in _MESHES:
                _MESHES.move_to_end(key)
                result[sha] = _MESHES[key]
                continue
            raw = path.read_bytes()
            if not raw.startswith(b"NXS\x01" + kind.encode()) or hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError(f"Incorrect native stream {sha}")
            streams[sha] = raw
        if streams:
            try:
                decoded = _deserialize(streams)
            except (FileNotFoundError, NotADirectoryError):
                result.update(dict.fromkeys(streams, "missing_physx_reader"))
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                result.update(dict.fromkeys(streams, f"physx_reader_failed: {exc}"))
            else:
                result.update(decoded)
                for sha, mesh in decoded.items():
                    _MESHES[keys[sha]] = mesh
                used = sum(a.nbytes+b.nbytes for a,b in _MESHES.values())
                while len(_MESHES) > 384 or used > 160*1024**2:
                    _, (a,b) = _MESHES.popitem(last=False)
                    used -= a.nbytes + b.nbytes
    return result


def _capsule(radius, half_length, n=64):
    """Inscribed mesh along PhysX local X. The native radius and half-length remain exact."""
    # Sample the two hemispheres including both cylinder endpoints.
    a = np.arange(n//4) * (2*np.pi/n)
    x = half_length + radius*np.sin(a)
    r = radius*np.cos(a)
    x, r = np.r_[-x[::-1], x], np.r_[r[::-1], r]
    if half_length == 0:
        x, r = np.delete(x, n//4), np.delete(r, n//4)
    phi = np.arange(n) * (2*np.pi/n)
    rings = np.stack((np.broadcast_to(x[:,None], (len(x), n)),
                      np.outer(r, np.cos(phi)), np.outer(r, np.sin(phi))), axis=2)
    end = half_length + radius
    vertices = np.vstack(([-end,0,0], rings.reshape(-1,3), [end,0,0]))
    ids = np.arange(1, len(vertices)-1, dtype=np.int32).reshape(-1,n)
    nxt = np.roll(ids, -1, axis=1)
    faces = np.vstack((np.stack((np.zeros_like(ids[0]), nxt[0], ids[0]), axis=1),
                       np.stack((ids[:-1], nxt[:-1], nxt[1:]), axis=2).reshape(-1,3),
                       np.stack((ids[:-1], nxt[1:], ids[1:]), axis=2).reshape(-1,3),
                       np.stack((ids[-1], nxt[-1], np.full_like(ids[0],len(vertices)-1)), axis=1)))
    # The nearest sampled normal is within pi/n in both latitude and longitude.
    return vertices, faces, float(radius*np.sin(np.pi/n)**2 / 100.)


def _manifest(route_assets, layer="overlays"):
    rid = str(route_assets.id)
    if not re.fullmatch("[0-9]+", rid):
        raise ValueError("Expected decimal route ID")
    if layer not in ("overlays", *SURFACE_LAYERS):
        raise ValueError("Invalid static geometry layer")
    overlay = ROOT / layer / (rid + ".json")
    if not overlay.exists():
        return []
    doc = json.loads(overlay.read_bytes())
    base = (ROOT / "cooked" / rid / "manifest.json").read_bytes()
    if (doc["schema"] != 1 or doc["id"] != rid or doc["town"] != route_assets.town or
            doc["base_manifest_sha256"] != hashlib.sha256(base).hexdigest()):
        raise ValueError("Static overlay does not match the route's cooked road")
    if hasattr(route_assets, "summary") and hasattr(route_assets, "route"):
        record = json.loads(base)["b2d"]
        if (record["xodr_sha256"] != route_assets.summary["xodr_sha256"] or
                record["route_sha256"] != hashlib.sha256(route_assets.route.tobytes()).hexdigest()):
            raise ValueError("Wrong route or XODR version for static overlay")
    return doc["shapes"]


def preload(routes):
    """Optionally decode shared geometry for many routes in a single SDK process.

    Accepts an iterable of route assets. Returns any unavailable streams by SHA.
    """
    meshes = _load_meshes(s for route in routes for s in _manifest(route))
    return {sha: value for sha, value in meshes.items() if isinstance(value, str)}


def geometry(route_assets):
    """Yield (shape, world XYZ metres [V,3], local int32 triangle indices [F,3]).

    No overlay yields no records, which indicates unknown coverage. Unavailable
    streams yield empty arrays with geometry_error. Identity failures raise.
    Capsules carry the analytical dimensions and a tessellation_error_m upper
    bound for the inscribed triangle representation. To select physical
    obstacles use shape['simulation'], not query-only suspension surfaces.
    """
    yield from _world_shapes(route_assets, "overlays")


def _world_shapes(route_assets, layer, select=None):
    shapes = _manifest(route_assets, layer)
    selected = []
    for i, shape in enumerate(shapes):
        if shape["index"] != i or not (shape["simulation"] or shape["query"]):
            raise ValueError("Invalid static shape role or index")
        if select is None or select(shape):
            selected.append(shape)
    meshes = _load_meshes(selected, layer)
    for shape in selected:
        # Use the same single-precision input values as fleet.py::_attach.
        pose = np.asarray(shape["pose_cm"], np.float32).astype(float)
        scale = np.asarray(shape["scale"], np.float32)
        if (pose.shape != (6,) or scale.shape != (3,) or not np.isfinite(pose).all()
                or not np.isfinite(scale).all() or scale.min() <= 0):
            raise ValueError("Invalid overlay transform")
        kind = shape["kind"]
        if kind in ("CVXM", "MESH"):
            mesh = meshes[shape["sha256"]]
            if isinstance(mesh, str):
                yield dict(shape, geometry_error=mesh), np.empty((0,3)), np.empty((0,3), np.int32)
                continue
            local, faces = mesh
            local = local * scale  # PxMeshScale with identity scale rotation
        elif kind in ("BOX", "CAPSULE"):
            # UE exports already scaled half extents for these geometries.
            size = np.asarray(shape["extent_cm"], np.float32).astype(float)
            if size.shape != (3,) or not np.isfinite(size).all() or size.min() < 0:
                raise ValueError("Invalid overlay dimensions")
            if kind == "BOX":
                if size.min() == 0:
                    raise ValueError("Degenerate box")
                local, faces = _BOX * size, _BOX_FACES
            else:
                if size[0] == 0 or size[2] != 0:
                    raise ValueError("Invalid capsule")
                local, faces, error = _capsule(size[0], size[1])
                shape["tessellation_error_m"] = error
        else:
            yield dict(shape, geometry_error="unknown_shape"), np.empty((0,3)), np.empty((0,3), np.int32)
            continue
        pitch, yaw, roll = np.deg2rad(pose[3:])
        xyz = (local @ _axes(yaw, pitch, roll) + pose[:3]) / 100.
        yield shape, xyz, faces


@lru_cache(maxsize=1)
def _folder_labels():
    """Use the original ATagger mapping. Physical roles are not semantic labels."""
    src = _TAGGER.read_text(encoding="utf-8-sig")
    labels = dict(re.findall(r'String\s*==\s*"(\w+)"\)\s*return\s+crp::CityObjectLabel::(\w+);',src))
    if not {"SideWalk","RoadLine","Pole","Terrain","Road"} <= labels.keys():
        raise ValueError("Unknown CARLA folder tagging rules")
    return labels


def surface_class(shape):
    parts = shape["asset"].split("/")
    label = _folder_labels().get(parts[1]) if len(parts)>2 and parts[0]=="Static" else None
    if label == "Sidewalks":
        return "curb" if "_curb" in shape.get("actor","").lower() else "sidewalk"
    return {"RoadLines":"marking", "Poles":"pole"}.get(label)


def surface_geometry(route_assets):
    """Yield (source, class, original shape, world vertices in metres, faces).

    Keep the original road/lane semantics from LibCarla. Ground below the road
    and the asphalt collision envelope alone carry no driving permission.
    """
    rid = str(route_assets.id)
    if not re.fullmatch("[0-9]+",rid):
        raise ValueError("Expected decimal route ID")
    folder = ROOT/"cooked"/rid
    if (folder/"manifest.json").is_file():
        doc = json.loads((folder/"manifest.json").read_bytes())
        record = doc["b2d"]
        if (record["xodr_sha256"] != route_assets.summary["xodr_sha256"] or
                record["route_sha256"] != hashlib.sha256(route_assets.route.tobytes()).hexdigest()):
            raise ValueError("Wrong route or XODR version for surface")
        with (folder/"scene.npz").open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != doc["files"]["scene.npz"]:
                raise ValueError("Incorrect cooked surface scene")
            f.seek(0)
            with np.load(f,allow_pickle=False) as scene:
                verts = faces = None
                for shape in doc["mesh"]:
                    name = surface_class(shape)
                    if not name:
                        continue
                    if verts is None:
                        verts,faces = scene["vertices"],scene["triangles"]
                    first,n = shape["first_face"],shape["triangles"]
                    if first<0 or n<=0 or first+n>len(faces):
                        raise ValueError("Incorrect cooked mesh range")
                    yield "base",name,shape,verts,faces[first:first+n]
                for i,shape in enumerate(doc["hulls"]):
                    name = surface_class(shape)
                    if name:
                        yield "base",name,shape,scene[f"hull_{i}"],scene[f"hull_faces_{i}"]
                for shape in doc["boxes"]:
                    name = surface_class(shape)
                    if name:
                        x,y,z,yaw,u,v,w = shape["box"]
                        yield "base",name,shape,(_BOX*[u,v,w])@_axes(yaw)+[x,y,z],_BOX_FACES
                for queries in doc["suspension_queries"]:
                    verts,faces = scene["query_vertices"],scene["query_triangles"]
                    if queries["file"]!="scene.npz" or queries["faces"]!=len(faces):
                        raise ValueError("Incorrect suspension scene")
                    for shape in queries["instances"]:
                        name = surface_class(shape)
                        if not name:continue
                        first,n = shape["first_face"],shape["triangles"]
                        if first<0 or n<=0 or first+n>len(faces):
                            raise ValueError("Incorrect suspension face range")
                        yield "suspension",name,dict(shape,simulation=False,query=True),verts,faces[first:first+n]
    for layer in SURFACE_LAYERS:
        for shape,verts,faces in _world_shapes(route_assets, layer, surface_class):
            if "geometry_error" in shape:
                raise ValueError(f"{layer}/{rid} {shape['asset']}: {shape['geometry_error']}")
            yield layer,surface_class(shape),shape,verts,faces
