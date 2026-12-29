"""Read-only LibCarla lane caches. All Python work here is outside the step loop."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from itertools import product
import json
import os
from pathlib import Path

import numpy as np

FIELDS = ("x", "y", "z", "yaw", "width", "speed_limit", "left_width", "right_width", "pitch")
VERSION = 1
ROOT = Path(__file__).resolve().parents[2] / "data" / "maps"


def make_tiles(points, tile_size):
    """CSR tile index. Keep geometry in travel order and indirection in cell order."""
    cells = np.floor(points[:, :3] / tile_size).astype(np.int32)
    order = np.lexsort(cells.T[::-1]).astype(np.int32)
    keys = cells[order]
    offsets = np.flatnonzero(np.r_[True, np.any(keys[1:] != keys[:-1], axis=1), True])
    return np.column_stack((keys[offsets[:-1]], offsets[:-1], offsets[1:])), order


class MapCache:
    def __init__(self, path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "map.json").read_text(encoding="utf8"))
        if self.meta.get("schema") != VERSION or self.meta["fields"] != list(FIELDS):
            raise ValueError(f"Unsupported map layout: {path}")
        for name in ("points", "sections", "edges", "attrs", "markings", "bounds", "tiles",
                     "indices", "crosswalks", "signals"):
            mapped = np.load(self.path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            # Retain the mapping as the immutable base for lane queries.
            setattr(self, name, np.asarray(mapped))
        self.tile_size = np.array(self.meta["tile_size"])
        self._cells = {tuple(k[:3]): slice(*k[3:]) for k in self.tiles}
        self._out = defaultdict(list)
        for start, end in self.edges:
            self._out[int(start)].append(int(end))

    def nearby(self, xyz, radius=32., z_tol=2.):
        """Indices of lane samples in a horizontal disk with a hard vertical gate."""
        p = np.asarray(xyz, dtype=np.float64)
        margin = np.array([radius, radius, z_tol])
        if p.shape != (3,) or not np.isfinite(p).all() or not np.isfinite(margin).all() or (margin < 0).any():
            raise ValueError("Expected finite XYZ, nonnegative radius and z_tol")
        lo, hi = np.floor((p + np.array([-margin, margin])) / self.tile_size).astype(np.int64)
        cells = product(*(range(a, b+1) for a, b in zip(lo, hi)))
        parts = [self.indices[self._cells[key]] for key in cells if key in self._cells]
        if not parts:
            return np.empty(0, np.int32)
        ids = np.concatenate(parts)
        d = self.points[ids, :3] - p
        return ids[(np.square(d[:, :2]).sum(1) <= radius**2) & (abs(d[:, 2]) <= z_tol)]

    def nearest(self, xyz, radius=8., z_tol=2., yaw=None):
        ids = self.nearby(xyz, radius, z_tol)
        if yaw is not None:
            ids = ids[np.cos(self.points[ids, 3] - yaw) > 0]
        if not ids.size:
            raise LookupError("No matching lane at the requested height and direction")
        return int(ids[np.square(self.points[ids, :3] - xyz).sum(1).argmin()])

    def route(self, route_id=0, length=512.):
        """Start at the nth longest non-junction lane. Follow the straightest valid successors."""
        starts = np.where(self.sections[:, 3] == -1)[0]
        if not starts.size:
            starts = np.arange(len(self.sections))
        starts = starts[np.argsort(self.sections[starts, 4] - self.sections[starts, 5], kind="stable")]
        if route_id < 0 or route_id >= starts.size or not np.isfinite(length) or length <= 0:
            raise ValueError(f"Require route_id in [0,{len(starts)}) and positive finite length")
        cur = int(starts[route_id])
        parts, seen, total = [], set(), 0.
        while cur not in seen and total < length:
            seen.add(cur)
            begin, end = self.sections[cur, 4:6]
            chunk = self.points[begin:end]
            parts.append(chunk)
            total += np.linalg.norm(np.diff(chunk[:, :3], axis=0), axis=1).sum()
            nxt = [i for i in self._out[cur] if i not in seen and
                   np.linalg.norm(chunk[-1, :3]-self.points[self.sections[i,4], :3])
                   <= 2*self.meta["step"]+0.5]
            if not nxt:
                break
            cur = max(nxt, key=lambda i: np.cos(chunk[-1, 3]-self.points[self.sections[i,4], 3]))
        return resample(np.concatenate(parts), length=length)


def resample(route, step=1., length=np.inf):
    """Interpolate a lane or planner trace onto the environment's metre grid."""
    if not (0 < step < np.inf and length > 0):
        raise ValueError("Positive finite step and positive length required")
    route = np.asarray(route, dtype=np.float32)
    if route.ndim != 2 or route.shape[1] != len(FIELDS) or len(route) < 2 or not np.isfinite(route).all():
        raise ValueError("Expected finite [P>=2,9] route")
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route[:, :3], axis=0), axis=1), dtype=np.float64)]
    keep = np.r_[True, np.diff(distance) > 1e-4]
    distance, route = distance[keep], route[keep]
    if len(route) < 2:
        raise ValueError("Degenerate route. Select another route_id.")
    samples = np.arange(0, min(length, distance[-1]), step)
    samples = np.append(samples, min(length, distance[-1]))
    if len(samples) > 2 and samples[-1] - samples[-2] < .1 * step:
        samples = np.delete(samples, -2)
    # Interpolate only continuous geometry. Speed limits and adjacent lane presence are discrete.
    out = route[np.searchsorted(distance, samples, side="right")-1]
    for field in (0, 1, 2, 3, 4, 8):
        values = route[:, field]
        if field == 3:
            values = np.unwrap(values.astype(np.float64))
        out[:, field] = np.interp(samples, distance, values)
    out[:, 3] = np.arctan2(np.sin(out[:, 3]), np.cos(out[:, 3]))
    return out


@lru_cache(maxsize=16)
def _open(path):
    return MapCache(path)


def load_map(town):
    path = Path(town)
    if not path.exists() and path.name == str(town):
        path = Path(os.getenv("CARLA_LITE_MAPS", ROOT)) / path
    if not (path / "map.json").is_file():
        raise FileNotFoundError(f"Build {path} using tools/build_map.py first")
    return _open(path.resolve())


def load_route(town, route_id=0):
    return load_map(town).route(route_id)


def load_bench2drive(route_id, *, xml=None, cache_dir=None, approximate=False):
    """Read a local GRP route and project XML trigger points to its 3D metre grid.

    Returns (make_env kwargs, audit info). Without explicit opt-in no events run.
    """
    from .scenarios import approximate_xml, routes_from_xml
    import hashlib

    route_id = str(route_id)
    if not route_id.isdecimal():
        raise ValueError("Expected a decimal Bench2Drive route ID")
    if xml is None:
        xml = ROOT.parents[1]/".sources/Bench2Drive/leaderboard/data/bench2drive220.xml"
    if cache_dir is None:
        cache_dir = Path(os.getenv("CARLA_LITE_MAPS", ROOT)) / "bench2drive"
    path = Path(cache_dir) / (route_id+".npz")
    with np.load(path, allow_pickle=False) as data:
        if hashlib.sha256(Path(xml).read_bytes()).hexdigest() != str(data["xml_sha256"]):
            raise ValueError("Route XML changed. Rebuild via tools/map_bench2drive.py")
        town = str(data["town"])
        if load_map(town).meta["xodr_sha256"] != str(data["xodr_sha256"]):
            raise ValueError("Map and route cache come from different XODRs")
        route, commands = data["route"], data["command"]
    record = next((rec for rec in routes_from_xml(xml) if rec["id"]==route_id),None)
    if record is None or record["town"] != town:
        raise ValueError("Route ID and XML town mismatch")
    xyz = route[:,:3].astype(np.float64)
    delta = np.diff(xyz,axis=0)
    norm2 = np.square(delta).sum(axis=1)
    for event in record["events"]:
        trigger = np.array([float(event["params"]["trigger_point"][axis]) for axis in "xyz"])
        alpha = np.clip(((trigger-xyz[:-1])*delta).sum(1)/np.maximum(norm2,1e-12),0,1)
        dist = np.linalg.norm(xyz[:-1]+delta*alpha[:,None]-trigger,axis=1)
        i = int(dist.argmin())
        event.update(xml_polyline_s=event["trigger_s"],trigger_s=float(i+alpha[i]),
                     projection_error_m=float(dist[i]))
    options = dict(town=town,route=route)
    info = dict(id=route_id, events=record["events"], commands=commands, approximate=bool(approximate))
    if approximate:
        options["scenario"],info["unused_parameters"] = approximate_xml(record,as_specs=True)
    return options,info
