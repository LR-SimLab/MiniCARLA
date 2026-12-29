"""On-demand CARLA 0.9.15 GlobalRoutePlanner over the offline LibCarla map.

Keep a GlobalRoutePlanner(town, sampling_resolution=2.) for the lifetime of
the consumer. trace_route accepts world XYZ metres or Location-like objects
and returns a fresh list of (road_sdk.Waypoint, upstream RoadOption) pairs.
Use 2 m for ScenarioRunner's CDP, 1 m for route interpolation. No client,
actor state, reference trajectories or rendering are involved.
"""
from copy import copy
from ctypes import c_float
from enum import IntEnum
from functools import lru_cache
import math
from threading import RLock
from types import SimpleNamespace
from typing import NamedTuple
from weakref import WeakValueDictionary

from . import road_sdk


# Normalized LF hashes shared with b2d_drive_agent and decision_agent_paths.
_GRP = "9b164a2de723d91d55cd1203543747580c1c6c509ed0294a6de17b001f7db8d0"
_LOCAL = "7a5db9112b0d107038765abfb87b2d7a418b98e4d2c0aa92a4aade53c95b319f"
_MISC = "7e453c513c742a1ff3c8f3604fe55adafac2c682753093262e7f402e9ec1b72b"
_LOCK = RLock()
_SHARED = WeakValueDictionary()


@lru_cache(1)
def _definitions():
    import networkx as nx
    import numpy as np
    from .b2d_behavior import code

    root = road_sdk.ROOT / ".sources/carla/PythonAPI/carla/agents"
    # LaneMarking.h, LaneChange. Use the two marking masks independently.
    carla = SimpleNamespace(LaneType=road_sdk.LaneType,
                            LaneChange=SimpleNamespace(Right=1, Left=2))
    env = dict(__name__=__name__, carla=carla, math=math, IntEnum=IntEnum, np=np, nx=nx)
    for name, digest, symbol in (
        ("navigation/local_planner.py", _LOCAL, "RoadOption"),
        ("tools/misc.py", _MISC, "vector"),
        ("navigation/global_route_planner.py", _GRP, "GlobalRoutePlanner"),
    ):
        # Reuse the audited AST loader. The complete class, including A*,
        # lane changes, loose ends and junction decisions, runs unchanged.
        exec(code(root / name, digest, {symbol}), env)
    return env["GlobalRoutePlanner"], env["RoadOption"], nx


def __getattr__(name):
    if name == "RoadOption":
        with _LOCK:
            return _definitions()[1]
    raise AttributeError(name)


def _float(value):
    return c_float(value).value


class _Location(NamedTuple):
    x: float
    y: float
    z: float

    def distance(self, other):
        # geom/Math.h::DistanceSquared and Distance on Vector3D float fields.
        dx = _float(other.x - self.x)
        dy = _float(other.y - self.y)
        dz = _float(other.z - self.z)
        xy = _float(_float(dx * dx) + _float(dy * dy))
        return _float(math.sqrt(_float(xy + _float(dz * dz))))


def _location(point):
    if hasattr(point, "x"):
        point = (point.x, point.y, point.z)
    if isinstance(point, (str, bytes)):
        raise ValueError("Expected finite world XYZ in metres")
    try:
        result = _Location(*(_float(float(x)) for x in point))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Expected finite world XYZ in metres") from exc
    if not all(map(math.isfinite, result)):
        raise ValueError("Expected finite world XYZ in metres")
    return result


class _Rotation(NamedTuple):
    pitch: float
    yaw: float
    roll: float

    def get_forward_vector(self):
        return _Location(*road_sdk.directions(*self)[:3])


class _Waypoint:
    """Expose PythonAPI degree rotation and value-copy transform to GRP only."""
    __slots__ = ("native",)

    def __init__(self, native):
        self.native = native

    def __getattr__(self, name):
        return getattr(self.native, name)

    @property
    def transform(self):
        # The public ScenarioRunner transform uses radians for pitch/roll.
        # The native row already has CARLA degrees on all three axes.
        row = self.native._row
        return SimpleNamespace(location=_Location(*map(float, row[:3])),
                               rotation=_Rotation(*map(float, row[3:6])))

    def next(self, distance):
        return [_Waypoint(w) for w in self.native.next(distance)]

    def get_left_lane(self):
        w = self.native.get_left_lane()
        return None if w is None else _Waypoint(w)

    def get_right_lane(self):
        w = self.native.get_right_lane()
        return None if w is None else _Waypoint(w)


class _Map:
    def __init__(self, road):
        self.road = road

    def get_topology(self):
        for a, b in self.road.get_topology():
            yield _Waypoint(a), _Waypoint(b)

    def get_waypoint(self, point):
        w = self.road.get_waypoint(point)
        if w is None:
            raise ValueError("No driving waypoint for GRP location")
        return _Waypoint(w)


class GlobalRoutePlanner:
    """Lazy per-process graph sharing. Separate handles can plan concurrently.

    Keep at least one handle alive per map and resolution to retain its graph.
    Different RoadMap instances are isolated even when their town names match.
    Upstream errors (including NetworkXNoPath) propagate to the caller.
    """
    def __init__(self, town_or_road, sampling_resolution=2.0):
        if not isinstance(town_or_road, (str, road_sdk.RoadMap)):
            raise TypeError("Expected town name or road_sdk.RoadMap")
        resolution = float(sampling_resolution)
        if isinstance(sampling_resolution, bool) or not math.isfinite(resolution) or resolution <= 0:
            raise ValueError("Expected positive finite sampling resolution in metres")
        self._source = town_or_road
        self._resolution = resolution
        self._template = None

    def _acquire(self):
        with _LOCK:
            if self._template is None:
                upstream, _, nx = _definitions()
                road = self._source
                if isinstance(road, str):
                    road = road_sdk.road_map(road)
                if not hasattr(road, "get_topology"):
                    raise RuntimeError("Road SDK with LibCarla get_topology is required")
                key = (id(road), self._resolution)
                template = _SHARED.get(key)
                if template is None:
                    template = upstream(_Map(road), self._resolution)
                    nx.freeze(template._graph)
                    # The pinned class only uses these during the four build
                    # stages. The graph retains paths and vertex coordinates.
                    template._topology = template._id_map = None
                    _SHARED[key] = template
                self._template = template
            return self._template

    def trace_route(self, origin, destination):
        start, end = _location(origin), _location(destination)
        # Only the per-request copy receives writes to _previous_decision
        # and _intersection_end_node. Never return a graph-owned waypoint.
        planner = copy(self._acquire())
        route = planner.trace_route(start, end)
        road = planner._wmap.road
        return [(road_sdk.Waypoint(road, w.native._row), option) for w, option in route]
