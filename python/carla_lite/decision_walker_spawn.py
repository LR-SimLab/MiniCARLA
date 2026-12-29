"""Rebind the two crossing scenarios after the actual blocker has been selected.

DynamicObjectCrossing also derives the walking duration and distance. The CDP request
lift belongs to the discarded first walker. The replacement stays below the
ego until ActorTransformSetter runs, including its normal one-tick delay.
"""
import ast
from ctypes import c_float
from functools import lru_cache
import gzip
from hashlib import sha256
import json
import math
from types import SimpleNamespace as NS

from . import road_sdk
from .b2d_map_assets import ROOT
from .b2d_native import SOURCE_ROOT, _Vec, _location, _pose
from .decision_walkers import SHA


SCENARIO = "ParkingCrossingPedestrian"
DYNAMIC = "DynamicObjectCrossing"
GAP = "walker_spawn_offset_uses_cached_blocker_extent"


def _float(x):
    return c_float(x).value


def _point(x=0., y=0., z=0.):
    return _Vec(_float(x), _float(y), _float(z))


def _transform(location, rotation):
    # LibCarla stores coordinates and FRotator fields as floats. Host yaw is
    # in degrees while host pitch and roll are in radians.
    return _pose(_point(location.x, location.y, location.z),
                 math.radians(_float(rotation.yaw)), rotation.pitch, rotation.roll)


class _Waypoint:
    """Supply the original float GetRightVector and fresh transform copies."""
    def __init__(self, wp):
        self.wp = wp
        self.lane_type = wp.lane_type
        self.lane_width = wp.lane_width

    def next(self, distance):
        return [_Waypoint(w) for w in self.wp.next(distance)]

    def get_left_lane(self):
        wp = self.wp.get_left_lane()
        return _Waypoint(wp) if wp is not None else None

    def get_right_lane(self):
        wp = self.wp.get_right_lane()
        return _Waypoint(wp) if wp is not None else None

    @property
    def transform(self):
        tf = self.wp.transform
        r = tf.rotation
        def right():
            return _Vec(*road_sdk.directions(math.degrees(r.pitch), r.yaw, math.degrees(r.roll))[3:])
        return NS(location=tf.location, rotation=r, get_right_vector=right)


@lru_cache(2)
def _source(name=SCENARIO):
    path = SOURCE_ROOT / "scenarios/object_crash_vehicle.py"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SHA["object_crash_vehicle"]:
        raise ValueError("Unexpected crossing scenario source")
    module = ast.parse(raw, str(path))
    cls, = (n for n in module.body if isinstance(n, ast.ClassDef) and n.name == name)
    helper, = (n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "get_value_parameter")
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    env = dict(carla=NS(Transform=_transform, Location=_point, LaneType=road_sdk.LaneType))
    method = "_get_sidewalk_transform" if name == DYNAMIC else "_get_walker_transform"
    exec(compile(ast.Module(body=[helper, methods[method]], type_ignores=[]),
                 str(path), "exec"), env)
    # Preserve the two upstream next() calls and their failure branches.
    # Do not re-run CDP requests, actor controls or the two blueprint draws.
    params = [n for n in methods["__init__"].body if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "attr", None) in {"_distance", "_crossing_angle", "_direction"}]
    init = methods["_initialize_actors"].body
    if name == DYNAMIC:
        # The original route cache already stores the final collision waypoint
        # in LeaveCrossingSpace. Resume the successful spawn attempt there.
        loop, = (n for n in init if isinstance(n, ast.While))
        init = loop.body
    def index(name):
        i, = (i for i, stmt in enumerate(init) if isinstance(stmt, ast.Assign)
              and ast.unparse(stmt.targets[0]) == name)
        return i
    if name == DYNAMIC:
        total, = (s for s in init if isinstance(s, ast.AugAssign)
                  and ast.unparse(s.target) == "self._collision_dist")
        timing = [s for s in methods["_create_behavior"].body if isinstance(s, ast.Assign)
                  and ast.unparse(s.targets[0]) in {"move_distance", "move_duration"}]
        steps = (init[index("sidewalk_waypoint"):index("sidewalk_waypoint")+2] +
                 init[index("walker_dist"):index("self._adversary_transform")+1] +
                 [total] + timing)
        if len(params) != 3 or len(timing) != 2 or not isinstance(steps[1], ast.While):
            raise ValueError("Unexpected dynamic crossing setup")
        return env, compile(ast.Module(body=params+steps, type_ignores=[]), str(path), "exec")
    steps = (init[1:index("blocker_wp")+1] +
             init[index("walker_dist"):index("self._walker_transform")+1] +
             [init[index("self._collision_wp")]])
    if len(params) != 3 or not isinstance(steps[0], ast.Assign):
        raise ValueError("Unexpected walker setup")
    return env, compile(ast.Module(body=params+steps, type_ignores=[]), str(path), "exec")


@lru_cache(10)
def _config(rid, name=SCENARIO):
    data = json.loads(gzip.decompress((ROOT / "routes" / (rid + ".json.gz")).read_bytes()))
    summary = data["summary"]
    if summary["id"] != rid or summary["scenario"] != name:
        raise ValueError("Wrong walker route")
    params = data["anchors"]["params"]
    trigger = _location([_float(float(params["trigger_point"][k])) for k in "xyz"])
    return summary, trigger, NS(other_parameters=params)


def _geometry(reference, config, blocker):
    env, code = _source()
    scenario = NS(_reference_waypoint=_Waypoint(reference))
    scenario._get_walker_transform = env["_get_walker_transform"].__get__(scenario)
    exec(code, env, dict(self=scenario, config=config, blocker=blocker))
    return scenario._walker_transform, scenario._collision_wp.transform.location


def _prop_extent_x(blocker):
    # ActorRegistry.cpp:152 -> BoundingBoxCalculator.cpp:101,368,574-585.
    # CombineBoundingBoxesGeneric rotates the signed +/- diagonal, even for
    # a single mesh. An ordinary eight-corner enclosing AABB differs on slopes.
    # Keep the physical prop's local box unchanged. Use LibCarla float vectors
    # in component space to avoid introducing global-coordinate cancellation.
    r = blocker.get_transform().rotation
    e = blocker.bounding_box.extent
    vertices = road_sdk.box_vertices((0., 0., 0.), (e.x, e.y, e.z),
                                     (math.degrees(r.pitch), r.yaw, math.degrees(r.roll)))
    return abs(float(vertices[7][0]) - float(vertices[0][0])) * .5


def _dynamic_geometry(reference, config, extent, speed):
    env, code = _source(DYNAMIC)
    scenario = NS(_collision_dist=0., _adversary_speed=speed)
    scenario._get_sidewalk_transform = env["_get_sidewalk_transform"].__get__(scenario)
    blocker = NS(bounding_box=NS(extent=_Vec(extent)))
    state = dict(self=scenario, config=config, blocker=blocker, waypoint=_Waypoint(reference))
    exec(code, env, state)
    return scenario._adversary_transform, state["move_distance"], state["move_duration"]


def bind(runtime):
    """Use the host's shared town before the first tick. Keep the gap if unavailable."""
    if runtime.name not in (SCENARIO, DYNAMIC):
        return False
    if not runtime.initial:
        raise ValueError("Bind the walker before the first tick")
    world = runtime.world
    blocker, walker = world.actors[1], world.actors[3]
    if "*" in blocker.type_id or not road_sdk.available():
        return False
    dynamic = runtime.name == DYNAMIC
    if dynamic and (not blocker.type_id.startswith("static.prop.") or
                    not hasattr(blocker, "cooked_geometry")):
        return False
    extent = _prop_extent_x(blocker) if dynamic else blocker.bounding_box.extent.x
    if not math.isfinite(extent) or extent <= 0:
        raise ValueError("Expected the measured blocker half-length")
    summary, trigger, config = _config(str(int(runtime.route_id)), runtime.name)
    agent_map = getattr(world, "agent_map", None)
    road = agent_map.native if agent_map is not None else road_sdk.road_map(world.town)
    if road.town != world.town or road.town != summary["town"] or road.xodr_sha256 != summary["xodr_sha256"]:
        raise ValueError("Mismatched walker OpenDRIVE route")
    nodes = tuple(runtime.tree.iterate())
    setter, = (n for n in nodes if type(n).__name__ == "ActorTransformSetter")
    distance, = (n for n in nodes if type(n).__name__ == "InTriggerDistanceToLocation")
    arrival, = (n for n in nodes if type(n).__name__ == "InTimeToArrivalToLocation")
    if (setter._actor is not walker or not setter._physics or not walker.is_alive or
            world.actors[2].is_alive or distance._actor is not runtime.ego or arrival._actor is not runtime.ego):
        raise ValueError("Unexpected walker replacement or trigger actors")
    if dynamic:
        crossing, = (n for n in nodes if type(n).__name__ == "LeaveCrossingSpace")
        move, = (n for n in nodes if type(n).__name__ == "KeepVelocity")
        wp = crossing._collision_wp
        reference = road.get_waypoint_xodr(wp.road_id, wp.lane_id, wp.s)
        if (reference is None or move._actor is not walker or
                config.other_parameters["blocker_model"]["value"] != blocker.type_id):
            raise ValueError("Inconsistent crossing waypoint, prop or walker")
        # The trigger is the original driving waypoint, never the walker's
        # offset position. Keep the exact cached waypoint shared with BA.
        target = wp.transform.location
        pose, length, duration = _dynamic_geometry(reference, config, extent, move._target_velocity)
        move._target_distance, move._duration = length, duration
    else:
        reference = road.get_waypoint(trigger)
        if reference is None:
            raise ValueError("Missing walker trigger waypoint")
        pose, target = _geometry(reference, config, blocker)
    setter._transform = pose
    distance._target_location = arrival._target_location = target
    if GAP in runtime.gaps:
        runtime.gaps.remove(GAP)
    return True
