"""Bridge CARLA 0.9.15 crossing and emergency agents to Drive4W actors."""
from collections import deque
from ctypes import c_float
from enum import IntEnum
from functools import lru_cache
import hashlib
import json
import math
import random
from types import SimpleNamespace as NS

import numpy as np

from .b2d_behavior import CACHE, ROOT, code
from .b2d_behavior_host import Host, Waypoint, control, coords
from .b2d_native import _Vec, _pose, _location
from .road_sdk import directions
from .decision_accel import pack as _pack


_YIELD = "YieldToEmergencyVehicle"
SCENARIOS = frozenset(("OppositeVehicleTakingPriority", "OppositeVehicleRunningRedLight", _YIELD))
OUT = ROOT / "data/b2d-map-assets/agent_paths"
_NAV = ROOT / ".sources/carla/PythonAPI/carla/agents/navigation"
_GRP = "9b164a2de723d91d55cd1203543747580c1c6c509ed0294a6de17b001f7db8d0"
_CDP = "672f7ca4d3e919b2432e4ac54093306043f80c04be2a04d1936770d89465f46b"
_SOURCES = (
    ("../tools/misc", "7e453c513c742a1ff3c8f3604fe55adafac2c682753093262e7f402e9ec1b72b",
     {"get_speed", "compute_distance", "is_within_distance"}),
    ("controller", "f95f427a5ad5ba50a96f6971df72a5f3ec078c8457b0ba2a12558396e8b5c402",
     {"VehiclePIDController", "PIDLongitudinalController", "PIDLateralController"}),
    ("local_planner", "7a5db9112b0d107038765abfb87b2d7a418b98e4d2c0aa92a4aade53c95b319f",
     {"RoadOption", "LocalPlanner", "_retrieve_options", "_compute_connection"}),
    ("basic_agent", "7eb47c0ac30f36e2e71266e918c27fc02c8ff7b74d8f75259c313022e50be2ff",
     {"BasicAgent"}),
    ("constant_velocity_agent", "723ec7aec5e27e62b59f223646fd5b0d08345732ee8c22e3348dec575f5545b0",
     {"ConstantVelocityAgent"}),
)


@lru_cache(1)
def _blocks():
    return tuple(code(_NAV / (name+".py"), digest, methods) for name,digest,methods in _SOURCES)


def _classes(host=None):
    # No CARLA package import, process-global module patch, or display helpers.
    carla = NS(Map=Host, VehicleControl=control, Location=_Vector, Vector3D=_Vec,
               LaneType=NS(Any="Any"), TrafficLightState=NS(Red=0),
               Transform=lambda: _pose(_Vec(), 0.))
    env = dict(__name__=__name__, carla=carla, GlobalRoutePlanner=_Plan,
               IntEnum=IntEnum, deque=deque, math=math, np=np)
    if host is not None:
        from shapely.geometry import Polygon
        carla.Map = _Map
        if hasattr(host,"agent_map"):
            from .road_sdk import LaneType
            carla.LaneType=LaneType
        carla.VehicleControl = _AgentControl
        carla.Vector3D = _Vector
        # CARLA planner uses stdlib random, separate from CDP's NumPy generator.
        env.update(GlobalRoutePlanner=Host, Polygon=Polygon, random=random.Random(0))
    for block in _blocks():
        exec(block, env)
    if host is not None:
        # The shared ScenarioRunner waypoint keeps its own mutable transform.
        # Present only this controller's input as a LibCarla Python waypoint.
        class AgentLateral(env["PIDLateralController"]):
            def _pid_control(self, waypoint, vehicle_transform):
                if self._offset != 0:
                    waypoint = NS(transform=_AgentTransform(waypoint.transform))
                return super()._pid_control(waypoint, vehicle_transform)
        env["PIDLateralController"] = AgentLateral
    return env


@lru_cache(1)
def _fixed():
    return _classes()


def planner_types():
    """Return upstream (LocalPlanner, RoadOption) for explicitly supplied route plans."""
    env = _fixed()
    return env["LocalPlanner"], env["RoadOption"]


@lru_cache(8)
def _record(path, mtime_ns, size):
    # Only read these rows. Every episode owns separate PID and waypoint objects.
    return json.loads(path.read_bytes())


class _Plan:
    """The single scenario-specific GRP request materialized by decision_agent_paths."""
    def __init__(self, host, rows):
        option = _fixed()["RoadOption"]
        self.rows = [(Waypoint(wp, host), option(cmd)) for wp, cmd in rows]

    def trace_route(self, origin, destination):
        return self.rows.copy()


class _World:
    def __init__(self, host):
        self.host = host

    def get_actors(self):
        return self

    def filter(self, pattern):
        # Upstream fetches these before both ignore flags take effect.
        if pattern == "*traffic_light*":
            return self.host.lamps
        if pattern == "*vehicle*":
            if hasattr(self.host, "_agent_boxes"):
                return [_Vehicle(a, self) for a in (*self.host.actors.values(), *self.host._agent_background)
                        if a.kind in (1,3) and a.is_alive]
            return [a for a in self.host.actors.values() if a.kind in (1,3) and a.is_alive]
        raise ValueError(pattern)

    def get_snapshot(self):
        return NS(timestamp=NS(elapsed_seconds=self.host.t))

    def get_blueprint_library(self):
        return self.host.get_blueprint_library()

    def spawn_actor(self, name, pose, attach_to):
        return self.host.spawn_actor(name, pose, attach_to.actor)


class _Vehicle:
    """Keep constant local-axis velocity separate from throttle/brake and PID state."""
    def __init__(self, actor, world=None):
        self.actor = actor
        self.world = world or _World(actor.world)

    @property
    def id(self):
        return self.actor.id

    @property
    def bounding_box(self):
        return self.world.host._agent_boxes[self.actor.type_id]

    def get_world(self):
        return self.world

    def get_location(self):
        return self.get_transform().location

    def get_transform(self):
        # BasicAgent shifts a local copy to the front bumper in-place.
        if getattr(self.actor,"flow_spawn",False) and not self.actor.observed:
            # EpisodeState::GetActorSnapshot has no entry before tick().
            # The actor getter returns a default transform even though CDP
            # already knows the requested location via register_actor().
            return _AgentTransform(_pose(_Vector(),0.))
        tf = getattr(self.actor, "_agent_pose", self.actor.transform)
        return _AgentTransform(tf)

    def get_control(self):
        return self.actor.get_control()

    def get_velocity(self):
        return _Vector(*coords(self.actor.v))

    def enable_constant_velocity(self, velocity):
        self.actor.constant_velocity = velocity

    def disable_constant_velocity(self):
        self.actor.constant_velocity = None


def _float(value):
    return c_float(value).value

if _pack is not None:
    _float=_pack.float32


class _AgentControl(NS):
    """Match rpc::VehicleControl fields without rounding the PID's own history."""
    def __init__(self, throttle=0., steer=0., brake=0., hand_brake=False, **kwargs):
        super().__init__(throttle=_float(throttle), steer=_float(steer), brake=_float(brake),
                         hand_brake=hand_brake, **kwargs)

    def __setattr__(self, key, value):
        if key in ("steer", "throttle", "brake"):
            value = _float(value)
        super().__setattr__(key, value)


class _AgentTransform:
    def __init__(self, tf):
        self.location = _Vector(tf.location)
        r = tf.rotation
        self.rotation = NS(yaw=r.yaw, pitch=r.pitch, roll=r.roll)

    def _basis(self):
        r = self.rotation
        return directions(math.degrees(r.pitch), r.yaw, math.degrees(r.roll))

    def get_forward_vector(self):
        return _Vector(*self._basis()[:3])

    def get_right_vector(self):
        return _Vector(*self._basis()[3:])


class _Vector(_Vec):
    def __init__(self, x=0., y=0., z=0.):
        if isinstance(x, _Vec):
            x,y,z = coords(x)
        if _pack is not None:
            _pack.vector_init(self,x,y,z)
        else:
            super().__init__(_float(x),_float(y),_float(z))

    def __add__(self, other):
        return _Vector(self.x+other.x, self.y+other.y, self.z+other.z)

    def __sub__(self, other):
        return _Vector(self.x-other.x, self.y-other.y, self.z-other.z)

    def __mul__(self, scale):
        f = _float(scale)
        return _Vector(self.x*f, self.y*f, self.z*f)

    __rmul__ = __mul__

    def dot(self, other):
        return _float(_float(_float(self.x*other.x)+_float(self.y*other.y))+_float(self.z*other.z))

    def length(self):
        return _float(math.sqrt(self.dot(self)))

    def distance(self, other):
        if _pack is not None:
            return _pack.distance(self,other)
        return (self-other).length()

    # LibCarla Location.h operator+= and -= preserve aliases to Transform.location.
    # BasicAgent saves ego_location, then moves that same location to the bumper
    # before both the range check and its route polygon construction.
    def __iadd__(self, other):
        self.x, self.y, self.z = coords(self+other)
        return self

    def __isub__(self, other):
        self.x, self.y, self.z = coords(self-other)
        return self


class _Box:
    def __init__(self, extent, vertices):
        self.extent = _Vec(*extent)
        self.local = np.asarray(vertices, np.float32)

    def get_world_vertices(self, tf):
        from .b2d_speed_limits import _axes
        r = tf.rotation
        rot = _axes(math.radians(r.yaw), r.pitch, r.roll).astype(np.float32)
        # Preserve the original eight-vertex order, including repeated XY.
        pts = self.local @ rot + np.asarray(coords(tf.location), np.float32)
        return [_Vec(*map(float, xyz)) for xyz in pts]


class _Next(Waypoint):
    def next(self, distance):
        _, links, lookahead = self.world.rows[self.index]
        if distance == 3 and lookahead is not None:
            return [Waypoint(lookahead, self.world)]
        if distance != 2 or links is None:
            raise LookupError("LocalPlanner exceeded exported .next() coverage")
        if len(links) > 1 and "agent_branch_rng_unverified" not in self.world.gaps:
            self.world.gaps.append("agent_branch_rng_unverified")
        return [self.world.at(i) for i in links]


class _Map:
    """Native LocalPlanner starts at this setter, then walks exported Map.next edges."""
    def __init__(self, runtime, rows):
        self.host, self.rows, self.initial = runtime.world, rows, True
        self.gaps = runtime.gaps

    def at(self, i):
        return _Next(self.rows[i][0], self, index=i)

    def get_waypoint(self, location, *args, **kwargs):
        if self.initial:
            self.initial = False
            return self.at(0)
        return self.host.get_waypoint(location, *args, **kwargs)


class _Staged:
    """Setter issues the teleport now but can only read the last published snapshot."""
    def __init__(self, actor):
        self.actor = actor

    def __getattr__(self, name):
        return getattr(self.actor, name)

    def set_transform(self, tf):
        self.previous = _Vec(*coords(self.actor.get_location()))
        self.actor.set_transform(tf)
        # YieldToEmergencyVehicle and OppositeVehicleJunction both explicitly
        # disable physics underground. Preserve the collision shape on teleport:
        # an overlapping background vehicle receives the contact impulse, while
        # the setter must still observe the requested pose next snapshot.
        r = tf.rotation
        self.actor.hybrid_target = (*coords(tf.location), math.radians(r.yaw), r.pitch, r.roll)
        self.actor.hybrid_decision = NS(enabled=False, restore=None)

    def set_simulate_physics(self, enabled):
        self.actor.set_simulate_physics(enabled)
        if enabled:
            self.actor.hybrid_target = None
            self.actor.hybrid_decision = NS(enabled=True, restore=None)

    def get_location(self):
        return self.actor.get_location() if self.actor.observed else self.previous


def observe(runtime, traffic, state, motion):
    """Publish the same completed physics snapshot to the adaptive agent and its targets."""
    runtime.ego.v = _Vector(float(state[4]), float(state[5]), float(motion[5]))
    runtime.ego._agent_pose = _pose(_location(state[:3]), float(state[3]), float(motion[1]), float(motion[0]))
    runtime.world._agent_background = tuple(a for a in traffic.actors.values() if a.observed and a.is_alive)


def bind(runtime):
    """Install only into this episode's atomic namespace. Return the actor for Fleet."""
    if runtime.name not in SCENARIOS:
        return None
    rid = runtime.route_id
    path = OUT / (rid+".json")
    if not path.is_file():
        return None
    stat = path.stat()
    record = _record(path, stat.st_mtime_ns, stat.st_size)
    adaptive = runtime.name == _YIELD
    atom = ("Adaptive" if adaptive else "") + "ConstantVelocityAgentBehavior"
    node, = (n for n in runtime.tree.iterate() if type(n).__name__ == atom)
    actor = node._actor
    setter, = (n for n in runtime.tree.iterate() if type(n).__name__ == "ActorTransformSetter"
               and n._actor is actor)
    host = runtime.world
    ns = node.initialise.__globals__
    options = ({"base_vehicle_threshold":10, "detection_speed_ratio":.15, "use_bbs_detection":True,
                "base_min_distance":1, "distance_ratio":.2} if adaptive else
               {"ignore_vehicles":True, "ignore_traffic_lights":True})
    target = None if adaptive else list(coords(node._target_location))
    if (ns["CarlaDataProvider"] is not host or node._agent is not None or
            record["route_id"] != rid or record["scenario"] != runtime.name or
            record["behavior_sha256"] != hashlib.sha256((CACHE/(rid+".json.gz")).read_bytes()).hexdigest() or
            record["cdp_sha256"] != _CDP or record["grp_sha256"] != _GRP or
            record["spacing_m"] != 2. or host.actors[record["actor"]] is not actor or
            tuple(record["source"]) != coords(setter._transform.location) or
            record["target"] != target or not record["plan"] or node._opt_dict != options):
        raise ValueError("Wrong CDP plan or unsupported agent behavior")
    with (OUT.parent / "towns" / record["town"] / "meta.json").open(encoding="utf8") as f:
        if json.load(f)["xodr_sha256"] != record["xodr_sha256"]:
            raise ValueError("Agent plan and town use different OpenDRIVE")
    if adaptive:
        from .fleet_models import ROOT as fleet, catalog
        if (node._reference_actor is not runtime.ego or node._target_location is not None or
                node._speed_increment != 25 or host.lamps or
                hashlib.sha256((fleet/"runtime.json").read_bytes()).hexdigest() != record["fleet_sha256"]):
            raise ValueError("Unsupported adaptive behavior or mismatched model pack")
        env = _classes(host)
        models = catalog()["models"]
        if hasattr(host,"agent_map"):
            from .decision_native_agent import boxes
            host._agent_boxes=boxes()
        else:
            host._agent_boxes = {k:_Box(models[k]["bounding_box"]["extent"], v)
                                 for k,v in record["vertices"].items()}
        if actor.type_id not in host._agent_boxes or runtime.ego.type_id not in host._agent_boxes:
            return None
        host._agent_background = ()
        plan = host
        ns["get_speed"] = env["get_speed"]
    else:
        plan = _Plan(host, record["plan"])
        env = _fixed()

    def create(vehicle, target_speed, *, opt_dict, map_inst, grp_inst):
        if vehicle is not actor or map_inst is not host or grp_inst is not host or opt_dict != options:
            raise ValueError("Controller requested outside its scenario")
        road = (getattr(host,"agent_map",None) or _Map(runtime, record["plan"])) if adaptive else host
        return env["ConstantVelocityAgent"](_Vehicle(vehicle), target_speed, opt_dict=opt_dict,
                                            map_inst=road, grp_inst=plan)

    # b2d_behavior.native compiles separate atom classes in each episode.
    ns["ConstantVelocityAgent"] = create
    setter._actor = _Staged(actor)
    actor.drive_agent = True
    actor.constant_velocity = None
    return actor
