"""Run audited Bench2Drive scenario subtrees in process, without a CARLA server.

Requires py_trees==0.8.3 and the local Bench2Drive checkout. The caller owns
route activation, the physics step, collision testing and scenario teardown.
No fallback to the approximate event presets. Definitions are loaded into
an isolated namespace per environment. SequentialLaneChange and T_Junction
only monitor distance and timeout. Their geometry, traffic and route-level
criteria remain the responsibility of the host.
"""
import ast
import copy
from dataclasses import dataclass
from enum import IntFlag
from functools import lru_cache
import hashlib
import math
import operator
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from .scenarios import SIZES


SOURCE_ROOT = Path(__file__).resolve().parents[2] / ".sources/Bench2Drive/scenario_runner/srunner"
SUPPORTED = ("HardBreakRoute", "PedestrianCrossing", "SequentialLaneChange", "T_Junction")
# Normalized LF digests of the audited MIT-licensed ScenarioRunner files.
# Re-review an updated upstream before letting it provide executable code.
_ATOM = "scenariomanager/scenarioatomics/"
SOURCES = {
    _ATOM+"atomic_behaviors": (
        "05be8a78db04a57a6dc9d875f5daca7c51726e5b2f697341e6085463c7e8ed65",
        "calculate_distance get_actor_control AtomicBehavior Idle KeepVelocity "
        "ActorTransformSetter ActorDestroy WaitForever ScenarioTriggerer ScenarioTimeout"),
    _ATOM+"atomic_trigger_conditions": (
        "e4454ad9e4c53660e906d5fc35582b42d38f469196b4e71843f0bd810c5cf3f7",
        "EPSILON AtomicCondition InTriggerDistanceToLocation InTimeToArrivalToLocation DriveDistance"),
    "tools/background_manager": (
        "4ed632e9b51febcb41498f519a0b43c926b6d4f3a5722f834f96fa3d7801957b",
        "StopFrontVehicles StartFrontVehicles HandleJunctionScenario"),
    "scenarios/background_activity": (
        "603e652faa894a10b14b8e633a194b63b7ed033b457223c48c63b2300e1863bf",
        "_update_parameters _stop_road_front_vehicles _start_road_front_vehicles _is_location_behind_ego"),
    "scenarios/hard_break": (
        "eada8224f822fbef363134f8ca94a8b968f9c6295502571729ea834256dbffa1",
        "HardBreakRoute"),
    "scenarios/pedestrian_crossing": (
        "40cc141f22c11ef54d991426280971529afc357819ac39f0da10df475ba000c2",
        "PedestrianCrossing"),
    "scenarios/sequentially_lane_change": (
        "665514931faef377f1166c8049cea1d4680fd370fbc5259cd22701e8bbf2bff7",
        "SequentialLaneChange"),
    "scenarios/t_junction": (
        "d9148d86caacdfeca4be1c73507bff08cf55f1e7d7576de69451acc54c3fea6b",
        "T_Junction"),
}


@lru_cache(maxsize=len(SUPPORTED))
def _compiled(scenario):
    """Use complete upstream definitions, preserving filenames and line numbers."""
    result = []
    for relative, (digest, names) in SOURCES.items():
        if names in SUPPORTED and names != scenario:
            continue
        path = SOURCE_ROOT / (relative + ".py")
        source = path.read_text(encoding="utf-8")
        if hashlib.sha256(source.encode()).hexdigest() != digest:
            raise RuntimeError(f"Unreviewed Bench2Drive source version: {path}")
        body = ast.parse(source, filename=str(path)).body
        if relative == "scenarios/background_activity":
            body = next(n.body for n in body if isinstance(n, ast.ClassDef)
                        and n.name == "BackgroundBehavior")
        selected = [n for n in body if getattr(n, "name", None) in names.split()
                    or ("EPSILON" in names.split() and isinstance(n, ast.Assign)
                        and getattr(n.targets[0], "id", None) == "EPSILON")]
        if len(selected) != len(names.split()):
            raise RuntimeError(f"Missing upstream definition in {path}")
        result.append(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"))
    return tuple(result)


@dataclass
class _Vec:
    x: float = 0.
    y: float = 0.
    z: float = 0.

    def __add__(self, b):
        return _Vec(self.x+b.x, self.y+b.y, self.z+b.z)

    def __sub__(self, b):
        return _Vec(self.x-b.x, self.y-b.y, self.z-b.z)

    def __mul__(self, scale):
        return _Vec(self.x*scale, self.y*scale, self.z*scale)

    __rmul__ = __mul__

    def dot(self, b):
        return self.x*b.x + self.y*b.y + self.z*b.z

    def distance(self, b):
        return math.hypot(self.x-b.x, self.y-b.y, self.z-b.z)


def _location(xyz):
    if xyz is None or len(xyz) != 3 or not all(math.isfinite(x) for x in xyz):
        raise ValueError("Expected finite world XYZ coordinates in metres")
    return _Vec(*map(float, xyz))


@dataclass
class _Transform:
    location: _Vec
    rotation: NS

    def get_forward_vector(self):
        # Same orientation convention as LibCarla geom/Math.cpp.
        a, p = math.radians(self.rotation.yaw), self.rotation.pitch
        return _Vec(math.cos(a) * math.cos(p), math.sin(a) * math.cos(p), math.sin(p))

    def get_right_vector(self):
        a = math.radians(self.rotation.yaw)
        p, r = self.rotation.pitch, self.rotation.roll
        bank = math.sin(p) * math.sin(r)
        return _Vec(math.cos(a)*bank - math.sin(a)*math.cos(r),
                    math.sin(a)*bank + math.cos(a)*math.cos(r), -math.cos(p)*math.sin(r))


def _pose(p, yaw, pitch=0., roll=0.):
    if not all(map(math.isfinite, (yaw, pitch, roll))):
        raise ValueError("Expected finite angles in radians")
    # ScenarioRunner mutates yaw in degrees. The remaining angles stay internal.
    return _Transform(p, NS(yaw=math.degrees(yaw), pitch=pitch, roll=roll))


class _Site:
    """Two caller-supplied, already resolved waypoint centres.

    Bench2Drive normally walks the lane graph to reach these waypoints. This
    bridge does not discover the junction or the sidewalk from a road atlas.
    """
    is_junction = False
    lane_type = "Driving"

    def __init__(self, collision, sidewalk, yaw, pitch, roll):
        self.transform = _pose(collision, yaw)
        self._right = _pose(sidewalk, yaw, pitch, roll)

    def next(self, distance):
        return [NS(is_junction=True)]

    def get_right_lane(self):
        # Waypoint.transform returns a value. Its rotation is modified for each
        # walker by the original _get_walker_transform; never share a reference.
        class Sidewalk:
            lane_type = "Sidewalk"
            transform = property(lambda wp: copy.deepcopy(self._right))
        return Sidewalk()


class _Brake(IntFlag):
    Brake = 8


class _Actor:
    def __init__(self, number, transform):
        self.id = number
        self.transform = transform
        self.speed = 0.
        self.lights = _Brake(0)

    def get_location(self):
        return self.transform.location

    def get_transform(self):
        return copy.deepcopy(self.transform)

    def get_light_state(self):
        return self.lights

    def set_light_state(self, value):
        self.lights = value


class _Walker(_Actor):
    type_id = "walker.pedestrian.offline"
    is_alive = True

    def __init__(self, number, transform):
        super().__init__(number, copy.deepcopy(transform))
        self.control = NS(speed=0., direction=_Vec())

    def set_transform(self, value):
        self.transform = copy.deepcopy(value)

    def set_location(self, value):
        self.transform.location = value

    def set_simulate_physics(self, enabled):
        self.enabled = enabled

    def set_target_velocity(self, vector):
        if vector != _Vec():
            raise NotImplementedError("Nonzero velocity override is unsupported")

    set_target_angular_velocity = set_target_velocity

    def get_control(self):
        return copy.copy(self.control)

    def apply_control(self, value):
        self.control = copy.copy(value)

    def destroy(self):
        self.is_alive = False

    def advance(self, dt):
        # Explicit kinematic bridge for a walker command. This is not the UE
        # CharacterMovement component. No gravity or contact resolution here.
        if self.is_alive and self.enabled:
            d = self.control.direction
            s = self.control.speed * dt
            self.set_location(self.get_location() + _Vec(d.x*s, d.y*s, d.z*s))

    def write(self, row):
        if self.is_alive:
            p, d, v = self.get_location(), self.control.direction, self.control.speed
            a = math.radians(self.transform.rotation.yaw)
            row[:] = (p.x, p.y, p.z, math.atan2(math.sin(a), math.cos(a)),
                      v*d.x, v*d.y, *SIZES[2], 2, 0)


class _World:
    """Isolated data provider, simulated clock and walker registry."""
    def __init__(self, seed, site):
        self.t = 0.
        self.rng = np.random.RandomState(seed)
        self.actors = {}
        self.map = NS(get_waypoint=lambda loc: site)

    def get_time(self):
        return self.t

    def get_map(self):
        return self.map

    def get_world(self):
        return self

    def get_random_seed(self):
        return self.rng

    get_location = staticmethod(_Actor.get_location)
    get_transform = staticmethod(_Actor.get_transform)

    @staticmethod
    def get_velocity(actor):
        return actor.speed

    def request_new_actor(self, type_id, transform):
        if not type_id.startswith("walker."):
            raise NotImplementedError(type_id)
        key = len(self.actors) + 1
        self.actors[key] = _Walker(key, transform)
        return self.actors[key]

    def remove_actor_by_id(self, key):
        self.actors[key].destroy()


class _Scenario:
    """Run the scenario constructor and its _initialize_actors in route mode."""
    def __init__(self, name, ego_vehicles, config, world, debug_mode, criteria_enable):
        self.ego_vehicles = ego_vehicles
        self.config = config
        self.other_actors = []
        self.route_mode = True
        self._initialize_actors(config)

    def remove_all_actors(self):
        for actor in getattr(self, "other_actors", ()):
            actor.destroy()


class _Road:
    """Adapt background-manager requests to stable lightweight road actor IDs."""
    def __init__(self, definitions):
        self.native = definitions
        self._scenario_stopped_actors = []
        self._actors_speed_perc = {}
        self._route_index = 0
        self._tm = NS(update_vehicle_lights=lambda a, auto: setattr(a, "auto_lights", auto))
        self.stop = False
        self.clear = False

    def _compute_parameters(self):
        # Background density and source spawning belong to the host.
        pass

    def _handle_junction_scenario(self, data):
        self.clear = bool(data[1])

    def _is_location_behind_ego(self, location):
        return self.native["_is_location_behind_ego"](self, location)

    def _stop_road_front_vehicles(self):
        self.stop = True
        self.native["_stop_road_front_vehicles"](self)

    def _start_road_front_vehicles(self):
        self.stop = False
        self.native["_start_road_front_vehicles"](self)

    def consume(self, pose, road_actors):
        self.clear = False
        if self.native["py_trees"].blackboard.Blackboard().get("BA_StopFrontVehicles"):
            self._route = [NS(transform=pose)]
            actors = [_Actor(key, _pose(_location(xyz), 0.)) for key, xyz in road_actors.items()]
            self._road_dict = {0: NS(actors=actors)}
        self.native["_update_parameters"](self)


def _bind(world, scenario):
    import py_trees
    if not hasattr(py_trees.common.ParallelPolicy, "SUCCESS_ON_ONE"):
        raise RuntimeError("Requires py_trees==0.8.3")

    # Use py_trees' Blackboard methods without its process-wide shared dict.
    class Board(py_trees.blackboard.Blackboard):
        def __init__(self):
            pass
    board = Board()
    trees = NS(behaviour=py_trees.behaviour, composites=py_trees.composites, common=py_trees.common,
               blackboard=NS(Blackboard=lambda: board))
    carla = NS(Location=_Vec, Vector3D=_Vec, Transform=_Transform, LaneType=NS(Sidewalk="Sidewalk"),
               Walker=_Walker, VehicleLightState=_Brake)
    definitions = dict(__name__=__name__, BasicScenario=_Scenario, CarlaDataProvider=world,
                       GameTime=world, py_trees=trees, carla=carla, copy=copy, operator=operator, math=math)
    for code in _compiled(scenario):
        exec(code, definitions)
    return definitions, board


class B2DEvent:
    """One activated route subtree. Create a fresh instance on episode reset.

    Positions are CARLA world metres, angles in radians, speeds in m/s.
    For PedestrianCrossing supply the last driving waypoint before the
    junction and its right sidewalk centre. Input timing follows RouteScenario:
    background requests from tick N are consumed at N+1, before subtree N+1.
    """
    def __init__(self, name, seed=0, *, collision_xyz=None, sidewalk_xyz=None,
                 yaw=0., pitch=0., roll=0.):
        if name not in SUPPORTED:
            raise NotImplementedError(f"No original subtree bound for {name}")
        site = (_Site(_location(collision_xyz), _location(sidewalk_xyz), yaw, pitch, roll)
                if name == "PedestrianCrossing" else None)
        self.name, self.yaw = name, yaw
        self._initial = True
        self._gate = None
        self._world = _World(seed, site)
        self._ego = _Actor(0, _pose(_Vec(), yaw))
        native, self._board = _bind(self._world, name)
        self._road = _Road(native)
        config = NS(name=name, trigger_points=[site.transform] if site else [])
        self.scenario = native[name](self._world, [self._ego], config)
        self.tree = self.scenario._create_behavior()
        self._distance_check = None
        if name in ("SequentialLaneChange", "T_Junction"):
            self._distance_check = next(n for n in self.tree.iterate()
                                        if isinstance(n, native["DriveDistance"]))
        data = getattr(self.scenario, "_walker_data", ())
        self.idle_times = tuple(float(w["idle_time"]) for w in data)
        self.walker_speeds = tuple(float(w["speed"]) for w in data)
        self.walker_ids = tuple(a.id for a in self.scenario.other_actors)
        self._trigger = next((node for node in self.tree.children if node.name == "TriggerAdversaryStart"), None)

    def setup_trigger(self, route_xyz, trigger_xyz, distance=2.):
        """Install the upstream route trigger once, before any scenario ticks."""
        if not self._initial or self._gate is not None:
            raise RuntimeError("Set up a trigger only on a fresh B2DEvent")
        if not len(route_xyz) or not math.isfinite(distance) or distance <= 0.:
            raise ValueError("Need nonempty route and positive trigger distance")
        route = [(NS(location=_location(xyz)), None) for xyz in route_xyz]
        conditions = [("route_active", _location(trigger_xyz))]
        self._gate = self._road.native["ScenarioTriggerer"](self._ego, route, conditions, distance)
        self._board.set("route_active", False)

    def activated(self, ego_xyz):
        """Tick ScenarioTriggerer each route frame. Call step only if True."""
        if self._gate is None:
            return True
        self._ego.transform.location = _location(ego_xyz)
        self._gate.tick_once()
        return bool(self._board.get("route_active"))

    def step(self, dt, ego_xyz, ego_speed, *, road_actors=None, route_xyz=None, route_yaw=None,
             route_pitch=0.):
        """Sample t=0 on the first call, then advance by dt before each tick.

        road_actors maps stable IDs to world XYZ of road traffic only. Supply
        the route reference point/heading for the original front projection.
        Output walkers use set_world_actors columns. Destroyed rows are zero.
        Control requests and trigger flags are diagnostics, not policy features.
        The two route-only trees also return scenario_timeout, drive_distance_done
        and actor_blocked_test_enabled. Either branch can make the tree SUCCESS,
        including a timeout that the original route criterion would penalize.
        """
        if self._gate is not None and not self._board.get("route_active"):
            raise RuntimeError("Check activated(ego_xyz) before stepping this scenario")
        if not (math.isfinite(dt) and dt > 0 and math.isfinite(ego_speed) and ego_speed >= 0):
            raise ValueError("Expected positive dt and nonnegative planar speed")
        pose = _pose(_location(ego_xyz if route_xyz is None else route_xyz),
                     self.yaw if route_yaw is None else route_yaw, route_pitch)
        self._ego.transform.location = _location(ego_xyz)
        self._ego.speed = float(ego_speed)
        walkers = self.scenario.other_actors
        if not self._initial:
            self._world.t += float(dt)
            for w in walkers:
                w.advance(dt)
        self._initial = False
        self._road.consume(pose, {} if road_actors is None else road_actors)
        if self.tree.status.name not in ("SUCCESS", "FAILURE"):
            self.tree.tick_once()
        rows = np.zeros((len(walkers), 10), np.float32)
        for w, row in zip(walkers, rows):
            w.write(row)
        road = self._road
        checks = {}
        if self._distance_check is not None:
            checks = dict(
                scenario_timeout=bool(self._board.get("ScenarioTimeout_" + self.scenario.config.name)),
                drive_distance_done=self._distance_check.status.name == "SUCCESS",
                actor_blocked_test_enabled=self._board.get("AC_SwitchActorBlockedTest"))
        return dict(elapsed=self._world.t, status=self.tree.status.name, walkers=rows,
                    stop_request=bool(self._board.get("BA_StopFrontVehicles")),
                    start_request=bool(self._board.get("BA_StartFrontVehicles")),
                    stop_front=road.stop, clear_ego_entry=road.clear,
                    stopped_ids=tuple(a.id for a in road._scenario_stopped_actors),
                    speed_percent={a.id: v for a, v in road._actors_speed_perc.items()},
                    brake_ids=tuple(a.id for a in road._actors_speed_perc if a.lights & _Brake.Brake),
                    triggered=self._trigger is not None and self._trigger.status.name == "SUCCESS",
                    walker_ids=self.walker_ids, idle_times=self.idle_times, walker_speeds=self.walker_speeds,
                    **checks)
