"""Run pinned Bench2Drive route criteria against recorded actor observations.

No simulator, sensor creation, global Blackboard or sys.modules patches. Inputs
must already be in CARLA world coordinates (metres, yaw in radians).
"""
import ast
import datetime
import hashlib
import math
from enum import Enum
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import py_trees

_ROOT = Path(__file__).resolve().parents[2] / ".sources/Bench2Drive"
_SR = "scenario_runner/srunner/scenariomanager/"
_FILES = {
    _SR + "timer.py": "3d073265729bf0c5c1203193a069dae34dcab16ba22d881d3ae15447783c4cf1",
    _SR + "traffic_events.py": "99201499b8df914433359b22337ebc843fb963d3d79d7f659a46af7baba4a6e5",
    _SR + "scenarioatomics/atomic_criteria.py": "fc31bd5aef6f4e6eaa3691d221b8ac5dfaa3611ab7716689fd00c0d0002b481f",
    "leaderboard/leaderboard/utils/statistics_manager.py":
        "7230cf3d612002402d1a31814402f22417f51ea6b83c7e94cadbf7b2f428a046",
}
_CRITERIA = ("RouteCompletionTest", "OutsideRouteLanesTest", "CollisionTest",
             "RunningRedLightTest", "RunningStopTest", "MinimumSpeedRouteTest",
             "InRouteTest", "ActorBlockedTest")
_SPECIFIC = ("ScenarioTimeoutTest", "YieldToEmergencyVehicleTest")


@lru_cache(maxsize=1)
def _merge_code():
    path = _ROOT / "tools/merge_route_json.py"
    source = path.read_text(encoding="utf8")
    if hashlib.sha256(source.encode()).hexdigest() != "8ffc1a8dd9239dd1db9dc66ff0183c57fccd8ab2f1120a7125c7e0d827590442":
        raise RuntimeError(f"Review changed Bench2Drive Success Rate code: {path}")
    # Extract the record-level block only. No file globbing, writes or division
    # of a partial evaluation set by the official 220-route denominator.
    tree = ast.parse(source)
    loop, = [n for n in ast.walk(tree) if isinstance(n, ast.For)
             and getattr(n.target, "id", None) == "rd"]
    check, = [n for n in loop.body if isinstance(n, ast.If)]
    merge, = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
              and getattr(n.targets[0], "id", None) == "merged_data"]
    return tuple(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec")
                 for node in (check, merge))


def route_success(record):
    """Original per-record indicator. Its mean over 220 routes is Success Rate."""
    ns = dict(rd={"route_id": None, **record}, success_num=0, print=lambda *_: None)
    exec(_merge_code()[0], ns)
    return bool(ns["success_num"])


def merge_220(by_route):
    """Compute upstream metrics only for a full set of pinned route IDs."""
    from xml.etree import ElementTree
    from .b2d_map_assets import XML
    expected = {r.attrib["id"] for r in ElementTree.parse(XML).iter("route")}
    if len(by_route) != 220 or {str(k) for k in by_route} != expected:
        raise ValueError("Expected exactly one outcome per route of the pinned 220-route validation set")
    records = list(by_route.values())
    scores = [r.get("scores", r)["score_composed"] for r in records]
    ns = dict(_checkpoint=None, driving_score=scores, success_num=sum(map(route_success, records)))
    exec(_merge_code()[1], ns)
    return {k: v for k, v in ns["merged_data"].items() if k != "_checkpoint"}


@lru_cache(maxsize=1)
def _code():
    classes = {"GameTime", "RouteTimeoutBehavior", "TrafficEventType", "TrafficEvent", "Criterion", "RouteRecord",
               *_CRITERIA, *_SPECIFIC}
    constants = {"PENALTY_VALUE_DICT", "PENALTY_PERC_DICT", "PENALTY_NAME_DICT",
                 "ROUND_DIGITS", "ROUND_DIGITS_SCORE"}
    result = []
    for file, digest in _FILES.items():
        path = _ROOT / file
        source = path.read_text(encoding="utf8")
        if hashlib.sha256(source.encode()).hexdigest() != digest:
            raise RuntimeError(f"Review changed Bench2Drive criteria before execution: {path}")
        body = []
        for node in ast.parse(source, str(path)).body:
            if isinstance(node, ast.ClassDef):
                if node.name in classes:
                    body.append(node)
                elif node.name == "StatisticsManager":
                    body.extend(f for f in node.body if isinstance(f, ast.FunctionDef)
                                and f.name == "compute_route_statistics")
            elif isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in constants:
                body.append(node)
        result.append(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"))
    return result


class Point:
    def __init__(self, x=0, y=0, z=0):
        if hasattr(x, "x"):
            x, y, z = x.x, x.y, x.z
        self.x, self.y, self.z = float(x), float(y), float(z)

    def __sub__(self, p):
        return Point(self.x - p.x, self.y - p.y, self.z - p.z)

    def __add__(self, p):
        return Point(self.x + p.x, self.y + p.y, self.z + p.z)

    def dot(self, p):
        return self.x * p.x + self.y * p.y + self.z * p.z

    def length(self):
        return math.sqrt(self.dot(self))

    def distance(self, p):
        return (self - p).length()


class Pose:
    def __init__(self, xyz, yaw, pitch=0):
        self.location = Point(*xyz)
        self.rotation = NS(yaw=math.degrees(yaw), pitch=math.degrees(pitch))
        self._yaw, self._pitch = yaw, pitch

    def get_forward_vector(self):
        c = math.cos(self._pitch)
        return Point(c * math.cos(self._yaw), c * math.sin(self._yaw), math.sin(self._pitch))

    def transform(self, p):
        if self._pitch:
            raise ValueError("Supply an exact transform for non-planar signal actors")
        c, s = math.cos(self._yaw), math.sin(self._yaw)
        return self.location + Point(c * p.x - s * p.y, s * p.x + c * p.y, p.z)


class _Board(py_trees.blackboard.Blackboard):
    def __init__(self):
        pass  # Do not attach the shared py_trees Borg dictionary.


class _Actors(list):
    def filter(self, pattern):
        if pattern != "vehicle*":
            raise ValueError(pattern)
        return [a for a in self if a.type_id.startswith("vehicle")]


class _Segment:
    """LineString compatibility for the sole 2D segment predicate without GEOS."""
    def __init__(self, points):
        self.a, self.b = points

    def intersection(self, other):
        a, b, c, d = self.a, self.b, other.a, other.b

        def cross(u, v, w):
            return (v[0]-u[0])*(w[1]-u[1]) - (v[1]-u[1])*(w[0]-u[0])

        overlaps = all(max(min(a[i], b[i]), min(c[i], d[i])) <=
                       min(max(a[i], b[i]), max(c[i], d[i])) for i in (0, 1))
        hits = (overlaps and cross(a, b, c)*cross(a, b, d) <= 0 and
                cross(c, d, a)*cross(c, d, b) <= 0)
        return NS(is_empty=not hits)


class B2DCriteria:
    """Single episode. Send a sensor-level ordered contact list, not raw manifold points."""
    def __init__(self, route=None, *, dt=.05, ego_half_length=2.4, map_api=None,
                 signals=(), minimum_speed=False, scenario_name=None, lane_map=None):
        if not (math.isfinite(dt) and dt > 0 and ego_half_length > 0):
            raise ValueError("Invalid tick or ego extent")
        self.frame = None
        self.dt = float(dt)
        self._result = None
        self._terminal_reason = None
        self._route_timer = None
        self._board = _Board()
        self._signals = tuple(signals)
        self._actors = _Actors(self._signals)
        if self._signals and map_api is None:
            raise ValueError("Signals require waypoint topology")
        self._geometry = None
        if any("traffic_light" in s.type_id for s in self._signals):
            try:
                import shapely.geometry
                self._geometry = "shapely"
            except ModuleNotFoundError:
                shapely = NS(geometry=NS(LineString=_Segment))
                self._geometry = "segment_adapter"
        else:
            shapely = None
        provider = NS(get_world=lambda: None, get_map=lambda: map_api,
                      get_all_actors=lambda: self._actors, get_velocity=lambda a: a.speed,
                      get_transform=lambda a: a.get_transform(), get_location=lambda a: a.get_location())
        self._ns = dict(__name__=__name__, math=math, np=np, Enum=Enum, shapely=shapely,
                        py_trees=NS(common=py_trees.common, behaviour=py_trees.behaviour,
                                    blackboard=NS(Blackboard=lambda: self._board)),
                        carla=NS(Location=Point, Vector2D=Point, Vector3D=Point,
                                 LaneType=NS(Driving="Driving", Parking="Parking"),
                                 TrafficLightState=NS(Red="Red", Green="Green")),
                        CarlaDataProvider=provider, datetime=datetime)
        for code in _code():
            exec(code, self._ns)
        self._route = []
        self._length = 0.
        if route is not None:
            samples = np.asarray(route, dtype=float)
            if (samples.ndim != 2 or len(samples) < 2 or samples.shape[1] < 4
                    or not np.isfinite(samples[:, :4]).all()):
                raise ValueError("Expected at least two finite x,y,z,yaw samples")
            self._route = [(Pose(r[:3], r[3], r[8] if len(r) >= 9 else 0.), None) for r in samples]
            self._length = float(np.linalg.norm(np.diff(samples[:, :3], axis=0), axis=1).sum())
            if not self._length:
                raise ValueError("Zero length route")
        elif minimum_speed:
            raise ValueError("Background-speed checkpoints require a route")
        self._map = map_api
        self._lane_map = lane_map
        self._min_speed = minimum_speed
        self.scenario_name = scenario_name
        self._nodes = {}
        self._extras = NS(events=[])
        self._ego = NS(bounding_box=NS(extent=Point(ego_half_length)),
                       get_transform=lambda: self._pose, get_location=lambda: self._pose.location,
                       get_velocity=lambda: self._velocity)

    def _init_nodes(self):
        def add(cls, *args, **kwargs):
            self._nodes[cls] = self._ns[cls](self._ego, *args, **kwargs)

        if self._route:
            add("RouteCompletionTest", self._route)
            if self._lane_map is not None:
                # The original constructor caches both its map and the first
                # ego waypoint. Bind only during construction on this episode's
                # provider. Red-light and STOP nodes retain their existing map.
                provider = self._ns["CarlaDataProvider"]
                previous = provider.get_map
                try:
                    provider.get_map = lambda: self._lane_map
                    add("OutsideRouteLanesTest", self._route)
                finally:
                    provider.get_map = previous
            elif self._map is not None:
                add("OutsideRouteLanesTest", self._route)
        add("CollisionTest")
        if self._geometry:
            # A frozen world export can supply CARLA's measured stop waypoints
            # directly, avoiding a second reconstruction on a sampled road.
            measured = [s for s in self._signals if hasattr(s, "stop_waypoints")]
            self._actors[:] = [s for s in self._signals if not hasattr(s, "stop_waypoints")]
            add("RunningRedLightTest")
            self._actors[:] = self._signals
            for actor in measured:
                center = actor.get_transform().transform(actor.trigger_volume.location)
                self._nodes["RunningRedLightTest"]._list_traffic_lights.append(
                    (actor, center, actor.stop_waypoints))
        if any("traffic.stop" in s.type_id for s in self._signals):
            add("RunningStopTest")
        if self._min_speed:
            add("MinimumSpeedRouteTest", self._route, checkpoints=20, name="MinSpeedTest")
        if self._route:
            add("InRouteTest", self._route, offroad_max=30, terminate_on_failure=True)
        add("ActorBlockedTest", min_speed=.1, max_time=60., terminate_on_failure=True,
            name="AgentBlockedTest")

    @property
    def terminal_reason(self):
        """First terminal observation. The caller owns stopping or replay continuation."""
        return self._terminal_reason

    def step(self, ego_xyz, speed, yaw, contacts=(), *, frame=None, background_speeds=(),
             blocked_active=None, velocity_xyz=None, wrong_direction_active=None,
             scenario_timeout=None, scenario_name=None, emergency_pose=None,
             collision_speed=None, collision_xyz=None, route_limit_kmh=None):
        """Return names of newly appended events. A mutable aggregate appears only once."""
        if self._result is not None:
            raise RuntimeError("Episode was finalized")
        if frame is None:
            frame = 1 if self.frame is None else self.frame + 1
        if frame < 0 or int(frame) != frame or (self.frame is not None and frame <= self.frame):
            raise ValueError("Frame must increase")
        if not all(map(math.isfinite, (*ego_xyz, speed, yaw))) or speed < 0:
            raise ValueError("Supply finite CARLA pose and nonnegative speed (m/s)")
        if collision_speed is not None and (not math.isfinite(collision_speed) or collision_speed < 0):
            raise ValueError("Invalid cached speed")
        if collision_xyz is not None and (len(collision_xyz) != 3 or not all(map(math.isfinite, collision_xyz))):
            raise ValueError("Invalid cached location")
        self.frame = int(frame)
        self._ns["GameTime"].on_carla_tick(NS(frame=self.frame, delta_seconds=self.dt,
                                             elapsed_seconds=self.frame*self.dt))
        self._pose = Pose(ego_xyz, yaw)
        self._ego.speed = float(speed)
        self._velocity = (Point(*velocity_xyz) if velocity_xyz is not None else
                          Point(speed * math.cos(yaw), speed * math.sin(yaw)))
        if not self._nodes:
            self._init_nodes()
        # The leaderboard timeout is a sibling of the criteria, not an
        # infraction node. Only use it with live get_speed_limit readings.
        if route_limit_kmh is not None and self._route:
            if not math.isfinite(route_limit_kmh) or route_limit_kmh <= 0:
                raise ValueError("RouteTimeoutBehavior requires a positive speed limit")
            self._ego.limit_kmh = float(route_limit_kmh)
            if self._route_timer is None:
                self._ego.get_speed_limit = lambda: self._ego.limit_kmh
                self._route_timer = self._ns["RouteTimeoutBehavior"](self._ego, self._route)
                self._route_timer.initialise()
            self._route_timer.update()
        if self._min_speed:
            self._actors[:] = self._signals
            self._actors.extend(NS(type_id="vehicle.background", speed=float(v),
                                   attributes={"role_name": "background"}) for v in background_speeds)
        if blocked_active is not None:
            self._board.set("AC_SwitchActorBlockedTest", bool(blocked_active), overwrite=True)
        if wrong_direction_active is not None:
            self._board.set("AC_SwitchWrongDirectionTest", bool(wrong_direction_active), overwrite=True)
        if scenario_timeout is not None:
            key = scenario_name or self.scenario_name
            if not key or (self.scenario_name and self.scenario_name != key):
                raise ValueError("Scenario timeout requires one consistent scenario name")
            self.scenario_name = key
            if "ScenarioTimeoutTest" not in self._nodes:
                self._nodes["ScenarioTimeoutTest"] = self._ns["ScenarioTimeoutTest"](self._ego, key)
            self._board.set("ScenarioTimeout_" + key, bool(scenario_timeout), overwrite=True)
        if emergency_pose is not None:
            self._emergency = Pose(emergency_pose[:3], emergency_pose[3])
            if "YieldToEmergencyVehicleTest" not in self._nodes:
                actor = NS(get_location=lambda: self._emergency.location,
                           get_transform=lambda: self._emergency)
                self._nodes["YieldToEmergencyVehicleTest"] = self._ns["YieldToEmergencyVehicleTest"](
                    self._ego, actor)
        emitted = []
        for name, node in self._nodes.items():
            if name == "YieldToEmergencyVehicleTest" and emergency_pose is None:
                continue  # Preserve last valid judgement after the EV despawns.
            start = len(node.events)
            if name == "CollisionTest":
                # Sensor delivery can precede CarlaDataProvider's next tick.
                current = self._ego.speed, self._pose.location
                try:
                    if collision_speed is not None:
                        self._ego.speed = float(collision_speed)
                    if collision_xyz is not None:
                        self._pose.location = Point(*collision_xyz)
                    for contact in contacts:
                        actor = NS(type_id=str(contact["type_id"]), id=int(contact["id"]))
                        node._count_collisions(NS(other_actor=actor))
                finally:
                    self._ego.speed, self._pose.location = current
            if not (name == "ActorBlockedTest" and node.test_status == "FAILURE"):
                node.update()
            emitted.extend(e.get_type().name for e in node.events[start:])
        if self._terminal_reason is None:
            for name, status, reason in (("InRouteTest", "FAILURE", "ROUTE_DEVIATION"),
                                         ("ActorBlockedTest", "FAILURE", "VEHICLE_BLOCKED"),
                                         ("RouteCompletionTest", "SUCCESS", "ROUTE_COMPLETED")):
                if name in self._nodes and self._nodes[name].test_status == status:
                    self._terminal_reason = reason
                    break
        if self._terminal_reason is None and self._route_timer is not None and self._route_timer.timeout:
            self._terminal_reason = "ROUTE_TIMEOUT"
        return emitted

    def add_event(self, event_type, *, percentage=None, message=""):
        """Import an already judged event, e.g. a scenario-specific timeout."""
        if self.frame is None or self._result is not None:
            raise RuntimeError("External events need an active frame")
        kind = self._ns["TrafficEventType"][event_type]
        if kind not in self._ns["PENALTY_NAME_DICT"]:
            raise ValueError(event_type)
        data = {}
        if kind in self._ns["PENALTY_PERC_DICT"]:
            if percentage is None or not math.isfinite(percentage) or percentage < 0:
                raise ValueError("Missing or invalid percentage")
            data["percentage"] = float(percentage)
        self._extras.events.append(self._ns["TrafficEvent"](kind, self.frame, message or event_type, data))

    def result(self, *, route_timeout=False, failure_message=""):
        """Terminate once and return the local leaderboard's route record plus coverage."""
        if self._result is not None:
            return self._result
        if not self._nodes:
            raise RuntimeError("Feed the first frame before scoring")
        route_timeout = route_timeout or self._terminal_reason == "ROUTE_TIMEOUT"
        for node in self._nodes.values():
            node.terminate(py_trees.common.Status.INVALID)
        nodes = [*self._nodes.values(), self._extras]
        record = self._ns["RouteRecord"]()
        manager = NS(_results=NS(checkpoint=NS(records=[record])), _route_length=self._length,
                     _scenario=NS(timeout_node=NS(timeout=bool(route_timeout)), get_criteria=lambda: nodes))
        self._ns["compute_route_statistics"](manager, 0, duration_time_game=self._ns["GameTime"].get_time(),
                                              failure_message=failure_message)
        events = []
        for name, node in [*self._nodes.items(), ("external", self._extras)]:
            for event in node.events:
                detail = dict(type=event.get_type().name, frame=event.get_frame(),
                              message=event.get_message(), source=name)
                data = event.get_dict() or {}
                if "other_actor" in data:
                    detail.update(id=data["other_actor"].id, type_id=data["other_actor"].type_id)
                if "location" in data:
                    p = data["location"]
                    detail["location"] = [float(p.x), float(p.y), float(p.z)]
                for key in ("percentage", "route_completed", "distance", "id"):
                    if key in data:
                        detail[key] = int(data[key]) if key == "id" else float(data[key])
                events.append(detail)
        self._result = dict(**record.scores, status=record.status, infractions=record.infractions,
                            success=route_success(vars(record)),
                            terminal_reason=self.terminal_reason,
                            num_infractions=record.num_infractions, meta=record.meta,
                            collision_actual_value=self._nodes["CollisionTest"].actual_value,
                            events=sorted(events, key=lambda e: e["frame"]),
                            enabled=list(self._nodes), disabled=[n for n in _CRITERIA if n not in self._nodes],
                            scenario_criteria=[n for n in _SPECIFIC if n in self._nodes],
                            signal_geometry=self._geometry)
        return self._result
