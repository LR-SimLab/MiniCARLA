"""Single-world CARLA 0.9.15 / Bench2Drive JSON worker for decision observations.

Launch under the Python interpreter with LibCarla and the original scenario
sources. The parent owns the encoder. The worker owns ticks on a dedicated
server, executes no policy and creates no rendering sensors.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import threading
import traceback
from types import SimpleNamespace
import xml.etree.ElementTree as ET


def _route_config(route_id, route_spec=None):
    from b2d_stock_plan import OUT, XML
    from leaderboard.utils import route_parser
    # Keep the stock route parser unchanged, including its legacy getchildren().
    if route_parser.ET is ET and not hasattr(ET.Element, "getchildren"):
        class RouteElement(ET.Element):
            def getchildren(self):
                return list(self)

        def parse_route_xml(source):
            builder = ET.TreeBuilder(element_factory=RouteElement)
            return ET.parse(source, parser=ET.XMLParser(target=builder))
        route_parser.ET = SimpleNamespace(parse=parse_route_xml)
    plan = json.loads((OUT / "plan.json").read_bytes())
    if hashlib.sha256(XML.read_bytes()).hexdigest() != plan["xml"]:
        raise ValueError("Bench2Drive route XML changed")
    if not route_id.isascii() or not route_id.isdecimal():
        raise ValueError(f"Invalid Bench2Drive route ID {route_id!r}")
    if route_spec is not None and route_spec.get("id") != route_id:
        raise ValueError("Route spec does not match requested route")
    rows = [r for r in plan["routes"] if r["id"] == route_id]
    if rows:
        row, = rows
        if route_spec is not None and any(route_spec[k] != row[k] for k in
                                          ("town", "scenario", "xodr", "route_sha256")):
            raise ValueError("Route spec and stock plan disagree")
    elif route_spec is not None:
        row = route_spec
    else:
        raise ValueError(f"Route {route_id} outside stock plan requires route_spec")
    configs = route_parser.RouteParser.parse_routes_file(str(XML), route_id)
    if len(configs) != 1:
        raise ValueError(f"Expected exactly one route {route_id} in Bench2Drive XML")
    cfg, = configs
    if cfg.town != row["town"] or cfg.scenario_configs[0].type != row["scenario"]:
        raise ValueError("Route and stock plan disagree")
    return row, cfg, plan["xml"]


_EVALUATOR = Path(__file__).resolve().parents[1]/".sources/Bench2Drive/leaderboard/leaderboard/leaderboard_evaluator.py"
_EVALUATOR_SHA = "40f7404b97cd2570e1d4cee733a232787f366fb7763510286d04c114dceb8bbd"


def _load_route_world(client, tm, provider, town, port):
    """Use the exact evaluator method in isolation from its process launcher."""
    from carla_lite.b2d_behavior import code
    ns = {"CarlaDataProvider": provider}
    exec(code(_EVALUATOR, _EVALUATOR_SHA, {"_load_and_wait_for_world"}, "LeaderboardEvaluator"), ns)
    host = SimpleNamespace(client=client, traffic_manager=tm)
    args = SimpleNamespace(traffic_manager_port=port, traffic_manager_seed=0)
    ns["_load_and_wait_for_world"](host, args, town)
    return host.world


def _connect(stack, args):
    import carla
    client = carla.Client(args.host, args.port, 2)
    client.set_timeout(60.)
    versions = (client.get_server_version(), client.get_client_version())
    if not all(v.startswith("0.9.15") for v in versions):
        raise RuntimeError(f"Expected CARLA 0.9.15, found {versions}")
    world = client.get_world()
    if any(a.type_id.startswith(("vehicle.", "walker.", "sensor."))
           for a in world.get_actors()):
        raise RuntimeError("Expected an empty dedicated CARLA world")
    previous = world.get_settings()
    params = dict(synchronous_mode=True, no_rendering_mode=True, fixed_delta_seconds=.05,
                  substepping=True, max_substeps=10, max_substep_delta_time=.01,
                  tile_stream_distance=650., actor_active_distance=650.)

    def apply(w):
        settings = w.get_settings()
        for key, value in params.items():
            setattr(settings, key, value)
        w.apply_settings(settings)

    stack.callback(lambda: client.get_world().apply_settings(previous))
    apply(world)
    tm = client.get_trafficmanager(args.tm_port)
    tm.set_synchronous_mode(True)
    stack.callback(tm.set_synchronous_mode, False)
    tm.set_hybrid_physics_mode(True)
    return SimpleNamespace(client=client, tm=tm, versions=versions, params=params)


def _world(stack, session, town, port, provider):
    stack.callback(provider.cleanup)
    # LeaderboardEvaluator reloads even when a route repeats in the same
    # town, then initializes CDP and re-seeds TM before the first tick.
    world = _load_route_world(session.client, session.tm, provider, town, port)
    settings = world.get_settings()
    if world.get_map().name.split("/")[-1] != town or any(
            not math.isclose(getattr(settings, k), v, abs_tol=1e-6)
            for k, v in session.params.items()):
        raise RuntimeError("Incorrect CARLA map, sim clock or rendering settings")
    return world


class Collisions:
    """Keep the actual sensor frame. Tick completion is not a sensor barrier."""
    def __init__(self):
        self.lock = threading.Lock()
        self.hit = threading.Event()
        self.events = {}

    def __call__(self, event):
        p = event.normal_impulse
        item = dict(frame=event.frame, id=event.other_actor.id, type_id=event.other_actor.type_id,
                    normal_impulse=[p.x, p.y, p.z], impulse_Ns=math.hypot(p.x, p.y, p.z))
        with self.lock:
            self.events.setdefault((item["frame"], item["id"]), item)
            self.hit.set()

    def read(self):
        with self.lock:
            return [self.events[k] for k in sorted(self.events)]


class Episode:
    def __init__(self, args, stack, session, route_spec=None):
        import carla
        import numpy as np
        import py_trees
        from leaderboard.scenarios.route_scenario import RouteScenario
        from srunner.scenariomanager.carla_data_provider import CarlaDataProvider as CDP
        from srunner.scenariomanager.timer import GameTime
        from srunner.scenarios.background_activity import BackgroundBehavior
        from carla_lite.decision_live_snapshot import collect_frame

        self.carla, self.np, self.trees = carla, np, py_trees
        self.cdp, self.clock, self.collect = CDP, GameTime, collect_frame
        random.seed(0)
        np.random.seed(0)
        row, cfg, xml_digest = _route_config(args.route, route_spec)
        self.client, self.tm, versions = session.client, session.tm, session.versions
        GameTime.restart()
        self.world = _world(stack, session, cfg.town, args.tm_port, CDP)
        w = self.world
        reset_frame = w.get_snapshot().frame
        road = CDP.get_map()
        from fleet_catalog import build_catalog
        vehicle_catalog = build_catalog(w)
        xodr = hashlib.sha256(road.to_opendrive().encode()).hexdigest()
        # Observe original spawn timing without replacing any scenario logic.
        original = CDP.request_new_actor
        birth = {}

        def watch(*argv, **kwargs):
            if kwargs.get("rolename") == "hero":
                p, r = argv[1].location, argv[1].rotation
                birth.update(before=w.get_snapshot().frame, requested=[p.x, p.y, p.z],
                             rotation=[r.pitch, r.yaw, r.roll])
            return original(*argv, **kwargs)

        CDP.request_new_actor = staticmethod(watch)
        try:
            s = self.scenario = RouteScenario(world=w, config=cfg, debug_mode=0)
        finally:
            CDP.request_new_actor = staticmethod(original)
        stack.callback(s.remove_all_actors)
        stack.callback(s.terminate)
        self.hero, = s.ego_vehicles
        self.child, = s.list_scenarios
        if self.child.__class__.__name__ != row["scenario"] or not birth:
            raise RuntimeError("Unexpected scenario or missing hero spawn")
        self.bg, = [x for x in s.behavior_node.children if isinstance(x, BackgroundBehavior)]
        self.collisions = Collisions()
        sensor = w.spawn_actor(w.get_blueprint_library().find("sensor.other.collision"),
                               carla.Transform(), attach_to=self.hero)
        stack.callback(sensor.destroy)
        sensor.listen(self.collisions)
        stack.callback(sensor.stop)
        self.route = np.asarray(row["route"])
        start = s.route[0][0].location
        if math.dist(self.route[0, :2], [start.x, start.y]) > .1:
            raise ValueError("Stock route origin diverges from Mini route")
        self.driver = None
        if args.suggest_pid:
            from agents.navigation.controller import VehiclePIDController
            self.driver = VehiclePIDController(
                self.hero, args_lateral=dict(K_P=1.95, K_I=.05, K_D=.2, dt=.05),
                args_longitudinal=dict(K_P=1., K_I=.05, K_D=0., dt=.05))
        setup = w.get_snapshot().frame - birth["before"]
        while w.get_snapshot().frame - birth["before"] < 13:
            w.tick(30.)
        self.first = w.get_snapshot().frame
        lamps = w.get_actors().filter("traffic.traffic_light*")
        self.signal_ids = {t.id: str(t.get_opendrive_id()) for t in lamps}
        self.meta = dict(id=args.route, scenario=row["scenario"], town=cfg.town,
                         map=road.name, hero=self.hero.id, reset_frame=reset_frame,
                         first_frame=self.first, setup_ticks=setup, birth=birth,
                         settle=self.first - birth["before"], stock_route_len=len(s.route),
                         route_sha256=row["route_sha256"], xml=xml_digest,
                         server=versions[0], client=versions[1], server_xodr_sha256=xodr,
                         expected_xodr_sha256=row["xodr"], xodr_match=xodr == row["xodr"],
                         signal_ids=self.signal_ids, seed=0, no_rendering_mode=True,
                         vehicle_catalog=vehicle_catalog, evaluator_sha256=_EVALUATOR_SHA,
                         dt=.05, max_substep_delta_time=.01, max_substeps=10)
        self.board = py_trees.blackboard.Blackboard()
        self.criteria = s.get_criteria()
        self.counts = {}
        self.i, self.active, self.reason = 0, False, None

    def _suggest(self, snap):
        tr = snap.find(self.hero.id)
        p, v = tr.get_transform().location, tr.get_velocity()
        np, route = self.np, self.route
        n = int(np.argmin(np.sum((route[:, :3] - [p.x, p.y, p.z]) ** 2, axis=1)))
        goal = n
        lead = 3. + .5 * math.hypot(v.x, v.y)
        while goal < len(route)-1 and math.dist(route[goal, :2], [p.x, p.y]) < lead:
            goal += 1
        target = self.carla.Transform(self.carla.Location(*map(float, route[goal, :3])))
        control = self.driver.run_step(15., SimpleNamespace(transform=target))
        return [control.steer, control.throttle, control.brake]

    def observe(self):
        snap = self.world.get_snapshot()
        if snap.frame != self.first + self.i:
            raise RuntimeError(f"Nonconsecutive tick {snap.frame}, expected {self.first+self.i}")
        self.clock.on_carla_tick(snap.timestamp)
        self.cdp.on_carla_tick()
        frame = self.collect(self.world, self.hero, snap,
                             background_ids={a.id for a in self.bg._all_actors},
                             signal_ids=self.signal_ids)
        command = self._suggest(snap) if self.driver is not None else None
        violations = []
        for criterion in self.criteria:
            events = getattr(criterion, "events", ())
            for event in events[self.counts.get(id(criterion), 0):]:
                label = event.get_type().name
                if label not in ("ROUTE_COMPLETION", "ROUTE_COMPLETED"):
                    violations.append(label)
            self.counts[id(criterion)] = len(events)
        self.collisions.hit.wait(.012)
        hits = self.collisions.read()
        if hits:
            self.reason = "contact"
        frame.update(i=self.i, frame=snap.frame, hero_id=self.hero.id,
                     active=self.active, active_source_i=self.i-1, command=command,
                     hits=hits, reason=self.reason, infractions=violations)
        if not self.i:
            frame["meta"] = self.meta
        return frame

    def step(self, values):
        if self.reason:
            raise RuntimeError("Reset after a terminal observation")
        steer, throttle, brake = map(float, values)
        if not (-1 <= steer <= 1 and 0 <= throttle <= 1 and 0 <= brake <= 1):
            raise ValueError("Expected finite CARLA [steer, throttle, brake]")
        if self.collisions.hit.is_set():
            raise RuntimeError(f"Late sensor contact before next action: {self.collisions.read()}")
        action = self.carla.VehicleControl(steer=steer, throttle=throttle, brake=brake)
        self.hero.apply_control(action)
        self.board.set("AV_control", action, overwrite=True)
        tree = self.scenario.scenario_tree
        tree.tick_once()
        self.active |= bool(self.board.get(self.child.config.route_var_name))
        if self.i == 0:
            self.scenario.spawn_parked_vehicles(self.hero)
        if tree.status != self.trees.common.Status.RUNNING:
            self.reason = str(tree.status)
        self.world.tick(30.)
        self.i += 1
        return self.observe()


def serve(reply):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tm-port", type=int, required=True)
    parser.add_argument("--route", required=True)
    parser.add_argument("--suggest-pid", action="store_true",
                        help="Return a suggested stock PID action for paired tests only")
    args = parser.parse_args()
    episode = None
    # LeaderboardEvaluator owns one client and one TM throughout the route
    # loop. LibCarla shares its TrafficManager by port within this process.
    # Only the scenario, CDP and sensors belong to the per-route stack.
    session = None
    with ExitStack() as lifetime, ExitStack() as stack:
        for line in sys.stdin:
            request = json.loads(line)
            op = request["op"]
            if op == "close":
                return
            if op == "reset":
                if episode is not None:
                    stack.close()
                    episode = None
                if session is None:
                    session = _connect(lifetime, args)
                episode = Episode(args, stack, session, request.get("route_spec"))
                item = episode.observe()
            elif op == "step" and episode is not None:
                item = episode.step(request["action"])
            else:
                raise ValueError("Expected reset before step, or close")
            reply.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
            reply.flush()


if __name__ == "__main__":
    with os.fdopen(os.dup(1), "w", encoding="utf8") as pipe:
        os.dup2(2, 1)
        try:
            serve(pipe)
        except Exception:
            pipe.write(json.dumps({"error": traceback.format_exc()}) + "\n")
            pipe.flush()
            raise
