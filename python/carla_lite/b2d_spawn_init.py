"""Rebind scenario startup draws before building the cached ScenarioRunner tree.

The caller supplies CDP's already initialized RandomState. No tick, replay or
spawn-point permutation is performed here. Cached transforms and actor slots
remain unchanged. Scenario models use the complete library, not the subset
supported by background physics.
"""
import ast
from functools import lru_cache
import hashlib
import json
from types import SimpleNamespace

from .b2d_blueprints import ROOT, scenario_creator

SOURCES = {
    "HighwayCutIn": ("highway_cut_in", "933d6e29cb76cfaf678b5a380cc0f612c80fe9bfc558c9095d402211b727da10"),
    "BaseVehicleTurning": ("object_crash_intersection", "f8ac8974d5c8d9608717e3929882422788016da15c6f2d9e15ddab525c4d19a7"),
    "YieldToEmergencyVehicle": ("yield_to_emergency_vehicle", "b9f2250c4599367f5b02959599381a517d104e461b8db36c03416fd3639ef619"),
    "ParkingExit": ("parking_exit", "f02d10118b1aefb34357c36371d8d79a4b98cebe6d787ad15e6ba60e6d6058d8"),
    "BlockedIntersection": ("blocked_intersection", "7f064a5064ca1106908b829512f44cf5513414f980ea4c2104422ec3261e2f5c"),
    "ControlLoss": ("control_loss", "2d248647e07204a61e76784471887e8a00fd8a6930383455da37bc661f72abfa"),
    "StaticCutIn": ("cut_in_with_static_vehicle", "ea621c4713e055ec93042170f47208349b0f725457a5f1539ad032785f59dccf"),
    "HazardAtSideLane": ("route_obstacles", "ea604c66d461744cbb26100c4bae428d6831afeeef41f79e64f590535f2d0842"),
    "VehicleOpensDoorTwoWays": ("vehicle_opens_door", "d8d9a38a3db6926cae554d780e3b74a4ce99242ca1ed5154645619cd773618e6"),
    "OppositeVehicleJunction": ("opposite_vehicle_taking_priority", "f3bc67f6f21c846b4af45c39f450c6a17ef358dab000b7c59707f85dc1d46388"),
}
SOURCES["Accident"] = SOURCES["ParkedObstacle"] = SOURCES["HazardAtSideLane"]
BASE = {"AccidentTwoWays": "Accident", "ParkedObstacleTwoWays": "ParkedObstacle",
        "HazardAtSideLaneTwoWays": "HazardAtSideLane",
        "VehicleTurningRoute": "BaseVehicleTurning",
        "OppositeVehicleRunningRedLight": "OppositeVehicleJunction",
        "OppositeVehicleTakingPriority": "OppositeVehicleJunction"}


@lru_cache(None)
def _init(name):
    file, digest = SOURCES[name]
    path = ROOT/"scenarios"/(file+".py")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError(f"Unexpected Bench2Drive revision: {path}")
    cls = next(n for n in ast.parse(raw, filename=str(path)).body
               if isinstance(n, ast.ClassDef) and n.name == name)
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    constants = {}
    if name=="StaticCutIn":
        # The cached behavior tree starts after _initialize_actors. Retain
        # the original brake + throttle command issued while underground.
        command,=(n for n in methods["_initialize_actors"].body if isinstance(n,ast.Expr)
                  and isinstance(n.value,ast.Call)
                  and ast.unparse(n.value.func)=="self._adversary_actor.apply_control")
        constants["prime"]=compile(ast.Module(body=[command],type_ignores=[]),str(path),"exec")
    # Read the actual request_new_actor filters, including role names. The
    # cached actor slots preserve request order but omit the keyword arguments.
    if name in ("HighwayCutIn", "BaseVehicleTurning"):
        call, = (n for n in ast.walk(methods["_initialize_actors"]) if isinstance(n, ast.Call)
                 and ast.unparse(n.func) == "CarlaDataProvider.request_new_actor")
        constants["single_model"] = ast.literal_eval(call.args[0])
        constants["request"] = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    if name in ("Accident","ParkedObstacle","VehicleOpensDoorTwoWays","OppositeVehicleJunction",
                "BlockedIntersection","YieldToEmergencyVehicle"):
        fn = methods.get("_spawn_obstacle", methods["_initialize_actors"])
        call, = (n for n in ast.walk(fn) if isinstance(n, ast.Call) and
                 getattr(n.func, "attr", "") == "request_new_actor" and
                 any(k.arg == "attribute_filter" for k in n.keywords))
        constants["request"] = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    for stmt in methods["__init__"].body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Attribute):
            attr = stmt.targets[0].attr
            if attr in ("_attributes", "_bp_attributes", "_front_vehicles", "_back_vehicles", "_bicycle_bps",
                        "_throttle_mean", "_throttle_std", "_steer_mean", "_steer_std"):
                constants[attr] = ast.literal_eval(stmt.value)
    if name == "ControlLoss":
        env = {}
        fn = methods["_get_noise_parameters"]
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
        constants["noise"] = env[fn.name]
    if name == "ParkingExit":
        enable, = (n for n in ast.walk(methods["_initialize_actors"]) if isinstance(n, ast.Call)
                   and getattr(n.func,"attr","")=="update_vehicle_lights"
                   and ast.unparse(n.args[0])=="actor_side")
        constants["side_lights"]=ast.literal_eval(enable.args[1])
        constants["requests"]=[{k.arg:(constants["_bp_attributes"] if k.arg=="attribute_filter"
                              else ast.literal_eval(k.value)) for k in call.keywords}
             for call in sorted(ast.walk(methods["_initialize_actors"]),key=lambda n:getattr(n,"lineno",0))
             if isinstance(call,ast.Call) and getattr(call.func,"attr","")=="request_new_actor"]
    if name in ("VehicleOpensDoorTwoWays","ParkingExit"):
        from .b2d_native import _Vec
        env = {"carla": SimpleNamespace(Location=_Vec)}
        fn = methods["_get_displaced_location"]
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), env)
        constants["displace"] = env[fn.name]
    return SimpleNamespace(**constants)


def place_door_car(runtime, actor, row):
    """Re-evaluate the source on the parking lane with the chosen car's real width."""
    from .b2d_behavior_host import Waypoint
    door, = (n._vehicle_door for n in runtime.tree.iterate() if type(n).__name__=="OpenVehicleDoor")
    # VehicleOpensDoorTwoWays._create_behavior: left parking opens FR, right opens FL.
    side = SimpleNamespace(_direction={0:"right", 1:"left"}[int(door)])
    actor.transform.location = _init(runtime.name).displace(side,actor,Waypoint(row,runtime.world))


def place_parking_cars(runtime,parking):
    from .b2d_behavior_host import Waypoint
    side=SimpleNamespace(_direction=parking["direction"])
    original=_init(runtime.name)
    fn=original.displace
    # ParkingExit._initialize_actors requests front, behind, then side.
    # Keep both the CDP spawn transforms and the subsequent set_location
    # commands. The positions in the behaviour cache already reflect moves.
    if len(original.requests)!=3 or len(parking["lanes"])!=3:
        raise ValueError("Unexpected ParkingExit request sequence")
    runtime.parking_spawn={}
    for key,row in enumerate(parking["lanes"]):
        actor=runtime.world.actors[key]
        if key:runtime.parking_spawn[key]=tuple(row[:6])
        actor.transform.location=fn(side,actor,Waypoint(row,runtime.world))
    p=runtime.ego.get_location()
    runtime.start_pose=(p.x,p.y,p.z,runtime.start_pose[3])


def _noise_nodes(node):
    if node[0] == "AddNoiseToRouteEgo":
        yield node[1]
    for child in node[3]:
        yield from _noise_nodes(child)


@lru_cache(1)
def _factory_catalog():
    # ActorBlueprintFunctionLibrary::MakeVehicleDefinition exposes these as
    # Int and Bool. Keep the measured filter order, never sort by factory ID.
    from .fleet_models import catalog, ROOT as assets
    result = []
    for model in catalog()["catalog"]["catalog"]:
        raw = json.loads((assets/model["id"]/"vehicle.json").read_bytes())
        if raw["blueprint"] != model["id"]:
            raise ValueError("Vehicle factory identity mismatch")
        f = raw["factory"]
        result.append(dict(model, generation=f["Generation"], has_dynamic_doors=f["HasDynamicDoors"]))
    return result


def _vehicle_creator(rows, rng, vehicle_order):
    """Use a target client's vehicle.* order only for that exact filter."""
    default = scenario_creator(rows, rng)
    if vehicle_order is None:
        return default
    order = tuple(vehicle_order)
    by_id = {row["id"]: row for row in rows}
    if len(order) != len(rows) or len(by_id) != len(rows) or set(order) != set(by_id):
        raise ValueError("Expected the complete original vehicle blueprint permutation")
    # BlueprintLibrary::Filter constructs a separate unordered_map per pattern.
    # Both creators run the original CDP code and share the same RNG, including
    # paint draws. Constructing them performs no draws or spawn-point shuffle.
    target = scenario_creator([by_id[key] for key in order], rng)

    def create(model, *args, **kwargs):
        fn = target if model == "vehicle.*" else default
        return fn(model, *args, **kwargs)

    return create


def prepare(data, rng, *, walker_filter_order=None, vehicle_order=None):
    """Apply the source's pre-tree and tree-construction draws in place, once."""
    from . import decision_walkers
    if data["scenario"] in decision_walkers.SCENARIOS:
        return decision_walkers.prepare(data, rng, filter_order=walker_filter_order,
                                        vehicle_order=vehicle_order)
    name = BASE.get(data["scenario"], data["scenario"])
    if name=="ParkingCutIn" and rng is not None:
        from .b2d_parking_agent import prepare as prepare_parking
        return prepare_parking(data, rng, vehicle_order=vehicle_order)
    if rng is None or name not in SOURCES:
        return
    init = _init(name)
    if name == "ControlLoss":
        # Non-randomized debris uses a fixed prop without a color choice.
        nodes = list(_noise_nodes(data["tree"]))
        if len(nodes) != 3 or any(len(args) != 5 for args in nodes):
            raise ValueError("Unexpected ControlLoss noise slots")
        owner = SimpleNamespace(_rng=rng, **vars(init))
        for args in nodes:
            args[1:] = init.noise(owner)
        return

    from .fleet_models import catalog
    rows = (_factory_catalog() if hasattr(init, "request") or hasattr(init, "requests")
            else catalog()["catalog"]["catalog"])
    create = _vehicle_creator(rows, rng, vehicle_order)
    actors = data["actors"][1:]
    if hasattr(init, "single_model"):
        # CDP chooses paint even for a fixed bicycle.
        # The cache identifies a successful request, not failed spawn attempts.
        if len(actors) != 1 or actors[0][0] != init.single_model:
            raise ValueError(f"Unexpected {name} actor request")
        actors[0][0] = create(init.single_model, **init.request).id
    elif name=="ParkingExit":
        for actor,kwargs in zip(actors,init.requests,strict=True):
            actor[0]=create(actor[0],**kwargs).id
    elif hasattr(init, "request"):
        for actor in actors:
            if actor[0].startswith("static."):
                continue
            # The fixed police model is requested without a filter, but it
            # still consumes its original CDP color choice before the wrecks.
            actor[0] = create(actor[0], **(init.request if "*" in actor[0] else {})).id
    elif name == "StaticCutIn":
        if len(actors) != init._back_vehicles + 1 + init._front_vehicles or any(
                actor[0] != "vehicle.*" for actor in actors):
            raise ValueError("Unexpected StaticCutIn actor slots")
        # Back blockers, adversary, front blockers in original creation order.
        for actor in actors:
            actor[0] = create("vehicle.*", "scenario", attribute_filter=init._attributes).id
    else:
        if len(actors) != 2 or any(actor[0] not in init._bicycle_bps for actor in actors):
            raise ValueError("Unexpected HazardAtSideLane bicycle slots")
        for actor in actors:
            # CDP also draws the paint color before the next bicycle selection.
            actor[0] = create(rng.choice(init._bicycle_bps)).id
