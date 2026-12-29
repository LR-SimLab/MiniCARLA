"""CARLA walker metadata, planar walking and Bench2Drive actor creation.

Movement is restricted to grounded, unobstructed walking. Neither the
CharacterMovement sweep, skeletal animation nor physical contact is modeled here.
"""
import ast
from ctypes import c_float
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace


CATALOG = Path(__file__).resolve().parents[2] / "data/decision-walkers.json"
SCENARIOS = {
    "VehicleTurningRoutePedestrian": "object_crash_intersection",
    "PedestrianCrossing": "pedestrian_crossing",
    "DynamicObjectCrossing": "object_crash_vehicle",
    "ParkingCrossingPedestrian": "object_crash_vehicle",
}
SHA = {
    "pedestrian_crossing": "a7db88292197ecc09d3cc6e2405ed9e3495ffcdd0a9906a68e60fae1d7c9a3d8",
    "object_crash_vehicle": "36c8e44cfb852c8831747df4e0da1b92056ce05c57abbe3430cb770909344c91",
    "object_crash_intersection": "f8ac8974d5c8d9608717e3929882422788016da15c6f2d9e15ddab525c4d19a7",
}


@lru_cache(1)
def reconstructed_order():
    """C++-checked 0.9.15 Win64 BlueprintLibrary order, separate from factory order."""
    path=CATALOG.with_name("decision-blueprint-order.json")
    if not path.is_file():
        return None
    report=json.loads(path.read_bytes())
    from .fleet_models import catalog as vehicle_catalog
    vehicles=[r["id"] for r in vehicle_catalog()["catalog"]["catalog"]]
    if (report["schema"]!=1 or report["source"]!="carla_0915_msvc_x64_reconstruction" or
            not report["cooked_checked"] or not report["native_checked"] or
            report["vehicle_matches"]!=41 or report["vehicle_filter_order"]!=vehicles or
            report["walker_count"]!=51 or report["walker_measured"]):
        raise ValueError("Wrong native BlueprintLibrary order")
    return tuple(report["walker_filter_order"])


@lru_cache(1)
def catalog():
    data = json.loads(CATALOG.read_bytes())
    keys = {f"walker.pedestrian.{i:04d}" for i in range(1, 52)}
    if (data["schema"] != 1 or set(data["walkers"]) != keys
            or len(data["factory_order"]) != len(keys) or set(data["factory_order"]) != keys
            or data["controller_max_walk_speed_cm_s"] != 4096):
        raise ValueError("Expected complete CARLA 0.9.15 compact walker catalog")
    for row in data["walkers"].values():
        if not (0 < row["radius_cm"] <= row["half_height_cm"] < 200
                and 0 < row["acceleration_cm_s2"] < math.inf
                and 0 <= row["braking_cm_s2"] < math.inf):
            raise ValueError("Invalid walker capsule or movement limits")
    return data


def capsule(type_id):
    """Return radius and half-height in metres, centered at actor location."""
    row = catalog()["walkers"][type_id]
    return row["radius_cm"] * .01, row["half_height_cm"] * .01


# CARLA UE 4.26, Engine/Private/Components, Git blob identifiers.
MOVEMENT_SOURCES = {
    "CharacterMovementComponent.cpp": "9e2ed0f5c3eedc5ea2481ef591d6696881a95f76",
    "MovementComponent.cpp": "4bd566863811c7ee22d1d1079e491d297c4c8acc",
}
# UE 4.26 CharacterMovementComponent.cpp:431-432,468,7121-7130. The host
# supplies both Python .05 and widened .05f. Comparing the latter to .05
# in double precision incorrectly triggers two 25 ms walking moves.
_MIN_TICK = c_float(1e-6).value
_MAX_SIMULATION_STEP = c_float(.05).value
_MAX_ITERATIONS = 8
_BRAKE_STEP = c_float(1. / 33.).value
_GROUND_FRICTION = 8.


def _movement_step(remaining, iteration):
    if remaining > _MAX_SIMULATION_STEP and iteration < _MAX_ITERATIONS:
        return min(_MAX_SIMULATION_STEP, remaining * .5)
    return remaining


def _brake(speed, decel, remaining):
    """ApplyVelocityBraking on the original velocity axis, in metres."""
    while remaining >= _MIN_TICK:
        step = min(_BRAKE_STEP, .5 * remaining) if remaining > _BRAKE_STEP else remaining
        remaining = c_float(remaining - step).value
        # bUseSeparateBrakingFriction=false, BrakingFrictionFactor=2.
        speed -= (2. * _GROUND_FRICTION * speed + decel) * step
        if speed <= 0.:
            return 0.
    return 0. if speed <= (.1 if decel else .0001) else speed


def walking_step(type_id, velocity_xy, direction_xy, command_mps, dt):
    """Return ((vx, vy), (dx, dy)) in SI for the grounded WalkerControl path.

    WalkerController::Tick supplies unnormalized input. UE constrains Z,
    limits input magnitude, and applies friction before input acceleration.
    Assumes no root motion, path requests, RVO, external forces or contacts.
    """
    vx, vy = velocity_xy
    x, y = direction_xy
    if (not all(map(math.isfinite, (vx, vy, x, y, dt, command_mps)))
            or dt <= 0. or command_mps < 0.):
        raise ValueError("Expected finite vectors, positive dt and nonnegative command speed")
    data = catalog()
    row = data["walkers"][type_id]
    limit = data["controller_max_walk_speed_cm_s"] * .01
    length = math.hypot(x, y)
    target = min(command_mps * length, limit)
    if target:
        x, y = x / length, y / length
    accel = .01 * row["acceleration_cm_s2"] * (target / limit)
    decel = .01 * row["braking_cm_s2"]
    dx = dy = 0.
    # PhysWalking + GetSimulationTimeStep, including the last-iteration rule.
    remaining = c_float(dt).value
    if not math.isfinite(remaining):
        raise ValueError("Walker timestep exceeds UE float range")
    for iteration in range(1, _MAX_ITERATIONS + 1):
        if remaining < _MIN_TICK:
            break
        step = _movement_step(remaining, iteration)
        remaining = c_float(remaining - step).value
        speed = math.hypot(vx, vy)
        # IsExceedingMaxSpeed applies 1% tolerance to the squared speed.
        over = speed * speed > 1.01 * target * target
        if not accel or over:
            if speed:
                reduced = _brake(speed, decel, step)
                if over and reduced < target and (vx*x + vy*y) > 0.:
                    reduced = target
                scale = reduced / speed
                vx, vy = vx * scale, vy * scale
        else:
            alpha = min(1., step * _GROUND_FRICTION)
            vx += (x*speed - vx) * alpha
            vy += (y*speed - vy) * alpha
        if accel:
            current_sq = vx*vx + vy*vy
            cap = math.sqrt(current_sq) if current_sq > 1.01 * target * target else target
            vx += x * accel * step
            vy += y * accel * step
            speed = math.hypot(vx, vy)
            if speed > cap:
                vx, vy = vx * (cap / speed), vy * (cap / speed)
        dx += vx * step
        dy += vy * step
    return (vx, vy), (dx, dy)


def walking_speed(type_id, current_mps, target_mps, dt):
    """Convenience wrapper for a forward-only command with no direction change."""
    if current_mps < 0.:
        raise ValueError("Current speed must be nonnegative")
    return walking_step(type_id, (current_mps, 0.), (1., 0.), target_mps, dt)[0][0]


@lru_cache(None)
def _source(name):
    from .b2d_blueprints import ROOT
    file = SCENARIOS[name]
    path = ROOT / "scenarios" / (file + ".py")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA[file]:
        raise ValueError(f"Unreviewed scenario revision: {path.name}")
    cls, = (n for n in ast.parse(raw).body if isinstance(n, ast.ClassDef) and n.name == name)
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    ctor = methods["__init__"].body
    if name == "ParkingCrossingPedestrian":
        attrs, = (ast.literal_eval(n.value) for n in ctor if isinstance(n, ast.Assign)
                  and getattr(n.targets[0], "attr", None) == "_bp_attributes")
        return attrs
    if name == "PedestrianCrossing":
        # Execute the original data construction and uniform draws in order,
        # followed later by the original duration expression for each walker.
        init, = (n for n in ctor if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "attr", None) == "_walker_data")
        draw, = (n for n in ctor if isinstance(n, ast.For)
                 and getattr(n.iter, "attr", None) == "_walker_data")
        duration, = (n for n in ast.walk(methods["_initialize_actors"]) if isinstance(n, ast.Assign)
                     and isinstance(n.targets[0], ast.Subscript)
                     and getattr(n.targets[0].slice, "value", None) == "duration")
        return tuple(compile(ast.Module(body=part, type_ignores=[]), str(path), "exec")
                     for part in ([init, draw], [duration]))


def _nodes(node, kind):
    if node[0] == kind:
        yield node[1]
    for child in node[3]:
        yield from _nodes(child, kind)


def _pedestrian_timing(tree, rng, source, slots):
    init, duration = source
    owner = SimpleNamespace(_rng=rng)
    exec(init, {"self": owner})
    for slot, sample, idle, keep in zip(slots, owner._walker_data, _nodes(tree, "Idle"),
                                       _nodes(tree, "KeepVelocity"), strict=True):
        if len(idle) != 1 or len(keep) != 5 or keep[0] != {"actor": slot}:
            raise ValueError("Unexpected PedestrianCrossing walker sequence")
        exec(duration, {"walker_data": sample, "move_dist": keep[4]})
        idle[0], keep[1], keep[3] = sample["idle_time"], sample["speed"], sample["duration"]


def prepare(data, rng, *, filter_order=None, vehicle_order=None):
    """Resolve request pairs once, before BackgroundBehavior consumes CDP RNG.

    Return True only for an externally verified measured walker filter.
    The offline default uses the original two STL passes where available.
    """
    name = data["scenario"]
    if name not in SCENARIOS:
        return True
    if rng is None:
        raise ValueError("Use the initialized shared CDP RandomState")
    from .b2d_blueprints import scenario_creator
    models = catalog()
    native = reconstructed_order() if filter_order is None else None
    order = list((native or models["factory_order"]) if filter_order is None else filter_order)
    if len(order) != len(models["walkers"]) or set(order) != set(models["walkers"]):
        raise ValueError("Expected the entire filtered walker library")
    actors = data["actors"]
    first = 2 if name in ("ParkingCrossingPedestrian", "DynamicObjectCrossing") else 1
    count = 3 if name == "PedestrianCrossing" else 1
    slots = range(first+1, first+2*count, 2)
    if (len(actors) != first + 2*count
            or any(a[0] != "walker.*" or bool(a[2]) != bool(i % 2)
                   for i, a in enumerate(actors[first:]))):
        raise ValueError("Expected original walker spawn and replacement pairs")
    source = _source(name)
    if name == "PedestrianCrossing":
        _pedestrian_timing(data["tree"], rng, source, slots)
    elif name == "ParkingCrossingPedestrian":
        from .b2d_spawn_init import _factory_catalog, _vehicle_creator
        if actors[1][0] != "vehicle.*":
            raise ValueError("Expected a parking blocker request")
        create_vehicle = _vehicle_creator(_factory_catalog(), rng, vehicle_order)
        actors[1][0] = create_vehicle("vehicle.*", attribute_filter=source).id
    elif name == "DynamicObjectCrossing":
        model = actors[1][0]
        if not model.startswith("static.prop.") or "*" in model:
            raise ValueError("Expected one fixed prop blocker")
        scenario_creator([{"id": model}], rng)(model, rolename="scenario no lights")
    create = scenario_creator([{"id": model} for model in order], rng)
    for slot in slots:
        chosen = create("walker.*").id
        actors[slot-1][0] = chosen
        actors[slot][0] = create(chosen).id  # _replace_walker reuses type_id
    data["walker_filter_order_unverified"] = filter_order is None
    data["walker_filter_source"] = ("measured" if filter_order is not None else
                                    "msvc_cooked" if native else "factory_fallback")
    return filter_order is not None
