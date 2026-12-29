"""Compile route-relative events once, before stepping. Presets are approximations."""
from pathlib import Path
import json
import math
import xml.etree.ElementTree as ET

import numpy as np

FIELDS = ("kind", "trigger_s", "spawn_s", "offset", "forward_speed", "lateral_speed",
          "half_length", "half_width", "end_s", "behavior")
KINDS = {"vehicle": 1, "walker": 2, "bicycle": 3, "obstacle": 4, "construction": 5, "light": 6}
BEHAVIORS = {"constant": 0, "follow": 1, "cut_in": 2, "static": 3}
SIZES = {1: (2.3, 0.95), 2: (0.3, 0.3), 3: (0.9, 0.35),
         4: (2.3, 0.95), 5: (4.0, 1.35), 6: (0.2, 1.75)}
PRESETS = frozenset(("ConstructionObstacle", "ConstructionObstacleTwoWays",
                     "Accident", "AccidentTwoWays", "ParkingCutIn", "HighwayCutIn",
                     "PedestrianCrossing", "OppositeVehicleTakingPriority"))


def _number(x, name):
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) or abs(x) > 1e7:
        raise ValueError(f"{name} must be a finite number within +/- 1e7")
    return float(x)


def _preset(spec):
    name = spec["preset"]
    if name not in PRESETS:
        raise NotImplementedError(f"No CARLA-Lite approximation for {name}")
    allowed = {"preset", "trigger_s"}
    if name.startswith(("Construction", "Accident")):
        allowed.add("distance")
    if name != "PedestrianCrossing":
        allowed.add("direction")
    if set(spec) - allowed:
        raise ValueError(f"Unknown options for {name}: {set(spec) - allowed}")
    start = _number(spec.get("trigger_s", 0), "trigger_s")
    direction = spec.get("direction", "right")
    if direction not in ("left", "right") or start < 0:
        raise ValueError("Invalid direction or trigger_s")
    sign = 1 if direction == "right" else -1

    def row(kind, ds, offset, vx=0, vy=0, behavior="static", delay=0, end=0):
        return dict(kind=kind, spawn_s=start + ds, offset=offset, forward_speed=vx,
                    lateral_speed=vy, behavior=behavior, trigger_s=start + delay,
                    end_s=start + end if end else 0)

    if name.startswith(("Construction", "Accident")):
        d = _number(spec.get("distance", 42), "distance")
        if d <= 0:
            raise ValueError("distance must be positive")
        if name.startswith("Construction"):
            yield row("construction", d, sign * 0.4, end=d + 50)
        else:
            for delta in (0, 10, 16):
                yield row("vehicle", d + delta, sign * 0.6, end=d + 66)
        if name.endswith("TwoWays"):
            yield row("vehicle", d + 45, -sign * 3.5, -10, 0, "constant",
                      delay=max(d - 25, 0), end=d + 50)
    elif name == "ParkingCutIn":
        yield row("vehicle", 28, sign * 3.25, end=65)
        yield row("vehicle", 35, sign * 3.25, 6, -sign * 1.6, "cut_in", delay=14, end=90)
    elif name == "HighwayCutIn":
        yield row("vehicle", 15, sign * 3.5, 17, -sign * 1.75, "cut_in")
    elif name == "PedestrianCrossing":
        for i in range(3):
            yield row("walker", 23 + 0.6 * i, 3.5 + i, 0, -1.35 - 0.2 * i, "constant", end=40)
    elif name == "OppositeVehicleTakingPriority":
        yield row("vehicle", 30, sign * 30, 0, -sign * (60 / 3.6), "constant", end=55)


def _pack(spec):
    unknown = set(spec) - set(FIELDS)
    if unknown or "kind" not in spec or "spawn_s" not in spec:
        raise ValueError(f"Requires kind and spawn_s; unknown keys: {unknown}")
    k = KINDS.get(spec["kind"], spec["kind"])
    b = spec.get("behavior", "static" if k in (4, 5, 6) else "constant")
    b = BEHAVIORS.get(b, b)
    if type(k) is not int or k not in SIZES or type(b) is not int or b not in BEHAVIORS.values():
        raise ValueError("Invalid kind or behavior")
    row = {**spec, "kind": k, "behavior": b}
    row.setdefault("half_length", SIZES[k][0])
    row.setdefault("half_width", SIZES[k][1])
    values = [_number(row.get(key, 0), key) for key in FIELDS]
    _, start, _, offset, vx, vy, hl, hw, end, _ = values
    if start < 0 or (end and end <= start) or min(hl, hw) <= 0:
        raise ValueError("Invalid trigger interval or dimensions")
    if (b == 3 and (vx or vy)) or (k >= 4 and b != 3):
        raise ValueError("Static objects require static behavior and zero velocity")
    if (b in (1, 2) and k not in (1, 3)) or (b == 2 and offset * vy >= 0):
        raise ValueError("Invalid follow/cut_in actor or lateral direction")
    return values


def compile_scenario(scenario):
    """Accept None, a preset name, a JSON path, {'events': [...]}, a list, or an event."""
    if scenario is None:
        return np.empty((0, len(FIELDS)), dtype=np.float32)
    if isinstance(scenario, Path) or (isinstance(scenario, str) and scenario.endswith(".json")):
        scenario = json.loads(Path(scenario).read_text(encoding="utf-8-sig"))
    if isinstance(scenario, dict) and "events" in scenario:
        if set(scenario) != {"events"} or not isinstance(scenario["events"], list):
            raise ValueError("Expected an object containing only the events list")
        scenario = scenario["events"]
    rows = []
    for entry in scenario if isinstance(scenario, list) else [scenario]:
        if isinstance(entry, str):
            entry = {"preset": entry}
        if not isinstance(entry, dict):
            raise ValueError("Expected a preset or an event object")
        events = _preset(entry) if "preset" in entry else (entry,)
        rows.extend(_pack(event) for event in events)
    return np.asarray(rows, dtype=np.float32).reshape(-1, len(FIELDS))


def routes_from_xml(path):
    """Read a local Bench2Drive route file without changing or redistributing it."""
    for route in ET.parse(path).getroot().findall("route"):
        xyz = np.asarray([[float(pt.attrib[k]) for k in "xyz"]
                          for pt in route.findall("waypoints/position")], dtype=np.float64)
        if len(xyz) < 2 or not np.isfinite(xyz).all():
            raise ValueError(f"Invalid route {route.get('id')}")
        delta = np.diff(xyz, axis=0)
        lengths = np.linalg.norm(delta, axis=1)
        arc = np.r_[0., np.cumsum(lengths)]
        if arc[-1] <= 0:
            raise ValueError("Zero route length")
        events = []
        for s in route.findall("scenarios/scenario"):
            params = {p.tag: dict(p.attrib) for p in s}
            loc = np.asarray([float(params["trigger_point"][k]) for k in "xyz"])
            if not np.isfinite(loc).all():
                raise ValueError("Non-finite trigger point")
            u = np.clip(((loc - xyz[:-1]) * delta).sum(axis=1) / np.maximum(lengths**2, 1e-12), 0, 1)
            errors = np.linalg.norm(xyz[:-1] + u[:, None] * delta - loc, axis=1)
            i = errors.argmin()
            events.append({"type": s.attrib["type"], "name": s.attrib["name"], "params": params,
                           "trigger_s": float(arc[i] + u[i] * lengths[i]),
                           "projection_error_m": float(errors[i])})
        yield {"id": route.attrib["id"], "town": route.attrib["town"], "xyz": xyz, "events": events}


def approximate_xml(route, as_specs=False):
    """Explicit opt-in to reduced events. Preserve a record of unused XML parameters."""
    specs = []
    unused = []
    for ev in route["events"]:
        params = ev["params"]
        spec = {"preset": ev["type"], "trigger_s": ev["trigger_s"]}
        if "direction" in params:
            spec["direction"] = params["direction"]["value"]
        if "distance" in params:
            spec["distance"] = float(params["distance"]["value"])
        unused.append(sorted(set(params) - {"direction", "distance", "trigger_point"}))
        specs.append(spec)
    packed = compile_scenario(specs)
    return (specs if as_specs else packed), unused


def driving_score(completion_pct, outside_pct=0., **counts):
    """Leaderboard composed score for supplied infractions. Does not detect violations."""
    penalty = dict(pedestrian=0.5, vehicle=0.6, static=0.65, red_light=0.7,
                   stop=0.8, timeout=0.7, emergency=0.7)
    if not (0 <= completion_pct <= 100 and 0 <= outside_pct <= 100):
        raise ValueError("Expected percentages between 0 and 100")
    score = completion_pct * (1 - outside_pct / 100)
    for key, count in counts.items():
        if key not in penalty or type(count) is not int or count < 0:
            raise ValueError(f"Invalid infraction {key}={count}")
        score *= penalty[key] ** count
    return round(score, 6)
