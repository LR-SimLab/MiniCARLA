"""Bench2Drive RouteScenario parking selection, without a server or rendering.

The host owns the call schedule, actor creation and collision geometry. In the
44-route comparison it calls update once at i=0, after building scenarios.
"""
import ast
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from types import SimpleNamespace as NS

import numpy as np

from .b2d_map_assets import PROJECT, load_route_assets


_ROOT = PROJECT / ".sources/Bench2Drive/leaderboard/leaderboard"
_ROUTE = _ROOT / "scenarios/route_scenario.py"
_SLOTS = _ROOT / "utils/parked_vehicles.py"
_OCCUPANCY = PROJECT / "data/decision-parking-slots.json"
_ROUTE_SHA = "682d4f33ffdead3e6693ed98670060520dc2edb719d3db6c28e161fdc64c37e5"
_SLOTS_SHA = "7a0f69895a6b11f1f6bcceaced481867c67f9c1cbad87a61193f40ca1fe3c3e1"
# ScenarioRunner scenarios whose constructors can populate BasicScenario.parking_slots.
_RESERVES = frozenset({
    "OppositeVehicleRunningRedLight", "OppositeVehicleTakingPriority",
    "ParkingExit", "ParkingCutIn", "DynamicObjectCrossing", "ParkingCrossingPedestrian",
    "VehicleTurningRight", "VehicleTurningLeft", "VehicleTurningRoute",
    "VehicleTurningRoutePedestrian", "VehicleOpensDoorTwoWays",
})


@dataclass(frozen=True)
class Parked:
    slot_id: int  # zero-based index in the unfiltered town table
    asset: str
    scale: float
    pose: tuple  # CARLA x, y, z (metres), pitch, yaw, roll (degrees)


def _checked(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise RuntimeError(f"Bench2Drive revision mismatch: {path.name}")
    return raw


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _provenance():
    """Match the export's offline host, GRP, vehicle dimensions and pinned scenario code."""
    runner = PROJECT / ".sources/Bench2Drive/scenario_runner/srunner"
    bindings = PROJECT / "docs/b2d_semantics/behavior_bindings.csv"
    _checked(bindings, "3fe06673959063ceaa59a09e0ed41c3517ea4f6e5803f051802b6373bff5ab20")
    files = [_ROUTE, _SLOTS, bindings, PROJECT / "tools/decision_parking_slots.py",
             PROJECT / "tools/b2d_behavior_export.py", PROJECT / "tools/b2d_map_assets.py",
             PROJECT / ".sources/carla/PythonAPI/carla/agents/navigation/global_route_planner.py",
             runner / "scenarios/basic_scenario.py", runner / "tools/scenario_helper.py",
             PROJECT / "data/fleet-vehicles/runtime.json", PROJECT / "data/fleet-vehicles/derived.json"]
    with bindings.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["scenario"] in _RESERVES:
                path = runner / row["behavior_file"]
                if hashlib.sha256(path.read_text(encoding="utf8").encode()).hexdigest() != row["behavior_sha256_lf"]:
                    raise ValueError(f"Scenario source revision mismatch: {path.name}")
                files.append(path)
    return {p.relative_to(PROJECT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in dict.fromkeys(files)}


def _route_identity(rid):
    base = PROJECT / "data/b2d-map-assets/routes" / rid
    return {ext: hashlib.sha256(base.with_suffix(ext).read_bytes()).hexdigest()
            for ext in (".npz", ".json.gz")}


@lru_cache(1)
def _index():
    if not _OCCUPANCY.is_file():
        return {}
    data = json.loads(_OCCUPANCY.read_bytes())
    checksum = data.pop("sha256")
    if (checksum != _digest(data) or data["schema"] != 1 or data["carla"] != "0.9.15"
            or data["sources"] != _provenance()):
        raise ValueError("Stale parking slots, rerun tools/decision_parking_slots.py")
    return data["routes"]


@lru_cache(220)
def _reservations(rid, town, scenario):
    entry = _index().get(rid)
    if entry is None:
        return {}
    if (entry["town"] != town or entry["scenario"] != scenario or
            entry["identity"] != _route_identity(rid)):
        raise ValueError(f"Parking route or configuration mismatch: {rid}")
    return entry["slots"]


class _Location:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = map(float, map(np.float32, (x, y, z)))

    def distance(self, other):
        # LibCarla geom/Math.h::DistanceSquared and Distance use float32.
        dx = np.float32(other.x - self.x)
        dy = np.float32(other.y - self.y)
        dz = np.float32(other.z - self.z)
        return float(np.float32(math.sqrt(dx*dx + dy*dy + dz*dz)))


def _location(value):
    if hasattr(value, "x"):
        value = value.x, value.y, value.z
    if len(value) != 3 or not all(map(math.isfinite, value)):
        raise ValueError("Expected a finite world XYZ position")
    return _Location(*value)


class _Asset(str):
    """Carry the table index through SpawnActor without changing slot equality."""


class _Blueprint(dict):
    set_attribute = dict.__setitem__


def _command(bp, transform):
    mesh, loc = bp["mesh_path"], transform.location
    return Parked(mesh.slot_id, str(mesh), float(bp["scale"]),
                  (loc.x, loc.y, loc.z, *transform.rotation))


class _Provider:
    def __init__(self):
        self.commands = []

    def get_world(self):
        return self

    get_blueprint_library = get_client = get_world

    def filter(self, pattern):
        if pattern != "static.prop.mesh":
            raise ValueError(pattern)
        return [_Blueprint()]

    def get_location(self, ego):
        return ego

    def apply_batch_sync(self, commands):
        self.commands.extend(commands)
        # Selection only. No server actor IDs or successful spawns are assumed.
        return ()


@lru_cache(1)
def _definitions():
    table = {"__builtins__": {}}
    exec(compile(_checked(_SLOTS, _SLOTS_SHA), str(_SLOTS), "exec"), table)
    towns = {}
    for town, slots in table.items():
        if town.startswith("Town"):
            for index, slot in enumerate(slots):
                mesh = _Asset(slot["mesh"])
                mesh.slot_id = index
                slot["mesh"] = mesh
            towns[town] = tuple(slots)

    tree = ast.parse(_checked(_ROUTE, _ROUTE_SHA), str(_ROUTE))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RouteScenario")
    names = {"INIT_THRESHOLD", "PARKED_VEHICLES_INIT_THRESHOLD"}
    methods = {"_get_parking_slots", "spawn_parked_vehicles"}
    tree.body = [n for n in cls.body if (
        isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) in names
        or isinstance(n, ast.FunctionDef) and n.name in methods)]
    return towns, compile(tree, str(_ROUTE), "exec")


def _bind(town, slots, provider):
    carla = NS(Location=_Location, Transform=NS, command=NS(SpawnActor=_command),
               Rotation=lambda *args: tuple(map(float, map(np.float32, args))))
    ns = dict(carla=carla, CarlaDataProvider=provider, parked_vehicles=NS(**{town: list(slots)}))
    exec(_definitions()[1], ns)
    return ns


@lru_cache(220)
def _initial(rid):
    assets = load_route_assets(rid)
    town = assets.town.split("/")[-1]
    slots = _definitions()[0].get(town, ())
    ns = _bind(town, slots, None)
    # Original 1 m GRP trace, before resampling. _spawn_ego_vehicle mutates
    # the first route transform in place before _get_parking_slots runs.
    route = [(NS(location=_location(p[:3])), None) for p in assets.raw]
    first = route[0][0].location
    first.z = float(np.float32(first.z + .5))
    scenario = NS(route=route, map=NS(name=town), list_scenarios=[])
    ns["_get_parking_slots"](scenario)
    return town, assets.scenario, tuple(scenario.available_parking_locations)


class Parking:
    """One private mutable list per episode, shared read-only map records."""

    def __init__(self, rid, *, blocker_model=None):
        rid = str(int(rid))
        town, self.scenario, self._initial_slots = _initial(rid)
        self._reserved = ()
        if self._initial_slots and self.scenario in _RESERVES:
            variants = _reservations(rid, town, self.scenario)
            key = blocker_model if self.scenario == "ParkingCrossingPedestrian" else "default"
            self._reserved = variants.get(key)
        self._provider = _Provider()
        ns = _bind(town, (), self._provider)
        self.PARKED_VEHICLES_INIT_THRESHOLD = ns["PARKED_VEHICLES_INIT_THRESHOLD"]
        self._spawn = ns["spawn_parked_vehicles"]
        self.reset()

    def reset(self):
        self.available_parking_locations = list(self._initial_slots)
        self.occupied_parking_locations = [_location(p) for p in self._reserved or ()]
        self.occupancy_missing = self._reserved is None
        self._provider.commands = []

    def update(self, xyz, occupied=None):
        """Return new requests. Pass the complete get_parking_slots() union
        from built scenarios as XYZs or Locations. None retains the last union.
        Defaults to the offline constructor export. For ParkingCrossingPedestrian
        supply the current blocker_model at construction or pass occupied here.
        """
        if occupied is not None:
            self.occupied_parking_locations = [_location(p) for p in occupied]
            self.occupancy_missing = False
        self._provider.commands = []
        self._spawn(self, None if xyz is None else _location(xyz))
        return self._provider.commands
