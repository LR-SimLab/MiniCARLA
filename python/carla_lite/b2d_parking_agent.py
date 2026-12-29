"""Bench2Drive ParkingCutIn with the original BasicAgent and two native vehicles."""
import ast
from functools import lru_cache
import gzip
import hashlib
import json

import numpy as np

from .b2d_behavior import CACHE, ROOT
from .b2d_behavior_host import Waypoint, coords, transform
from .b2d_drive_agent import _Box, _CDP, _Map, _Vehicle, _classes, observe
from .fleet_models import ROOT as FLEET, catalog


OUT = ROOT/"data/b2d-map-assets/parking_agent"
_DIGEST = "076569570cdfdf9e3a6eb18c19338fba7327e297ea6ca4efec44c64e83e10b99"
__all__ = ["prepare", "bind", "observe"]


@lru_cache(1)
def _requests():
    path = ROOT/".sources/Bench2Drive/scenario_runner/srunner/scenarios/parking_cut_in.py"
    source = path.read_text(encoding="utf8")
    if hashlib.sha256(source.encode()).hexdigest() != _DIGEST:
        raise RuntimeError("Unreviewed ParkingCutIn source")
    owner, = (c for c in ast.parse(source).body if isinstance(c,ast.ClassDef) and c.name=="ParkingCutIn")
    methods = {m.name:m for m in owner.body if isinstance(m,ast.FunctionDef)}
    moving, = (ast.literal_eval(stmt.value) for stmt in methods["__init__"].body
               if isinstance(stmt,ast.Assign) and getattr(stmt.targets[0],"attr",None)=="_bp_attributes")
    calls = sorted((n for n in ast.walk(methods["_initialize_actors"])
                    if isinstance(n,ast.Call) and getattr(n.func,"attr",None)=="request_new_actor"),
                   key=lambda n:n.lineno)
    result = []
    for call in calls:
        attrs, = (kw.value for kw in call.keywords if kw.arg=="attribute_filter")
        result.append([ast.literal_eval(call.args[0]), ast.literal_eval(call.args[2]),
                       moving if getattr(attrs,"attr",None)=="_bp_attributes" else ast.literal_eval(attrs)])
    if len(result) != 2:
        raise ValueError("Unexpected parking vehicle requests")
    return result


def prepare(data, rng, *, vehicle_order=None):
    """Draw from the full CDP library in constructor order before background traffic."""
    from .b2d_spawn_init import _factory_catalog, _vehicle_creator
    requests = _requests()
    actors = data["actors"][1:]
    if (data["scenario"] != "ParkingCutIn" or data["digest"] != _DIGEST or
            [a[0] for a in actors] != [r[0] for r in requests]):
        raise ValueError("Unexpected ParkingCutIn blueprint slots")
    create = _vehicle_creator(_factory_catalog(), rng, vehicle_order)
    for actor, (pattern,role,attrs) in zip(actors, requests, strict=True):
        actor[0] = create(pattern, role, attribute_filter=attrs).id


class _Lanes:
    """Shared native lane samples for BasicAgent's local obstacle classification."""
    def __init__(self, rows):
        self.rows = rows
        self.xyz = np.asarray([row[:3] for row,_ in rows])
        self.driving = np.asarray([drive for _,drive in rows], dtype=bool)
        if not self.driving.any():
            raise ValueError("Parking corridor has no driving lanes")

    def nearest(self, location, lane_type):
        delta = self.xyz - coords(location)
        sq = np.einsum("ij,ij->i", delta, delta)
        if lane_type == "Driving":
            sq[~self.driving] = np.inf
        elif lane_type != "Any":
            raise ValueError(lane_type)
        return self.rows[int(sq.argmin())][0]


class _ParkingMap(_Map):
    def __init__(self, runtime, rows, lanes):
        super().__init__(runtime, rows)
        self.lanes = lanes

    def get_waypoint(self, location, lane_type="Driving"):
        if self.initial:
            return super().get_waypoint(location)
        return Waypoint(self.lanes.nearest(location, lane_type), self)


@lru_cache(5)
def _read(path, mtime_ns, size):
    record = json.loads(gzip.decompress(path.read_bytes()))
    rid = path.name.split(".")[0]
    cache = (CACHE/(rid+".json.gz")).read_bytes()
    town = OUT.parent/"towns"/record["town"]/"meta.json"
    if (record["route_id"] != rid or record["scenario"] != "ParkingCutIn" or
            record["requests"] != _requests() or record["cdp_sha256"] != _CDP or
            record["behavior_sha256"] != hashlib.sha256(cache).hexdigest() or
            record["xodr_sha256"] != json.loads(town.read_bytes())["xodr_sha256"] or
            record["fleet_sha256"] != hashlib.sha256((FLEET/"runtime.json").read_bytes()).hexdigest()):
        raise ValueError("Mismatched ParkingCutIn pack")
    return record, _Lanes(record["corridor"])


def bind(runtime):
    """Bind only the exact two-car case. The parked blocker also needs a Drive4W slot."""
    if runtime.name != "ParkingCutIn":
        return None
    path = OUT/(runtime.route_id+".json.gz")
    if not path.is_file():
        return None
    stat = path.stat()
    record, lanes = _read(path, stat.st_mtime_ns, stat.st_size)
    host = runtime.world
    ego, blocker, moving = (host.actors[i] for i in range(3))
    if any(a.type_id not in record["vertices"] for a in (ego,blocker,moving)):
        return None
    node, = (n for n in runtime.tree.iterate() if type(n).__name__=="BasicAgentBehavior")
    ns = node.initialise.__globals__
    if (node._actor is not moving or node._plan is not None or node._target_location is not None or
            node._agent is not None or node._target_speed != 20 or ns["CarlaDataProvider"] is not host or
            node._opt_dict != {"ignore_traffic_lights":True}):
        raise ValueError("Unsupported ParkingCutIn controller")
    rows = record["graphs"][record["starts"][moving.type_id]]
    env = _classes(host)
    models = catalog()["models"]
    boxes = {name:_Box(models[name]["bounding_box"]["extent"], vertices)
             for name,vertices in record["vertices"].items()}
    if hasattr(host,"agent_map"):
        from .decision_native_agent import boxes as original_boxes
        boxes=original_boxes()
    poses = [transform(record["poses"][a.type_id][i]) for i,a in enumerate((blocker,moving))]

    def create(vehicle, target_speed, *, opt_dict, map_inst, grp_inst):
        if (vehicle is not moving or map_inst is not host or grp_inst is not host or
                opt_dict != {"ignore_traffic_lights":True}):
            raise ValueError("Unexpected ParkingCutIn controller request")
        road=getattr(host,"agent_map",None) or _ParkingMap(runtime,rows,lanes)
        return env["BasicAgent"](_Vehicle(moving), target_speed, opt_dict=opt_dict,
                                 map_inst=road, grp_inst=host)

    blocker.set_transform(poses[0])
    moving.set_transform(poses[1])
    blocker.control.hand_brake = True
    moving.drive_agent = True
    moving.constant_velocity = None
    host._agent_boxes = boxes
    host._agent_background = ()
    ns["BasicAgent"] = create
    # The first queue node is projected from the native displaced parking pose.
    # Subsequent lane classifications use 1 m map samples, not a live LibCarla map.
    if not hasattr(host,"agent_map"):
        runtime.gaps.append("parking_agent_sampled_lane_projection")
    return moving
