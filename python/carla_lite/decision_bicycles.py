"""Run the original roadside and crossing bicycle atoms on native CARLA 4W models."""
from functools import lru_cache
import gzip
import json
import math
from types import SimpleNamespace

from .b2d_behavior import CACHE
from .b2d_behavior_host import Waypoint, coords
from .b2d_drive_agent import _Vehicle, _Box, _classes, _CDP, _GRP, _SOURCES
from .b2d_map_assets import ROOT
from .b2d_native import _Vec
from .b2d_parking_agent import _Lanes
from .decision_bike_native import ROOT as BIKES, models as bike_models
from .decision_oncoming import _Road, _Scene, _sha, _ATOMS
from .fleet_models import ROOT as CARS, catalog

CROSSING = "CrossingBicycleFlow"
SCENARIOS = {"HazardAtSideLane", "HazardAtSideLaneTwoWays", CROSSING, "VehicleTurningRoute"}


@lru_cache(15)
def _read(file, size, mtime_ns):
    rid = file.name.split(".")[0]
    d = json.loads(gzip.decompress(file.read_bytes()))
    raw = (CACHE/(rid+".json.gz")).read_bytes()
    tree = json.loads(gzip.decompress(raw))
    meta = json.loads((ROOT/"towns"/d["town"]/"meta.json").read_bytes())
    pinned = {k:sha for k,sha,_ in _SOURCES}
    if (d["schema"] != 1 or d["route_id"] != rid or d["spacing_m"] != 2.
            or d["scenario"] != tree["scenario"] or d["scenario_sha256"] != tree["digest"]
            or d["behavior_sha256"] != _sha(raw) or d["atoms_sha256"] != _ATOMS
            or d["local_sha256"] != pinned["local_planner"] or d["basic_sha256"] != pinned["basic_agent"]
            or d["cdp_sha256"] != _CDP or d["grp_sha256"] != _GRP
            or d["xodr_sha256"] != meta["xodr_sha256"] or d["xml_sha256"] != meta["xml_sha256"]
            or d["fleet_sha256"] != _sha((CARS/"runtime.json").read_bytes())
            or d["derived_sha256"] != _sha((CARS/"derived.json").read_bytes())
            or d["bikes_sha256"] != _sha((BIKES/"derived.json").read_bytes())):
        raise ValueError("Mismatched native bicycle pack "+rid)
    models = {**catalog()["models"], **bike_models()}
    boxes = {k:_Box(models[k]["bounding_box"]["extent"],v) for k,v in d["vertices"].items()}
    return d,_Lanes(d["corridor"]),boxes


def _register(actor, key, dynamic):
    box = bike_models()[actor.type_id]["bounding_box"]
    if actor.kind != 3 or any(box["rotation"]):
        raise ValueError("Unexpected bicycle model or local rotation")
    actor.size = tuple(box["extent"][:2])
    actor.cooked_geometry = (*box["location"],*actor.size)
    actor.bounding_box = SimpleNamespace(location=_Vec(*box["location"]),extent=_Vec(*box["extent"]))
    actor.scenario_id, actor.id = key, (1<<20)+key
    actor.bicycle = actor.drive_agent = True
    actor.observed = False
    actor.flow_spawn = dynamic
    actor.constant_velocity = actor.velocity_request = None


class _Endpoints:
    """CDP projection of this stationary bike's start and its configured destination."""
    def __init__(self, host, actor, spec):
        self.host,self.actor,self.spec = host,actor,spec

    def get_waypoint(self, location):
        spec = self.spec
        if coords(location) == tuple(spec["target"]):
            return Waypoint(spec["end"], self.host)
        if coords(location) != coords(self.actor.get_location()):
            raise ValueError("Unexpected BasicAgentBehavior endpoint")
        # The map pack comes from the original spawn. Record the residual
        # motion before activation independently of any stock recording.
        self.actor.plan_start_drift_m = math.dist(coords(location)[:2], spec["spawn"][:2])
        return Waypoint(spec["start"], self.host)


def bind(runtime):
    host = runtime.world
    if runtime.name == "VehicleTurningRoute":
        # BaseVehicleTurning._initialize_actors requests a single stationary
        # Century. KeepVelocity subsequently writes the world velocity on
        # every tick using the observed yaw. There is no BasicAgent here.
        node, = (n for n in runtime.tree.iterate() if type(n).__name__=="KeepVelocity")
        actor = host.actors[1]
        if (len(host.actors) != 2 or node._actor is not actor or not node._forced_speed or
                actor.type_id != "vehicle.diamondback.century"):
            raise ValueError("Unexpected turning bicycle")
        _register(actor,1,False)
        actor.control.hand_brake = True
        host.drives[actor.id] = actor
        host._flow_lights = []
        runtime.gaps = [g for g in runtime.gaps if g not in
                        ("kinematic_npcs_without_tm_or_contact_solver","nominal_actor_extents")]
        return
    file = ROOT/"bike_paths"/(runtime.route_id+".json.gz")
    stamp = file.stat()
    d,lanes,boxes = _read(file,stamp.st_size,stamp.st_mtime_ns)
    if d["scenario"] != runtime.name or d["town"] != host.town:
        raise ValueError("Wrong bike route")
    host._agent_boxes, host._agent_background = boxes, ()
    if hasattr(host,"agent_map"):
        from .decision_native_agent import boxes as original_boxes,AgentBox
        host._agent_boxes={**original_boxes(),**{k:AgentBox(m["bounding_box"]) for k,m in bike_models().items()}}
    host._flow_lights = [SimpleNamespace(id=sid,state=None) for sid in d["lights"]]
    road,env = getattr(host,"agent_map",None) or _Road(runtime,lanes),_classes(host)
    if runtime.name == CROSSING:
        node, = (n for n in runtime.tree.iterate() if type(n).__name__ == "BicycleFlow")
        spec = d["flow"]
        if (node._speed != spec["actor_speed"] or node._initial_actors != spec["initial_actors"]
                or node._sink_dist != spec["sink_dist"] or
                [node._min_spawn_dist,node._max_spawn_dist] != spec["spawn_dist_interval"]
                or len(node._plan) != len(spec["plan"])):
            raise ValueError("Changing BicycleFlow inputs")
        # The upstream atom intentionally pops entries out of its own plan.
        # Only check it here. Never let the atom mutate the shared map pack.
        for (wp,op),(row,option) in zip(node._plan,spec["plan"],strict=True):
            if coords(wp.transform.location) != tuple(row[:3]) or op != option:
                raise ValueError("Mismatched original cycling lane")
        host.bike_factory = _register
    else:
        atoms = {n._actor.id:n for n in runtime.tree.iterate() if type(n).__name__=="BasicAgentBehavior"}
        if len(d["agents"]) != len(atoms) or not atoms:
            raise ValueError("Missing original roadside bike")
        for spec in d["agents"]:
            key = spec["actor"]
            node,actor = atoms[key], host.actors[key]
            if (node._actor is not actor or coords(actor.get_location()) != tuple(spec["pose"][:3])
                    or coords(node._target_location) != tuple(spec["target"]) or node._plan
                    or node._target_speed != spec["target_speed"] or node._opt_dict != spec["opt_dict"]
                    or not spec["hand_brake"] or not spec["plan"]):
                raise ValueError("Unsupported roadside bicycle initialization")
            node._map = _Endpoints(host,actor,spec)
            host.cdp_routes[tuple(spec["start"][:3]),tuple(spec["end"][:3])] = spec["plan"]
            _register(actor,key,False)
            actor.control.hand_brake = True
            host.drives[actor.id] = actor
        runtime.gaps.append("bike_route_uses_stationary_spawn_projection")
        if any(str(l.info["id"]) not in d["lights"] for l in host.lamps):
            runtime.gaps.append("bike_light_trigger_unavailable")
    ns = node.initialise.__globals__
    if ns["CarlaDataProvider"] is not host:
        raise ValueError("Mixed scenario providers")
    def create(vehicle, target_speed, *, opt_dict, map_inst, grp_inst):
        if not getattr(vehicle,"bicycle",False) or map_inst is not host or grp_inst is not host:
            raise ValueError("Unknown bicycle agent")
        agent = env["BasicAgent"](_Vehicle(vehicle,_Scene(host)),target_speed,
                                  opt_dict=opt_dict,map_inst=road,grp_inst=host)
        agent._lights_map = {sid:Waypoint(row,host) for sid,row in d["lights"].items()}
        return agent

    ns["BasicAgent"] = create
    runtime.gaps = [g for g in runtime.gaps if g not in
                    ("kinematic_npcs_without_tm_or_contact_solver","nominal_actor_extents")]
    if runtime.name != CROSSING and not hasattr(host,"agent_map"):
        runtime.gaps.append("bike_lane_classification_sampled")
