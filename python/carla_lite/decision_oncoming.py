"""Bridge ScenarioRunner's two manual flow atoms to CARLA BasicAgent and Drive4W.

The scenario owns the spawn schedule, RNG, direction, speed, offset, plan,
vehicle controls and removal. This module supplies its world, map and snapshots.
"""
from functools import lru_cache
import gzip
import hashlib
import json
from types import SimpleNamespace

from .b2d_behavior import CACHE
from .b2d_behavior_host import Waypoint, coords
from .b2d_drive_agent import _World, _Vehicle, _Box, _Map, _classes, _CDP, _GRP
from .b2d_map_assets import ROOT
from .b2d_parking_agent import _Lanes
from .b2d_speed_limits import _rules
from .fleet_models import ROOT as FLEET, catalog

KINDS = ("OppositeActorFlow", "InvadingActorFlow")
_ATOMS = "05be8a78db04a57a6dc9d875f5daca7c51726e5b2f697341e6085463c7e8ed65"


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


@lru_cache(30)
def _read(path, size, modified):
    record = json.loads(gzip.decompress(path.read_bytes()))
    rid = path.name.split(".")[0]
    cache = (CACHE/(rid+".json.gz")).read_bytes()
    meta = json.loads((ROOT/"towns"/record["town"]/"meta.json").read_bytes())
    if (record["schema"] != 1 or record["route_id"] != rid or record["kind"] not in KINDS
            or record["atoms_sha256"] != _ATOMS or record["cdp_sha256"] != _CDP
            or record["grp_sha256"] != _GRP or record["spacing_m"] != 2.
            or record["speed_rules"] != _rules()[-1] or record["behavior_sha256"] != _sha(cache)
            or record["xml_sha256"] != meta["xml_sha256"] or record["xodr_sha256"] != meta["xodr_sha256"]
            or record["fleet_sha256"] != _sha((FLEET/"runtime.json").read_bytes())
            or record["derived_sha256"] != _sha((FLEET/"derived.json").read_bytes())):
        raise ValueError("Mismatched oncoming-flow source or map "+rid)
    data = json.loads(gzip.decompress(cache))
    if record["edges"]:
        path = data["paths"][record["edges"]["path"]]
        if not path: raise ValueError("Empty lane walk")
    else:
        path = None
    models = catalog()["models"]
    boxes = {k:_Box(models[k]["bounding_box"]["extent"], v) for k,v in record["vertices"].items()}
    paths = {(tuple(p["source"]),tuple(p["sink"])):p["plan"] for p in record["paths"]}
    if len(paths) != len(record["paths"]) or not paths or not all(paths.values()):
        raise ValueError("Ambiguous or empty oncoming plans")
    return record, path, _Lanes(record["corridor"]), boxes, paths


class _Walk(Waypoint):
    """The cached rows are the direct result of .next(1)[0]/.previous(1)[0]."""
    def next(self, distance):
        if abs(distance) != 1 or not 0 <= self.index+distance < len(self.path):
            raise LookupError("Outside native oncoming lane walk")
        return [self.path[self.index+distance]]


class _Road(_Map):
    def __init__(self, runtime, lanes):
        self.host, self.lanes = runtime.world, lanes

    def get_waypoint(self, location, lane_type="Driving"):
        return Waypoint(self.lanes.nearest(location, lane_type), self)


class _Scene(_World):
    def filter(self, pattern):
        if pattern == "*traffic_light*":
            return self.host._flow_lights
        if pattern == "*vehicle*":
            # ScenarioRunner requests during this update are absent from the
            # just published world snapshot until the next physics tick.
            return [_Vehicle(a,self) for a in (*self.host.actors.values(), *self.host._agent_background)
                    if a.kind in (1,3) and a.is_alive and getattr(a,"observed",True)]
        return super().filter(pattern)


def observe_lights(host, snapshot):
    if not host._flow_lights: return
    for signal in host._flow_lights:
        signal.state = snapshot[signal.id][0]


def bind(runtime):
    """Bind only the two original BasicAgent flows. All other atoms keep their own factory."""
    nodes = [n for n in runtime.tree.iterate() if type(n).__name__ in KINDS]
    if not nodes: return ()
    node, = nodes
    file = ROOT/"oncoming"/(runtime.route_id+".json.gz")
    if not file.exists():
        runtime.gaps.append("oncoming_path_pack_missing")
        return ()
    stat = file.stat()
    record, chain, lanes, boxes, paths = _read(file, stat.st_size, stat.st_mtime_ns)
    host, ns = runtime.world, node.initialise.__globals__
    if (type(node).__name__ != record["kind"] or runtime.name != record["scenario"]
            or host.town != record["town"] or node._map is not host or node._grp is not host
            or node._reference_actor is not runtime.ego or ns["CarlaDataProvider"] is not host):
        raise ValueError("Unexpected oncoming-flow binding")
    if chain is not None:
        path = []
        path.extend(_Walk(row,host,path,i) for i,row in enumerate(chain))
        ref = path[record["edges"]["origin"]]
        if coords(ref.transform.location) != coords(node._reference_wp.transform.location):
            raise ValueError("Mismatched original reference waypoint")
        node._reference_wp = ref
    for key, plan in paths.items():
        if key in host.cdp_routes and host.cdp_routes[key] != plan:
            raise ValueError("Conflicting CDP plans")
        host.cdp_routes[key] = plan
    host._agent_boxes, host._agent_background = boxes, ()
    if hasattr(host,"agent_map"):
        from .decision_native_agent import boxes as original_boxes
        host._agent_boxes={**boxes,**original_boxes()}
    # These were queried with the measured trigger centre, before projection
    # to a driving lane. Never substitute a light pole or stop-line centre.
    host._flow_lights = [SimpleNamespace(id=sid, state=None) for sid in record["lights"]]
    if any(str(l.info["id"]) not in record["lights"] for l in host.lamps):
        runtime.gaps.append("oncoming_light_trigger_unavailable")
    if not hasattr(host,"agent_map"):
        runtime.gaps.append("oncoming_lane_classification_sampled")
    road = getattr(host,"agent_map",None) or _Road(runtime, lanes)
    env = _classes(host)
    fallback = ns["BasicAgent"]

    def create(vehicle, target_speed=20., opt_dict=None, map_inst=None, grp_inst=None):
        if not getattr(vehicle, "oncoming", False):
            return fallback(vehicle, target_speed, opt_dict, map_inst, grp_inst)
        key = coords(node._source_location), coords(node._sink_location)
        if (map_inst is not host or grp_inst is not host or opt_dict is not node._opt_dict
                or key not in paths or len(node._route) != len(paths[key])):
            raise ValueError("Unexported oncoming BasicAgent inputs")
        agent = env["BasicAgent"](_Vehicle(vehicle, _Scene(host)), target_speed, opt_dict=opt_dict,
                                  map_inst=road, grp_inst=host)
        # BasicAgent caches the native trigger waypoint once per light id.
        agent._lights_map = {sid:Waypoint(row,host) for sid,row in record["lights"].items()}
        return agent

    ns["BasicAgent"] = create
    return (node._attribute_filter,)
