"""Read-only junction seams for the original WaitEndIntersection atom.

The scenario host uses sparse GRP samples for its waypoint queries. Across a
junction boundary this can change the reported lane at the sample midpoint.
Use an exported LibCarla endpoint only in the adjacent sample gap, on the
same road/lane pair and within the connector cross section. All other
queries, including unrelated scenario atoms, keep their original behavior.
"""
from copy import copy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import re
from types import FunctionType, MethodType

from .b2d_map_assets import ROOT, PROJECT

CACHE = PROJECT/"docs/b2d_semantics/behavior_cache"
EDGES = ROOT/"junction_edges"


def _dot(a,b):
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]


@dataclass(frozen=True,slots=True)
class Edge:
    before: tuple
    after: tuple
    xyz: tuple
    forward: tuple
    right: tuple
    up: tuple
    half_width: float
    limits: tuple

    @classmethod
    def from_record(cls,row):
        before,after = tuple(row["before"]),tuple(row["after"])
        axes = [tuple(row[k]) for k in ("forward","right","up")]
        xyz,width,limits = tuple(row["xyz"]),float(row["half_width"]),tuple(row["limits"])
        if (any(len(v)!=3 for v in (before,after,xyz,*axes)) or len(limits)!=2
                or not all(math.isfinite(v) for v in (*xyz,*limits,width))
                or width<=0 or not limits[0]<=0<=limits[1] or (before[2]<0)==(after[2]<0)
                or [p[2] for p in row["probes"]]!=[before[2],after[2]]):
            raise ValueError("Invalid junction boundary")
        for i,u in enumerate(axes):
            for j,v in enumerate(axes):
                if not math.isclose(_dot(u,v),float(i==j),abs_tol=1.e-5):
                    raise ValueError("Invalid CARLA coordinate axes")
        return cls(before,after,xyz,*axes,width,limits)

    def classify(self,location,waypoint):
        """Return the junction ID or None if outside this local seam."""
        key = waypoint.road_id,waypoint.lane_id,waypoint.junction_id
        if key!=self.before and key!=self.after:
            return None
        delta = (location.x-self.xyz[0],location.y-self.xyz[1],location.z-self.xyz[2])
        along = _dot(delta,self.forward)
        # Cross-slope and longitudinal grade come from the exported UE axes.
        if (not self.limits[0]<=along<=self.limits[1] or
                abs(_dot(delta,self.right))>self.half_width or
                abs(_dot(delta,self.up))>self.half_width):
            return None
        if along==0:
            return waypoint.junction_id
        return (self.after if along>0 else self.before)[2]


@lru_cache(maxsize=128)
def _read(rid,raw):
    data = json.loads(raw)
    town = data["town"]
    if (data["schema"]!=1 or data["id"]!=rid or not re.fullmatch("Town[0-9]+(?:HD)?",town)
            or data["source"]!="LibCarla 0.9.15 Junction.get_waypoints + Map.get_waypoint"):
        raise ValueError("Unexpected junction source")
    meta = json.loads((ROOT/"towns"/town/"meta.json").read_bytes())
    if (data["behavior_sha256"]!=hashlib.sha256((CACHE/(rid+".json.gz")).read_bytes()).hexdigest()
            or meta["town"]!=town or data["xodr_sha256"]!=meta["xodr_sha256"]):
        raise ValueError("Stale junction boundary data")
    return tuple(Edge.from_record(row) for row in data["edges"])


def junction_index(route_id):
    rid = str(route_id)
    if not re.fullmatch("[0-9]+",rid):
        raise ValueError("Invalid route ID")
    path = EDGES/(rid+".json")
    return _read(rid,path.read_bytes()) if path.is_file() else ()


class _Provider:
    """Per-atom view. Only WaitEndIntersection.get_waypoint sees this facade."""
    def __init__(self,world,edges):
        self.world,self.edges = world,edges

    def __getattr__(self,name):
        return getattr(self.world,name)

    def get_map(self):
        return self

    def get_waypoint(self,location):
        original = self.world.get_map().get_waypoint(location)
        for edge in self.edges:
            jid = edge.classify(location,original)
            if jid is not None:
                if jid!=original.junction_id:
                    result = copy(original)
                    result.junction_id = jid
                    result.is_junction = jid>=0
                    return result
                break
        return original


def bind_wait_end(tree,route_id):
    """Rebind only the provider of each pinned ScenarioRunner update method.

    No replacement of py_trees status, timing, trigger or distance logic.
    Returns the number of bound atoms. Missing exports leave the tree intact.
    """
    nodes = [node for node in tree.iterate() if type(node).__name__=="WaitEndIntersection"]
    if not nodes:
        return 0
    edges = junction_index(route_id)
    if not edges:
        return 0
    for node in nodes:
        source = type(node).update
        namespace = dict(source.__globals__)
        namespace["CarlaDataProvider"] = _Provider(namespace["CarlaDataProvider"],edges)
        update = FunctionType(source.__code__,namespace,source.__name__,source.__defaults__,source.__closure__)
        node.update = MethodType(update,node)
    return len(nodes)
