"""CDP's 2 m route planner for scenario flows, separate from the ego route."""
from functools import lru_cache
from copy import deepcopy
import gzip
import hashlib
import json

from .b2d_map_assets import ROOT

CDP="672f7ca4d3e919b2432e4ac54093306043f80c04be2a04d1936770d89465f46b"
GRP="9b164a2de723d91d55cd1203543747580c1c6c509ed0294a6de17b001f7db8d0"
LEFT={prefix+"JunctionLeftTurn"+suffix for prefix in ("Signalized","NonSignalized")
      for suffix in ("","EnterFlow")}


def _requests(node):
    name,args,_,children=node
    if name in ("ActorFlow","InvadingActorFlow"):
        yield name,args[0]["wp"][:3],args[1]["wp"][:3]
    for child in children:yield from _requests(child)


@lru_cache(128)
def _read(file,size,mtime):
    return json.loads(gzip.decompress(file.read_bytes()))


def _entry(data,doc,rng):
    """Replay the original _initialize_actors choice before ActorFlow.__init__."""
    rid=data["route_id"]
    file=ROOT/"left_flows"/(rid+".json.gz")
    stamp=file.stat()
    source=_read(file,stamp.st_size,stamp.st_mtime_ns)
    keys=("schema","route_id","scenario","town","spacing_m","cdp_sha256","grp_sha256",
          "xodr_sha256","xml_sha256","behavior_sha256")
    if (any(source[k]!=doc[k] for k in keys) or source["digest"]!=data["digest"]
            or not source["entries"] or len(source["entries"])!=len(source["variants"])):
        raise ValueError("Invalid left turn source lanes "+rid)
    # RandomState.choice on indices and on an object array draw identically.
    # Preserve CARLA junction iteration order, including the one-lane case.
    index=int(rng.choice(len(source["entries"])))
    data["source_entry"]=tuple(source["entries"][index])
    variant=source["variants"][index]
    if variant is None:
        return doc["paths"]
    data["tree"]=deepcopy(variant["tree"])
    data["paths"]=deepcopy(variant["paths"])
    return [dict(kind="ActorFlow",**variant["cdp"])]


def attach(data,raw,provider_rng=None):
    requested=list(_requests(data["tree"]))
    if not requested:return
    rid=data["route_id"]
    file=ROOT/"flow_paths"/(rid+".json.gz")
    if not file.exists():return
    stamp=file.stat()
    doc=_read(file,stamp.st_size,stamp.st_mtime_ns)
    meta=json.loads((ROOT/"towns"/doc["town"]/"meta.json").read_bytes())
    if (doc["schema"]!=1 or doc["route_id"]!=rid or doc["scenario"]!=data["scenario"]
            or doc["spacing_m"]!=2. or doc["cdp_sha256"]!=CDP or doc["grp_sha256"]!=GRP
            or doc["xodr_sha256"]!=meta["xodr_sha256"] or doc["xml_sha256"]!=meta["xml_sha256"]
            or doc["behavior_sha256"]!=hashlib.sha256(raw).hexdigest()):
        raise ValueError("CDP plans no longer match route "+rid)
    branches=doc["paths"]
    if provider_rng is not None and data["scenario"] in LEFT:
        branches=_entry(data,doc,provider_rng)
        requested=list(_requests(data["tree"]))
    paths={}
    for key,p in zip(requested,branches,strict=True):
        if key!=(p["kind"],p["source"],p["sink"]) or not p["plan"]:
            raise ValueError("Different CDP call for route "+rid)
        a,b=tuple(p["source"]),tuple(p["sink"])
        if (a,b) in paths and paths[a,b]!=p["plan"]:raise ValueError("Ambiguous CDP path")
        paths[a,b]=p["plan"]
    data["cdp_routes"]=paths
