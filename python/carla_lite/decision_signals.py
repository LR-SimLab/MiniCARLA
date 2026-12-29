"""Optional immutable Bench2Drive signal joins, independent of the solver.

World metres/radians, IDs are exact OpenDRIVE strings. The negative IDs of
decision_snapshot name light stop references, not actors or controllers.
Never interpret a baked snapshot state or a default cycle as a live phase.
"""
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
import re
from types import MappingProxyType, SimpleNamespace
from typing import Mapping

import numpy as np

from .b2d_map_assets import MAPS, ROOT, _check, _read
from .decision_signal_defaults import generated_status


def _freeze(x):
    if isinstance(x,dict):
        return MappingProxyType({k:_freeze(v) for k,v in x.items()})
    if isinstance(x,(tuple,list)):
        return tuple(map(_freeze,x))
    return x


@dataclass(frozen=True,slots=True)
class Signal:
    """One stop/landmark reference. A signal may control several lanes.

    trigger is the measured CARLA light trigger only. component_boxes are
    separate UE source-derived boxes matched to this lane, never a trigger
    claim for a painted STOP. landmarks keeps all LibCarla reference rows,
    including original validity ranges, road, s/t, xyz and raw value/unit.
    """
    uid: int | None
    id: str
    kind: str
    lane: tuple
    stop_xyz: tuple
    stop_yaw: float
    half_width: float
    xyz: tuple
    yaw: float
    source: str
    junction_id: int
    controllers: tuple
    group: tuple
    group_source: str
    cycle_ryg_s: tuple | None
    landmarks: tuple
    trigger: Mapping | None
    component_boxes: tuple
    painted: bool
    value: float | None
    unit: str | None
    cycle_source: str | None = None
    junction_only: bool = False
    registration_source: str | None = None


@dataclass(frozen=True,slots=True)
class SignalIndex:
    """by_lane uses anchor lanes. by_control_lane uses actual component lanes.

    placed_stops are town-wide measured stop actors without a reliable XODR
    binding. They remain separate from the route's landmark records.
    """
    route_id: str
    town: str
    xodr_sha256: str
    lights: tuple
    signs: tuple
    by_uid: Mapping
    by_id: Mapping
    by_lane: Mapping
    by_control_lane: Mapping
    placed_stops: tuple

    def phases(self,view,env=0):
        """Read one DecisionPool.view or CPU observation in lights order.

        Returns fresh uint8 codes Red=0 Yellow=1 Green=2 Off=3 Unknown=4.
        A masked or absent anchor remains unknown, even with another visible
        stop for the same ID. Use the CPU pool view for a CUDA encoder.
        """
        ids = np.asarray(view["ids"][env])
        actors = np.asarray(view["actors"][env])
        if ids.ndim!=1 or ids.dtype.kind!="i" or actors.shape!=(len(ids),10):
            raise ValueError("Expected signed actor IDs and ten-column rows")
        active = ids<0
        if "mask" in view:
            mask = np.asarray(view["mask"][env])
            if mask.shape!=ids.shape or mask.dtype.kind!="b":
                raise ValueError("Expected boolean actor mask")
            active &= mask
        uids = ids[active]
        out = np.full(len(self.lights),4,np.uint8)
        if (np.any(uids < -len(out)) or len(np.unique(uids))!=len(uids)
                or np.any(actors[active,8]!=6)):
            raise ValueError("Light rows disagree with route index")
        value = actors[active,9]
        known = (value==0)|(value==1)|(value==2)|(value==3)
        out[-uids[known]-1] = value[known].astype(np.uint8)
        for i, light in enumerate(self.lights):
            if light.junction_only:
                out[i] = 4
        return out


@lru_cache(maxsize=16)
def _metadata(town):
    from .b2d_lights import _registry_entry
    if not re.fullmatch("Town[0-9]+(?:HD)?",town):
        raise ValueError("Invalid town")
    meta = _read(ROOT/"towns"/town/"meta.json")
    _check(meta)
    if meta["town"]!=town:
        raise ValueError("Wrong town metadata")
    path = ROOT/"stock_signals.json"
    assets = SimpleNamespace(town=town,map=SimpleNamespace(meta=meta))
    return meta,(_registry_entry(assets,path) if path.is_file() else None) or {}


@lru_cache(maxsize=16)
def painted_stop_ids(town):
    """TrafficLightManager::SpawnSignals excludes Stencil_STOP paint."""
    _,registry = _metadata(town)
    if "painted_stop_ids" in registry:
        return frozenset(map(str,registry["painted_stop_ids"]))
    objects = _read(ROOT/"towns"/town/"objects.json.gz")
    return frozenset(str(o["attrs"]["id"]) for o in objects if o["attrs"].get("name")=="Stencil_STOP")


@lru_cache(maxsize=2)
def _town(town):
    meta,stock = _metadata(town)
    path = ROOT/"towns"/town
    manifest = _read(MAPS/town/"map.json")
    if manifest["xodr_sha256"]!=meta["xodr_sha256"] or manifest["town"]!=town:
        raise ValueError("Wrong landmark map")
    # No road samples, vehicle bundles, BEV caches or RPCs.
    raw = np.load(MAPS/town/"signals.npy",allow_pickle=False,mmap_mode="r")
    if len(raw)!=meta["signals"]:
        raise ValueError("Truncated landmark map")
    refs,owners = defaultdict(list),defaultdict(list)
    for i,r in enumerate(raw):
        refs[str(r["kind"]),str(r["id"])].append(i)
    for cid,members in _read(path/"nodes.json.gz")["controllers"].items():
        for sid in members:
            owners[str(sid)].append(cid)
    groups = {}
    for group in stock.get("groups",()):
        for sid in group:
            if sid in groups:
                raise ValueError("Ambiguous stock light group")
            groups[sid] = tuple(group)
    return SimpleNamespace(meta=meta,stock=stock,raw=raw,refs=refs,owners=owners,groups=groups,
                           effects=_read(path/"effects.json.gz"))


def _landmark(row):
    values = {key:row[key].item() for key in row.dtype.names}
    values["validity"] = json.loads(values["validity"])
    return _freeze(values)


def _reference(town,data,row,uid):
    kind,sid = str(row.get("kind","1000001")),str(row["id"])
    lane = tuple(row["lane"])
    indices = data.refs.get((kind,sid))
    if not indices or (kind=="1000001")!=(uid is not None):
        raise ValueError(f"Unknown {town} landmark {kind}/{sid}")
    painted = kind=="206" and sid in painted_stop_ids(town)
    effect = data.effects.get(kind+"/"+sid,{})
    boxes = () if painted else tuple(_freeze(b) for b in effect.get("boxes",())
                if lane in (tuple(b["lane"]),tuple(b["reference_lane"])))
    group,source = tuple(map(str,row["group"])),row["source"]
    trigger,cycle,cycle_source = None,None,None
    static = uid is not None and sid in data.stock.get("junction_only", ())
    if static:
        group,source = (), "junction_only"
    elif uid is not None:
        trigger = _freeze(data.stock.get("trigger_bounds",{}).get(sid))
        cycle = data.stock.get("durations",{}).get(sid,row.get("cycle_s"))
        derived = generated_status(data.stock)
        if sid in data.groups:
            measured = sid in data.stock.get("measured_order_ids", data.groups)
            group,source = data.groups[sid], "stock_registry" if measured else derived
        if cycle is not None:
            if sid not in data.stock.get("durations", {}):
                cycle_source = row["source"]
            elif sid in data.stock.get("measured_duration_ids", data.stock["durations"]):
                cycle_source = "stock_registry"
            else:
                cycle_source = derived
    return Signal(uid,sid,kind,lane,tuple(row["stop_xyz"]),row["stop_yaw"],row["half_width"],
                  tuple(row["xyz"]),row["yaw"],row["source"],int(row["junction_id"]),
                  tuple(sorted(data.owners.get(sid,()))),group,source,tuple(cycle) if cycle else None,
                  tuple(_landmark(data.raw[i]) for i in indices),trigger,boxes,painted,
                  row.get("value"),row.get("unit"),cycle_source,static,
                  data.stock.get("registration_source") if uid is not None and not static and sid in data.groups else None)


@lru_cache(maxsize=220)
def _index(rid):
    if not re.fullmatch("[0-9]+",rid):
        raise ValueError("Expected decimal route ID")
    doc = _read(ROOT/"routes"/(rid+".json.gz"))
    summary,anchors = doc["summary"],doc["anchors"]
    town = summary["town"]
    data = _town(town)
    if (summary["id"]!=rid or summary["xodr_sha256"]!=data.meta["xodr_sha256"]
            or any(summary[key]!=len(anchors[key]) for key in ("lights","signs"))):
        raise ValueError("Wrong route signal metadata")
    lights = tuple(_reference(town,data,r,-i) for i,r in enumerate(anchors["lights"],1))
    signs = tuple(_reference(town,data,r,None) for r in anchors["signs"])
    by_id,by_lane,by_control = defaultdict(list),defaultdict(list),defaultdict(list)
    for ref in lights+signs:
        by_id[ref.id].append(ref)
        by_lane[ref.lane].append(ref)
        for lane in dict.fromkeys(b["lane"] for b in ref.component_boxes):
            by_control[lane].append(ref)
    return SignalIndex(rid,town,summary["xodr_sha256"],lights,signs,
                       MappingProxyType({r.uid:r for r in lights}),_freeze(by_id),_freeze(by_lane),
                       _freeze(by_control),_freeze(data.stock.get("placed_stops",())))


def signal_index(route_id):
    """Load once per route. Parallel worlds share metadata and no phase state."""
    return _index(str(route_id))
