"""Bench2Drive static.prop.mesh cars in the same vehicle scene and semantic snapshot."""
from __future__ import annotations
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import numpy as np

from .b2d_map_assets import PROJECT
from .b2d_speed_limits import _axes
from .decision_parking import Parking

ROOT=PROJECT/"data"/"decision-parked"
SHA="18cf93b71c7a9984e6e10b0a540df0452df928a38c45b4f9f56c3781149f7139"
UID=1<<32
TYPE="static.prop.mesh"


@lru_cache(1)
def _catalog():
    raw=(ROOT/"manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA:
        raise ValueError("Wrong CARLA parked vehicle archive")
    m=json.loads(raw)
    if m["material"]["source"]!="DefaultPhysicalMaterial" or m["type_id"]!=TYPE:
        raise ValueError("Invalid static vehicle material or blueprint")
    meshes={}
    for asset,desc in m["assets"].items():
        parts={}
        for s in desc["shapes"]:
            k=s["kind"]
            if (k in parts or k not in ("MESH","CVXM") or s["profile"]!="BlockAll" or
                    s["scale"]!=[1]*3 or s["pose_cm"]!=[0]*6 or
                    (s["simulation"],s["simple_query"],s["complex_query"])!=(k=="CVXM",k=="CVXM",k=="MESH")):
                raise ValueError("Invalid static vehicle collision role")
            h=s["sha256"]
            b=(ROOT/"streams"/(h+".bin")).read_bytes()
            if hashlib.sha256(b).hexdigest()!=h or not b.startswith(b"NXS\x01"+k.encode()):
                raise ValueError("Invalid parked car PhysX stream")
            parts[k]=(b,len(b),bytes.fromhex(h))
        meshes[asset]=(*parts["CVXM"],*parts["MESH"])
    return m,meshes


@dataclass(frozen=True)
class Record:
    slots:tuple
    ids:np.ndarray
    transforms:np.ndarray
    rows:np.ndarray
    diagonal:np.ndarray
    missing:bool


@lru_cache(256)
def _place(rid,blocker,position):
    # Only cache the pure selection. Never share actors, visibility or filters.
    scene=Parking(rid,blocker_model=blocker)
    slots=tuple(scene.update(position))
    m,_=_catalog()
    n=len(slots)
    rows=np.zeros((n,10),np.float32)
    transforms=np.empty((n,7),np.float32)
    ids=np.empty(n,np.int64)
    for i,r in enumerate(slots):
        if r.scale!=m["spawn_scale"]:raise ValueError("Changed parked vehicle scale")
        bounds=m["assets"][r.asset]["bounds_m"]
        ids[i]=UID+r.slot_id
        transforms[i]=(*r.pose,r.scale)
        pitch,yaw,roll=map(math.radians,r.pose[3:])
        rows[i,:3]=np.asarray(r.pose[:3])+(np.asarray(bounds["center"])*r.scale)@_axes(yaw,pitch,roll)
        rows[i,3]=yaw
        rows[i,6:8]=np.asarray(bounds["extent"][:2])*r.scale
        rows[i,8]=1
    diagonal=np.hypot(rows[:,6],rows[:,7])
    if len(np.unique(ids))!=n:raise ValueError("Duplicate parked car identity")
    for a in (ids,transforms,rows,diagonal):a.setflags(write=False)
    return Record(slots,ids,transforms,rows,diagonal,scene.occupancy_missing)


@lru_cache(2)
def _api(lib):
    for f in (lib.px_fleet_parked_clear,lib.px_fleet_parked_count):
        f.argtypes=[ct.c_void_p]
        f.restype=ct.c_int
    f=lib.px_fleet_parked
    f.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]+[ct.c_char_p,ct.c_int,ct.c_char_p]*2
    f.restype=ct.c_int
    return lib


class ParkedScene:
    def __init__(self,host,position):
        self.physics=host.world.physics
        self.api=_api(self.physics.lib)
        blocker=None
        if host.assets.scenario=="ParkingCrossingPedestrian":
            actor=host.runtime.world.actors.get(1)
            if actor is not None:blocker=actor.type_id
        self.record=q=_place(host.assets.id,blocker,tuple(map(float,position[:3])))
        self.first=len(host.slots.overlays)
        if q.missing:host.gaps.add("parking_occupancy_unverified")
        # Original capture issues one batch after scenario_tree.tick_once on
        # i=0. It is absent from the just-latched snapshot, visible at i=1.
        _,meshes=_catalog()
        try:
            for i,r in enumerate(q.slots):
                status=self.api.px_fleet_parked(self.physics.handle,self.first+i,
                          q.transforms[i].ctypes.data,*meshes[r.asset])
                if status:raise RuntimeError(f"Native static mesh {r.asset} failed ({status})")
            if self.count()!=len(q.slots):raise RuntimeError("Incomplete parked mesh batch")
        except Exception:
            self.clear()
            raise
        host.slots.parked={self.first+i:(int(uid),TYPE) for i,uid in enumerate(q.ids)}
        self.radius=host.parked_radius
        self.frame=-1
        self.indices=()

    def count(self):
        return self.api.px_fleet_parked_count(self.physics.handle)

    def clear(self):
        if self.api.px_fleet_parked_clear(self.physics.handle):
            raise RuntimeError("Cannot retire parked bodies")

    def visible(self,host):
        if self.frame!=host.frame:
            q=self.record
            self.frame=host.frame
            self.indices=()
            if self.frame>0 and len(q.rows):
                x,y=host.output["state"][:2]
                self.indices=np.flatnonzero((q.rows[:,0]-x)**2+(q.rows[:,1]-y)**2
                                             <=(self.radius+q.diagonal)**2)
        return self.indices

    def details(self,frame):
        if frame<=0:return []
        return [dict(id=int(uid),type_id=TYPE,slot_id=r.slot_id,asset=r.asset,
                     pose=r.pose,scale=r.scale,world_row=row.tolist())
                for uid,r,row in zip(self.record.ids,self.record.slots,self.record.rows,strict=True)]
