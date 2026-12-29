"""Offline UStaticMeshComponent data to the same PhysX scene as Drive4W.

The behavior tree owns creation and simulation enablement. Once enabled,
poses are read out of PhysX only, never applied from a script or reference log.
"""
import ctypes as C
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from .b2d_behavior_host import ConstructionProp, coords, transform
from .b2d_native import _Vec

ROOT=Path(__file__).resolve().parents[2]
ASSETS=ROOT/"data/decision-props"
FIXED=ROOT/"data/decision-props-fixed"
FIXED_SHA256="73ac4296063bab42903a18ef5d8196eba8f48f14238c31fb3c837aaa15a87a8d"
F3=C.c_float*3
CONE="static.prop.constructioncone"
INVADING_SOURCE="f2a685089d3de66dad4579b97db634de95ad32a36f8e09ad0aad46d9a82d8fe3"
INVADING_CACHES={
    "24854":"4b2ad3de9398744787f40e4801e47c1573fef06a6e9712cdd11e73c3ed33cb47",
    "26669":"c6745ed8e89107b65ce66add56458c970902857c82d0ab0668029d0fcb22d624",
    "26684":"1211e63e422cc9069803952c69fd616141a280164b955120cf49dbb14646c3da",
    "26557":"c0acb0869ccfb62ddd6761b234eaeea598eef7d1b5786433b430418d6a98c1cd",
    "26828":"fce381bec7fd3c525380104e62928e23892b6879933e9d8699207519de1e6595",
}


@lru_cache(5)
def invading_route(rid):
    """Resolve the saved post-setup state and the sole batch command, without a second prop export."""
    digest=INVADING_CACHES[rid]
    blob=(ROOT/"docs/b2d_semantics/behavior_cache"/(rid+".json.gz")).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=digest:
        raise ValueError("Stale InvadingTurn cache")
    data=json.loads(gzip.decompress(blob))
    if (data["scenario"]!="InvadingTurn" or data["digest"]!=INVADING_SOURCE
            or data["schema"]!=1 or data["route_id"]!=rid):
        raise ValueError("Unverified InvadingTurn source")
    batch,=[n for n in data["tree"][3] if n[0]=="BatchActorTransformSetter"]
    commands,=batch[1]
    initial=data["actors"][1:]
    if batch[2] or not initial or len(initial)!=len(commands):
        raise ValueError("Unexpected InvadingTurn batch")
    actors=[]
    for key,((name,parked,alive),(ref,dst)) in enumerate(zip(initial,reversed(commands),strict=True),1):
        target=dst["tf"]
        # invading_turn._create_obstacle stores a fresh transform at target.z-200.
        # request_new_actor tests 'prop' in the *filter*, not in the resolved ID.
        # Only the transient try_spawn_actor call before setup receives +0.2 m.
        expected=list(target)
        expected[2]=float(np.float32(target[2]-200.))
        if (not alive or name!="*constructioncone*" or ref!={"actor":key} or
                len(target)!=6 or not all(map(math.isfinite,target)) or parked!=expected):
            raise ValueError("Unexpected InvadingTurn cone identity, parking pose or order")
        request=list(target)
        request[2]=float(np.float32(target[2]+.2))
        actors.append(dict(actor_key=key,slot=key-1,type_id=CONE,spawn_pose=parked,
                           try_spawn_pose=request,target_pose=target,initial_simulate_physics=False,
                           simulate_physics=True,setter_order=len(commands)-key))
    return dict(scenario=data["scenario"],behavior_cache_sha256=digest,actors=actors)


class Part(C.Structure):
    _fields_=[("kind",C.c_uint32),("bytes",C.c_uint32),("stream",C.c_char_p),
              ("xyz",F3),("pyr",F3),("half",F3)]


@lru_cache(1)
def manifest():
    d=json.loads((ASSETS/"manifest.json").read_bytes())
    material=d["default_physical_material"]
    if (d["schema"]!=1 or [material[k] for k in ("density_g_cm3","raise_mass_to_power",
            "static_friction","dynamic_friction","restitution")]!=[1.,.75,.7,.7,.3]):
        raise ValueError("Unsupported prop physical material")
    return d


@lru_cache(1)
def fixed_manifest():
    raw=(FIXED/"manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=FIXED_SHA256:
        raise ValueError("Unexpected fixed prop manifest")
    d=json.loads(raw)
    base=manifest()
    if any(d[k]!=base[k] for k in ("schema","factory_sha256","default_physical_material","ue_git_blobs")):
        raise ValueError("Prop packs refer to different engines or factories")
    return d


@lru_cache(16)
def asset(name):
    root,doc=(ASSETS,manifest()) if name in manifest()["assets"] else (FIXED,fixed_manifest())
    row=doc["assets"][name]
    shapes=row["shapes"]
    if row["profile"]!="BlockAll" or row["mobility"]!="Movable" or row["trace"]!="CTF_UseSimpleAndComplex":
        raise ValueError("Unsupported component profile")
    return cooked_parts(root,shapes)


def cooked_parts(root,shapes):
    """Bind verified UE cooked streams and keep their storage owned by the Part array."""
    parts=(Part*len(shapes))()
    complex_bounds=[]
    for part,s in zip(parts,shapes):
        tag=s["kind"]
        part.kind=("MESH","CVXM","BOX").index(tag)
        if (s["scale"]!=[1.]*3 or s["simple_query"]!=(tag!="MESH") or
                s["simulation"]!=(tag!="MESH") or s["complex_query"]!=(tag=="MESH")):
            raise ValueError("Unsupported cooked mesh flags or scale")
        if tag!="BOX":
            sha=s["sha256"]
            if len(sha)!=64 or not all(k in "abcdef0123456789" for k in sha):
                raise ValueError("Invalid prop asset key")
            data=(root/"streams"/(sha+".px")).read_bytes()
            if len(data)!=s["stream_bytes"] or hashlib.sha256(data).hexdigest()!=sha:
                raise ValueError("Corrupt prop shape")
            part.bytes=len(data)
            part.stream=data
        else:
            part.half=F3(*s["extent_cm"])
        p=s["pose_cm"]
        part.xyz,part.pyr=F3(*p[:3]),F3(*p[3:])
        if tag=="MESH":
            if any(p):raise ValueError("Expected component-space query mesh")
            complex_bounds.append(s["bounds_cm"])
    if not complex_bounds or len(complex_bounds)==len(shapes):
        raise ValueError("Expected both simple and complex geometry")
    bounds=np.asarray(complex_bounds,np.float32)
    low=bounds[:,0].min(0)
    ext=(bounds[:,1].max(0)-low)*.5
    center=(low+ext)*.01
    return parts,tuple(map(float,center)),tuple(map(float,ext*.01))


def bind(host):
    if not (ASSETS/"manifest.json").is_file() or not hasattr(host.world.physics.lib,"px_prop_spawn"):
        return None
    rid=str(host.assets.id)
    if host.runtime.name=="InvadingTurn":
        return PropScene(host,invading_route(rid))
    row=manifest()["routes"].get(rid)
    if row is None:
        row=fixed_manifest()["routes"].get(rid)
    if row is None:return None
    raw=(ROOT/"docs/b2d_semantics/behavior_cache"/(rid+".json.gz")).read_bytes()
    if row["scenario"]!=host.runtime.name or row["behavior_cache_sha256"]!=hashlib.sha256(raw).hexdigest():
        raise ValueError("Cooked props refer to a different scene")
    return PropScene(host,row)


class PropScene:
    def __init__(self,host,row):
        physics=self.physics=host.world.physics
        self.start=host.background_slots
        self.stop=self.start+len(row["actors"])
        self.actors={}
        # Both fixed and scripted props occupy a contiguous prefix. Never
        # suppress a walker or a vehicle if a future scenario interleaves them.
        if {i for i,a in host.runtime.world.actors.items() if isinstance(a,ConstructionProp)}!=set(range(1,1+len(row["actors"]))):
            raise ValueError("Unexpected prop and traffic slot layout")
        for i,r in enumerate(row["actors"],1):
            a=host.runtime.world.actors[i]
            if (r["actor_key"]!=i or r["slot"]!=i-1 or a.id!=i or not isinstance(a,ConstructionProp)
                    or a.type_id!=r["type_id"] or a.enabled):
                raise ValueError("Incorrect original prop roster")
            _,center,extent=asset(a.type_id)
            a.size=extent[:2]
            a.bounding_box=NS(location=_Vec(*center),extent=_Vec(*extent))
            a.cooked_geometry=(*center,*a.size)
            self.actors[i]=a
        self.state={}
        self.floor=host.runtime.world.floor
        self.frame=np.zeros((len(self.actors),12),np.float32)
        self.spawn=physics.lib.px_prop_spawn
        self.spawn.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_float),C.POINTER(Part),C.c_int]
        self.modify=physics.lib.px_prop_enable
        self.modify.argtypes=[C.c_void_p,C.c_int,C.c_int]
        self.read=physics.lib.px_prop_read
        self.read.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p]
        self.spawn.restype=self.modify.restype=self.read.restype=C.c_int

    def publish(self):
        for i,a in self.actors.items():
            slot=self.start+i-1
            t=a.pending_pose or a.transform
            if not a.is_alive or t.location.z < self.floor-30.:
                if i in self.state:
                    if self.modify(self.physics.handle,slot,-1):raise RuntimeError("Cannot retire prop")
                    del self.state[i]
                continue
            if i not in self.state:
                r=t.rotation
                pose=(C.c_float*6)(*coords(t.location),r.yaw,math.degrees(r.pitch),math.degrees(r.roll))
                parts,_,_=asset(a.type_id)
                status=self.spawn(self.physics.handle,slot,pose,parts,len(parts))
                if status:raise RuntimeError(f"Cannot spawn {a.type_id}, status {status}")
                self.state[i]=False
            elif a.pending_pose is not None:
                raise ValueError("Unexpected second construction prop teleport")
            if a.enabled!=self.state[i]:
                if self.modify(self.physics.handle,slot,int(a.enabled)):raise RuntimeError("Cannot enable prop")
                self.state[i]=a.enabled

    def observe(self):
        if self.read(self.physics.handle,self.start,len(self.actors),self.frame.ctypes.data):
            raise RuntimeError("Cannot read prop poses")
        for i,enabled in self.state.items():
            a=self.actors[i]
            p=self.frame[i-1]
            if p[9]<=0 or p[10]!=len(asset(a.type_id)[0]) or bool(p[11])!=enabled:
                raise RuntimeError("Unexpected body state after simulated tick")
            a.transform=transform(p[:6].tolist())
            a.pending_pose=None
            a.v=_Vec(*map(float,p[6:9]))
            a.speed=math.hypot(a.v.x,a.v.y)
