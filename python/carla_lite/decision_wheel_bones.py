"""Bind verified UE PhysicsAsset wheel bones to the PhysX-only overlap adapter."""
import ctypes as C
from functools import lru_cache
from hashlib import sha256
import json
import numpy as np

from .fleet_spawn import SPAWN,REVISION,assets

BONES=SPAWN.with_name("decision-wheel-bones.json")
DIGEST="52a5aeb19fb278fff6dd538b9d50cb908166f2961c79056902a69fcac8a2b643"
HERO="vehicle.lincoln.mkz_2020"


@lru_cache(1)
def pack():
    raw=BONES.read_bytes()
    if sha256(raw).hexdigest()!=DIGEST:
        raise ValueError("Unrecognized wheel bone asset")
    meta=json.loads(raw)
    if meta["ue_commit"]!=REVISION or meta["spawn_sha256"]!=sha256(SPAWN.read_bytes()).hexdigest():
        raise ValueError("Wheel bones and spawn registration do not match")
    models=meta["models"]
    _,_,spheres,_,order=assets()
    rows=np.empty((len(order),4,14),np.float32)
    for i,key in enumerate(order):
        m=models[key]
        root=m["root"]
        if root["index"]!=0 or len(m["wheels"])!=4:
            raise ValueError("Expected four vehicle wheels with a root")
        for j,b in enumerate(m["wheels"]):
            p=b["pose"]
            if (p["parent"]!=0 or b["wheel"]!=j or
                    not np.array_equal(spheres[i,j],np.asarray(b["reference_cm"],np.float32))):
                raise ValueError("Unexpected wheel reference in "+key)
            scaled=np.asarray(root["scale"],np.float32)*np.asarray(p["scale"],np.float32)
            rows[i,j]=(*b["pivot_cm"],*(scaled*np.asarray(b["center_cm"],np.float32)),
                       *root["xyzw"],*p["xyzw"])
    if not np.isfinite(rows).all():
        raise ValueError("Non-finite wheel pose")
    rows.setflags(write=False)
    return rows,order.index(HERO)+1,order


def attach(physics,names):
    rows,hero,order=pack()
    if tuple(names[:len(order)])!=order:
        raise ValueError("Wheel catalog registration order changed")
    fn=physics.lib.px_signal_wheel_bones
    fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int]
    fn.restype=C.c_int
    rc=fn(physics.handle,rows.ctypes.data,len(rows),hero)
    if rc:raise RuntimeError(f"Unverified wheel bone geometry ({rc})")
    return len(rows)


def snapshot(physics,actor=0):
    """Four ordered rows of global cm [x,y,z,r], pitch/yaw degrees and jounce cm."""
    if not physics._free.alive:raise RuntimeError("Closed wheel scene")
    if type(actor) is not int or not 0<=actor<2**32:raise ValueError("Invalid actor")
    fn=physics.lib.px_signal_bone_snapshot
    fn.argtypes=[C.c_void_p,C.c_uint32,C.c_void_p,C.c_int]
    fn.restype=C.c_int
    out=np.empty((4,7),np.float32)
    rc=fn(physics.handle,actor,out.ctypes.data,out.size)
    if not rc:return None
    if rc!=4 or not np.isfinite(out).all() or np.any(out[:,3]<=0):
        raise ValueError(f"Invalid wheel pose ({rc})")
    return out
