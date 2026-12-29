"""Component overlaps at SpawnActor, using the Drive4W scene and original filters."""
import ctypes as C
from functools import lru_cache
import hashlib
import json
import math
import numpy as np
from .fleet_models import ROOT, _records

SPAWN=ROOT.parent/"decision-spawn.json"
REVISION="e9d9e60c85f643e10eeb03f42f61554d18dcb30f"
PARTS=("body","body_2","wheel_fl","wheel_fr","wheel_rl","wheel_rr",
       "bone_fl","bone_fr","bone_rl","bone_rr")


def spawn_z(z, vertical_shift=0., provider_offset=0.):
    """Reproduce the two separate writes to carla.Location.z in metres.

    BackgroundActivity first adds a Location (both operands are floats).
    RouteScenario adds the exactly representable 0.5 m instead. A single
    request then reads that float from Python and adds CDP's double offset.
    """
    first = np.float32(z) + np.float32(vertical_shift)
    return np.float32(float(first) + float(provider_offset))


@lru_cache(1)
def assets():
    doc=json.loads(SPAWN.read_bytes())
    if doc["schema"]!=1 or doc["ue_commit"]!=REVISION:
        raise ValueError("Unsupported vehicle overlap export")
    models=doc["models"]
    rows=_records()
    for file in ("runtime.json","derived.json") if len(rows)>12 else ("runtime.json",):
        if doc["sources"][file]!=hashlib.sha256((ROOT/file).read_bytes()).hexdigest():
            raise ValueError("Wheel bones and selected Drive4W pack differ")
    wheel=doc["wheel_shape"]
    with np.load(ROOT.parent/"cooked-mkz-town01/scene.npz",allow_pickle=False) as z:
        data=z["wheel_stream"].tobytes()
    dig=hashlib.sha256(data).digest()
    if dig.hex()!=wheel["sha256"] or len(data)!=wheel["length"] or not data.startswith(b"NXS\x01CVXM"):
        raise ValueError("Bad UE wheel convex stream")
    bounds=np.array(wheel["box_extent_cm"],np.float32)
    bones=np.array([models[k]["spheres_cm"] for k,*_ in rows],np.float32)
    if (bounds.shape!=(3,) or not np.isfinite(bounds).all() or np.any(bounds<=0)
            or bones.shape!=(len(rows),4,4) or not np.isfinite(bones).all() or np.any(bones[:,:,3]<=0)):
        raise ValueError("Missing UE wheel dimensions")
    keys=[dig]
    for k,_,hull,_,extra in rows:
        if models[k]["other_bodies"]:raise ValueError("Unhandled skeletal shapes in "+k)
        keys.extend((hashlib.sha256(hull).digest(),
                     hashlib.sha256(extra[0]).digest() if extra and extra[0] else bytes(32)))
    bounds.setflags(write=False)
    bones.setflags(write=False)
    return data,bounds,bones,b"".join(keys),tuple(r[0] for r in rows)


def attach_wheels(physics):
    """Register the verified Wheel_Shape for ego and future Drive4W actors."""
    data, bounds, _, keys, _ = assets()
    fn = physics.lib.px_fleet_drive_wheels
    fn.argtypes = [C.c_void_p, C.c_char_p, C.c_int, C.c_void_p, C.c_char_p]
    fn.restype = C.c_int
    status = fn(physics.handle, data, len(data), bounds.ctypes.data, keys[:32])
    if status:
        raise RuntimeError(f"Cannot mount verified convex wheel geometry ({status})")


def mounted_wheels(fleet, slot=-1):
    """Read SDK geometry, offsets, pose, material and exact query/sim masks."""
    px = fleet.world.physics
    if not px._free.alive: raise RuntimeError("Closed scene")
    fn = px.lib.px_fleet_drive_shapes
    fn.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_void_p, C.c_int]
    fn.restype = C.c_int
    geometry = np.empty((4,17),np.float32)
    masks = np.empty((4,8),np.uint32)
    n = fn(px.handle,slot,geometry.ctypes.data,masks.ctypes.data,4)
    if n == 0:
        return None
    if n != 4:
        raise ValueError(f"Could not read Drive4W convex shapes ({n})")
    return geometry,masks


class SpawnChecks:
    def __init__(self,fleet,single_lift):
        self.physics=fleet.world.physics
        self.single_lift=single_lift
        self.models=fleet._ensure_models()
        self.checks=0
        self.rejections=[]
        self.fn=self.physics.lib.px_fleet_spawn_overlap
        self.fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_void_p]
        self.fn.restype=C.c_int
        if not getattr(fleet,"_spawn_ready",False):
            if getattr(fleet,"_bikes",False):
                from .decision_bike_native import spawn_assets
                data,bounds,bones,keys,order=spawn_assets()
            else:
                data,bounds,bones,keys,order=assets()
            if self.models!={k:i for i,k in enumerate(order,1)}:
                raise ValueError("Spawn checks require the registered CARLA vehicle order")
            register=self.physics.lib.px_fleet_spawn_assets
            register.argtypes=[C.c_void_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p,C.c_char_p,C.c_int]
            register.restype=C.c_int
            status=register(self.physics.handle,data,len(data),bounds.ctypes.data,bones.ctypes.data,
                            keys,len(self.models))
            if status:raise RuntimeError(f"Invalid component overlap data ({status})")
            if hasattr(self.physics.lib,"px_signal_wheel_bones"):
                from .decision_wheel_bones import attach
                self.physics.wheel_bone_models=attach(self.physics,order)
            fleet._spawn_ready=True

    def query(self,rows,*,live=True):
        """Each row is [model code, xyz m, BA lift m, pitch, yaw, roll deg]."""
        if not self.physics._free.alive:raise RuntimeError("Closed scene")
        poses=np.ascontiguousarray(rows,dtype=np.float32)
        if poses.ndim!=2 or poses.shape[1]!=8 or not len(poses) or not np.isfinite(poses).all():
            raise ValueError("Expected a candidate and optional pending poses")
        info=(C.c_int*5)()
        code=self.fn(self.physics.handle,poses.ctypes.data,len(poses),int(live),info)
        if code<0:raise RuntimeError(f"PhysX spawn query failed ({code})")
        return code,tuple(info)

    def _row(self,actor,lift):
        t=actor.transform
        p,r=t.location,t.rotation
        # Use the same final request as BenchWorld._stage_drives. The SDK
        # overlap query must not add the BA shift a second time.
        cd=0. if getattr(actor,"batch_spawn",False) else self.single_lift
        z=spawn_z(p.z,lift,cd)
        return (self.models[actor.type_id],p.x,p.y,z,0.,math.degrees(r.pitch),r.yaw,math.degrees(r.roll))

    def __call__(self,candidate,pending,vertical_shift,*,pending_cdp=()):
        if candidate.type_id not in self.models:return None
        queued=[a for a in pending if a.type_id in self.models]
        if len(queued)!=len(pending):return None
        row=self._row(candidate,vertical_shift)
        rows=[row]+[self._row(a,vertical_shift) for a in queued]
        for actor in pending_cdp:
            if actor.type_id not in self.models:return None
            queued.append(actor)
            rows.append(self._row(actor,0.))
        code,(src,part,kind,slot,index)=self.query(rows)
        self.checks+=1
        if code:
            if part>=10:
                label=f"body_{part-7}"
            else:
                if part in (8,9):
                    from .decision_bike_native import BIKES
                    if candidate.type_id in BIKES:
                        part=17-part  # bicycle rear order is right, left
                label=PARTS[part]
            self.rejections.append(dict(model=candidate.type_id,check=self.checks,part=label,
                xyz_m=(row[1],row[2],row[3]+row[4]),kind=kind,slot=slot,
                pending=queued[index-1].id if src==2 else None))
        return code
