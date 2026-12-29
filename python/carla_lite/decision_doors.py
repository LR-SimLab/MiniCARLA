"""Bench2Drive's FL door is a constrained body owned by the existing parked car.

The command and the measured leaf have distinct lifetimes. The former is a
ScenarioRunner request. The latter exists only after OpenDoorPhys and until
the body or the vehicle's physics state is reset.
"""
import ctypes as C
from functools import lru_cache
import hashlib
import json
import math
import numpy as np

from .b2d_speed_limits import _axes
from .decision_props import Part, ROOT, cooked_parts

PACK=ROOT/"data/decision-doors"
SHA="a81eb8ceedc82a78d10f049c5fc7f74bc636293d0371faa94ed817ca5ac714af"
UID=1<<33


@lru_cache(2)
def leaf(model):
    blob=(PACK/"manifest.json").read_bytes()
    if hashlib.sha256(blob).hexdigest()!=SHA:
        raise ValueError("Unrecognised CARLA door package")
    d=json.loads(blob)
    m=d["models"][model]
    c=m["constraint"]["ConstraintInstance"]
    limit=c["ProfileInstance"]["ConeLimit"]
    if (m["door"]!=0 or m["door_name"]!="FL" or m["DoorOpenStrength_override"] is not None
            or limit["Swing2Motion"]!="ACM_Locked" or limit["Swing1Motion"]!="ACM_Limited"):
        raise ValueError("Unsupported CARLA hinge")
    # FConeConstraint::FConeConstraint leaves the locked Swing2 at 45 degrees.
    args=(C.c_float*17)(*m["component_pose_cm"],*m["constraint_pose_cm"],m["mass_kg"],
          c["AngularRotationOffset"][1],limit["Swing1LimitDegrees"],
          limit.get("Swing2LimitDegrees",45.),d["DoorOpenStrength"])
    parts,_,_=cooked_parts(PACK,m["shapes"])
    convex,=(s for s in m["shapes"] if s["kind"]=="CVXM")
    if any(convex["pose_cm"]):
        raise ValueError("Expected vehicle component-space convex mesh")
    lo,hi=np.array(convex["bounds_cm"])*.01
    return args,parts,(hi+lo)*.5,(hi-lo)*.5


def bind(host):
    if host.runtime.name!="VehicleOpensDoorTwoWays" or not hasattr(host.world.physics.lib,"px_fleet_open_fl"):
        return None
    return DoorScene(host)


class DoorScene:
    def __init__(self,host):
        owner,=(v for v in host.runtime.world.drives.values() if getattr(v,"parked",False))
        self.owner=owner
        self.slot=host.background_slots+owner.scenario_id-1
        self.uid=self.slot+1
        self.args,self.parts,self.center,self.extent=leaf(owner.type_id)
        p=host.world.physics
        self.ref=(p.handle,self.slot,owner.id)
        self.open=p.lib.px_fleet_open_fl
        self.close=p.lib.px_fleet_close_fl
        self.read=p.lib.px_fleet_read_fl
        common=[C.c_void_p,C.c_int,C.c_int]
        self.open.argtypes=common+[C.POINTER(C.c_float),C.c_int,C.POINTER(Part),C.c_int]
        self.close.argtypes=common
        self.read.argtypes=common+[C.c_void_p,C.c_int]
        self.open.restype=self.close.restype=self.read.restype=C.c_int
        self.state=np.empty(16,np.float32)
        self.requested=False
        self.measured=None

    def publish(self):
        if not self.owner.is_alive:return
        code=self.owner.door
        if code is not None and code!=0:
            raise ValueError("Bench2Drive door pack covers front-left only")
        if self.requested==(code is not None):return
        if code is None:
            status=self.close(*self.ref)
        else:
            status=self.open(*self.ref,self.args,len(self.args),self.parts,len(self.parts))
        if status:raise RuntimeError(f"CARLA FL command failed, status {status}")
        self.requested=code is not None

    def observe(self):
        self.measured=None
        if not self.requested or not self.owner.is_alive:return
        p=self.state
        n=self.read(*self.ref,p.ctypes.data,len(p))
        if n==0:return
        if n!=1 or p[12]!=self.args[12] or p[15]!=len(self.parts) or not np.isfinite(p).all():
            raise RuntimeError("Invalid PhysX door readout")
        yaw,pitch,roll=map(math.radians,p[3:6])
        axes=_axes(yaw,pitch,roll)
        r=self.center@axes
        # Actual projection of all 8 corners of the local collision AABB
        # onto the yaw axes. Contact uses the cooked CVXM, never this box.
        half=self.extent@np.abs(axes@_axes(yaw).T)
        pos=p[:3]+r
        vx,vy,_=p[6:9]+np.cross(p[9:12],r)
        row=(*map(float,pos),yaw,float(vx),float(vy),*map(float,half[:2]),4.,0.)
        self.measured=dict(parent_uid=self.uid,type_id=self.owner.type_id,vehicle_door=0,
             vehicle_door_name="FL",pose_m_deg=tuple(map(float,p[:6])),
             angular_velocity_rad_s=tuple(map(float,p[9:12])),velocity_m_s=tuple(map(float,p[6:9])),
             mass_kg=float(p[12]),relative_yaw_deg=float(p[13]),swing_z_rad=float(p[14]),
             shape_count=int(p[15]),row=row)
