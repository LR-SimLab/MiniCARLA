"""Upright static OBBs in CARLA world metres and signed SAT gaps.

Boxes have seven columns: centre xyz, yaw radians, half extents xyz. A gap is
a separating-axis projection, not the Euclidean distance between meshes.
"""
from pathlib import Path
import json
import numpy as np
from .snapshot import Snapshot, SOLID


def _boxes(values):
    b = np.asarray(values, dtype=np.float64)
    if b.ndim!=2 or b.shape[1]!=7 or not np.isfinite(b).all() or (b[:,4:]<=0).any():
        raise ValueError("Expected finite [K,7] boxes with positive half extents")
    return b


def ego_box(profile):
    """Read a CARLA vehicle export or a local bounding_box dictionary."""
    if not isinstance(profile, dict):
        profile = json.loads(Path(profile).read_text(encoding="utf-8-sig"))
    box = profile.get("bounding_box",profile)
    pitch,yaw,roll = np.radians(box["rotation"])
    if not np.allclose([pitch,roll],0.,atol=1.e-5):
        raise ValueError("Local box pitch and roll must be zero")
    b = [*box["location"], yaw, *box["extent"]]
    return _boxes([b])[0].astype(np.float32)


def world_boxes(states, local):
    a = np.asarray(states,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=7 or not np.isfinite(a).all():
        raise ValueError("Expected finite [T,7] x,y,z,yaw,vx,vy,yaw_rate")
    if isinstance(local,dict):
        local = ego_box(local)
    x,y,z,yaw,hx,hy,hz = _boxes([local])[0]
    c,s = np.cos(a[:,3]),np.sin(a[:,3])
    b = np.empty_like(a)
    b[:,0] = a[:,0]+c*x-s*y
    b[:,1] = a[:,1]+s*x+c*y
    b[:,2:4] = a[:,2:4]+[z,yaw]
    b[:,4:] = [hx,hy,hz]
    return b


def _sat(a,b):
    # Broadcast two upright OBB tables. SAT needs the two horizontal axes
    # from each box and the common vertical axis.
    ax,ay,az,at,al,aw,ah = a.T[:,:,None]
    bx,by,bz,bt,bl,bw,bh = b.T
    dx,dy = bx-ax,by-ay
    ac,asn,bc,bs = np.cos(at),np.sin(at),np.cos(bt),np.sin(bt)
    c = np.abs(ac*bc+asn*bs)
    s = np.abs(ac*bs-asn*bc)
    gap = np.abs(az-bz)-ah-bh
    np.maximum(gap,np.abs(dx*ac+dy*asn)-al-bl*c-bw*s,out=gap)
    np.maximum(gap,np.abs(dy*ac-dx*asn)-aw-bl*s-bw*c,out=gap)
    np.maximum(gap,np.abs(dx*bc+dy*bs)-bl-al*c-aw*s,out=gap)
    np.maximum(gap,np.abs(dy*bc-dx*bs)-bw-al*s-aw*c,out=gap)
    return gap


def nearest_boxes(states, local, boxes):
    """Minimum signed SAT gap and candidate index per frame. Empty: +inf,-1."""
    a,b = world_boxes(states,local),_boxes(boxes)
    result = np.full(len(a),np.inf)
    indices = np.full(len(a),-1,dtype=np.int64)
    if len(b):
        batch = max(1,250000//len(b))
        for i in range(0,len(a),batch):
            gap = _sat(a[i:i+batch],b)
            j = gap.argmin(axis=1)
            result[i:i+batch] = gap[np.arange(len(j)),j]
            indices[i:i+batch] = j
    return result,indices


def select_boxes(route,boxes,radius=8.):
    """Indices intersecting the XY route corridor, with a road-level Z gate.

    A half-sample margin prevents gaps between consecutive route samples.
    """
    a,b = np.asarray(route,dtype=np.float64),_boxes(boxes)
    if (a.ndim!=2 or a.shape[1]<3 or not len(a) or not np.isfinite(a[:,:3]).all()
            or not np.isfinite(radius) or radius<0):
        raise ValueError("Expected a finite nonempty xyz route and nonnegative radius")
    step = np.linalg.norm(np.diff(a[:,:3],axis=0),axis=1).max(initial=0.)
    pad = .5*step
    ext = np.hypot(b[:,4],b[:,5])+radius+pad
    rows = np.flatnonzero(((b[:,:2]+ext[:,None]>=a[:,:2].min(0)) &
                           (b[:,:2]-ext[:,None]<=a[:,:2].max(0))).all(1))
    if not len(rows):
        return rows
    x,y,z,yaw,hx,hy,hz = b[rows].T
    c,s = np.cos(yaw),np.sin(yaw)
    keep = np.zeros(len(rows),bool)
    batch = max(1,250000//len(rows))
    for i in range(0,len(a),batch):
        px,py,pz = a[i:i+batch,:3].T[:,:,None]
        dx,dy = px-x,py-y
        du = np.maximum(0.,np.abs(dx*c+dy*s)-hx)
        dv = np.maximum(0.,np.abs(dy*c-dx*s)-hy)
        keep |= ((du*du+dv*dv<=(radius+pad)**2) &
                 (z-hz<=pz+2.+pad) & (z+hz>=pz-.25-pad)).any(0)
    return rows[keep]


def candidates(raw,objects):
    """Return accepted proxy boxes, original export row numbers, and per-row audit."""
    boxes,rows,audit = [],[],[]
    for i,(r,o) in enumerate(zip(raw,objects,strict=True)):
        x,y,z,hx,hy,hz,pitch,yaw,roll = map(float,r)
        kind = "export"
        if o["label"] not in SOLID:
            kind = "excluded_class"
        elif not np.isfinite(r).all() or min(hx,hy)<.015 or hz<.15:
            kind = "tiny_or_invalid"
        elif max(abs(pitch),abs(roll))>np.radians(3.):
            kind = "tilted"
        elif o["label"]=="Poles" and max(hx,hy)>.35:
            # An assembly encloses air underneath the arm. A known CityLamp
            # pivot near its lower end provides a labelled, approximate post.
            px,py,pz = o["pose"][:3]
            u = (px-x)*np.cos(yaw)+(py-y)*np.sin(yaw)
            v = (py-y)*np.cos(yaw)-(px-x)*np.sin(yaw)
            if (o["name"].startswith("ArtificialLight_CityLamp") and 1.5<hx<2.5
                    and .1<hy<.3 and 3<hz<5 and abs(pz-z+hz)<.1
                    and abs(abs(u)-hx)<.35 and abs(v)<.03):
                x,y,hx = px,py,hy
                kind = "lamp_pivot_proxy"
            else:
                kind = "overhead_arm"
        elif (max(hx,hy)>8. or min(hx,hy)>1.8 or hz>8.
              or (o["label"] in ("GuardRail","Walls","Fences") and min(hx,hy)>.55)):
            kind = "oversized"
        audit.append(kind)
        if kind in ("export","lamp_pivot_proxy"):
            boxes.append([x,y,z,yaw,hx,hy,hz])
            rows.append(i)
    return np.asarray(boxes,np.float32).reshape(-1,7),np.asarray(rows,np.int64),np.asarray(audit)


class SceneGeometry:
    def __init__(self,directory,*,verify_map=True):
        src = Snapshot(directory,verify_map=verify_map)
        self.world,self.objects,self.raw = src.world,src.objects,src.boxes
        self.boxes,self.rows,self.audit = candidates(self.raw,self.objects)
        self.ids = np.array([self.objects[i]["id"] for i in self.rows],dtype=object)

    def select(self,route,radius=8.):
        """Return local obstacle [K,7] float32 world boxes and int64 export rows."""
        k = select_boxes(route,self.boxes,radius)
        return self.boxes[k],self.rows[k]

    def nearest(self,states,local):
        gap,k = nearest_boxes(states,local,self.boxes)
        ids = self.ids[k] if len(self.ids) else np.full(len(k),None,dtype=object)
        return gap,ids
