"""Extract narrow sidewalk entrances from route-normal CARLA ray sweeps.

The only spatial inputs are a cached town, static environment objects and two
independent surveys. Vehicle states, contact traces and policies are never read.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

THICKNESS = .05


def _load(path,route,number):
    data = Path(path).read_bytes()
    scans = [json.loads(row) for row in data.splitlines()]
    s = np.arange(5*(len(route)-1)+1)/5.
    if len(scans)!=len(s)*2:
        raise ValueError("Truncated route survey")
    k = np.arange(len(route))
    a = np.column_stack([np.interp(s,k,col) for col in route.T[:3]])
    a[:,2]+=.045
    yaw = np.interp(s,k,np.unwrap(route[:,3].astype(float)))
    direction = np.column_stack((-np.sin(yaw),np.cos(yaw),np.zeros_like(s)))
    if (any((row["route"],row["arc_m"],row["side"])!=(number,s[i//2],2*(i%2)-1)
            for i,row in enumerate(scans)) or
            not np.allclose([row["start"] for row in scans],np.repeat(a,2,axis=0),rtol=0,atol=.001) or
            not np.allclose([row["end"] for row in scans],
                            (a[:,None,:]+direction[:,None,:]*np.array([-10,10])[None,:,None]).reshape(-1,3),
                            rtol=0,atol=.001)):
        raise ValueError("Survey origin, heading, side or route mismatch")
    pts = np.full((len(scans),3),np.nan)
    for i,r in enumerate(scans):
        hits = [h["location"] for h in r["hits"] if h["label"]=="Sidewalks"]
        if not hits:
            continue
        origin = a[i//2]
        pos = np.asarray(hits,float)
        delta = pos-origin
        u = direction[i//2]*(2*(i%2)-1)
        d = delta@u
        if (not np.isfinite(delta).all() or np.max(abs(delta-d[:,None]*u))>.002
                or d.max()>10.002 or d.min()<-.002):
            raise ValueError("Hit outside its source ray")
        if d.min()>1.5:
            pts[i] = pos[d.argmin()]
    meta = dict(file=str(path),sha256=hashlib.sha256(data).hexdigest(),rays=len(scans),
                hits=int(np.isfinite(pts[:,0]).sum()),route_sha256=hashlib.sha256(route.tobytes()).hexdigest())
    return pts,np.repeat(direction[:,:2],2,axis=0)*np.tile([-1.,1.],len(s))[:,None],meta


def _match(pts,scene,lanes):
    """Find plausible sidewalk parents and reject points deep inside any driving lane."""
    rows = np.array([i for i,o in enumerate(scene.objects) if o["label"]=="Sidewalks"],dtype=int)
    b = scene.raw[rows].astype(float)
    rows = rows[(b[:,2]+b[:,5]>.045)&(b[:,2]+b[:,5]<.2)]
    b = scene.raw[rows].astype(float)
    x,y,z,hx,hy,hz,_,yaw,_ = b.T
    c,s = np.cos(yaw),np.sin(yaw)
    lanes = np.asarray(lanes,dtype=float)
    parents = np.full(len(pts),-1,int)
    valid = np.flatnonzero(np.isfinite(pts[:,0]))
    excluded = Counter()
    for start in range(0,len(valid),256):
        ids = valid[start:start+256]
        q = pts[ids]
        dx,dy = q[:,0,None]-x,q[:,1,None]-y
        # Prefer a small containing object near a physical edge. Several
        # components can overlap, so this is association, not a measured ID.
        du = hx-np.abs(dx*c+dy*s)
        dv = hy-np.abs(dy*c-dx*s)
        inside = (du>=-.025)&(dv>=-.025)&(abs(q[:,2,None]-z)<=hz+.025)
        excluded["ambiguous_parent_samples"]+=int((inside.sum(1)>1).sum())
        ok = inside.any(1)
        excluded["no_parent"]+=int((~ok).sum())
        if not ok.any():
            continue
        best = np.where(inside,np.abs(np.minimum(du,dv))+.001*(hx+hy),np.inf).argmin(1)
        parents[ids[ok]]=rows[best[ok]]
        gate = ((lanes[:,:2]>=q[:,:2].min(0)-6.) & (lanes[:,:2]<=q[:,:2].max(0)+6.)).all(1)
        lx,ly,lz,ang,width = lanes[gate,:5].T
        lc,ls = np.cos(ang),np.sin(ang)
        dx,dy = q[:,0,None]-lx,q[:,1,None]-ly
        interior = ((abs(dx*lc+dy*ls)<.6)&(abs(dy*lc-dx*ls)<width*.5-.25)&
                    (abs(q[:,2,None]-lz)<.5)).any(1)
        excluded["lane_interior"]+=int((ok&interior).sum())
        parents[ids[interior]]=-1
    return parents,dict(excluded)


def segments(xy,rays,valid,tolerance=.01):
    """Inclusive vertex ranges. Split at misses, tangential rays and changes of direction."""
    delta = np.diff(xy,axis=0)
    ds = np.linalg.norm(delta,axis=1)
    forward = np.abs(delta[:,0]*rays[:-1,1]-delta[:,1]*rays[:-1,0])
    span = valid[:-1]&valid[1:]&(ds>.025)&(ds<=.65)&(forward>=.38*ds)
    angles = np.arctan2(delta[:,1],delta[:,0])
    abrupt = np.cos(np.diff(angles))<np.cos(np.deg2rad(50))
    starts = np.flatnonzero(span & np.r_[True,~span[:-1]|abrupt])
    ends = np.flatnonzero(span & np.r_[~span[1:]|abrupt,True])+1
    for first,last in zip(starts,ends):
        if last-first<2:
            continue
        pending = [(int(first),int(last))]
        while pending:
            i,j = pending.pop()
            d = xy[j]-xy[i]
            length = np.linalg.norm(d)
            if length<1.e-5:
                continue
            p = xy[i:j+1]-xy[i]
            distance = np.abs(p[:,0]*d[1]-p[:,1]*d[0])/length
            pivot = int(distance.argmax())
            if distance[pivot]>tolerance and 0<pivot<j-i:
                pending.extend([(i+pivot,j),(i,i+pivot)])
            else:
                yield i,j


def _trim(a,b,previous):
    """Subtract directly overlapping portions of parallel, previously surveyed faces."""
    t = b-a
    length = np.linalg.norm(t)
    t /= length
    n = np.array([-t[1],t[0]])
    available = [(0.,length)]
    for lo,hi in previous:
        if max(abs((lo-a)@n),abs((hi-a)@n))>.015:
            continue
        left,right = sorted(((lo-a)@t,(hi-a)@t))
        parts = []
        for x,y in available:
            if left>=y or right<=x:
                parts.append((x,y))
                continue
            if left>x:
                parts.append((x,left))
            if right<y:
                parts.append((right,y))
        available = parts
    for x,y in available:
        if y-x>.025:
            yield a+t*x,a+t*y


def face_ends(item):
    if "face" in item:
        return np.asarray(item["face"],float)
    k = item["axis"]
    b = np.asarray(item["box"])
    p = np.vstack([b[:2],b[:2]])
    p[:,k] = item["edge_m"]
    p[:,1-k]+=np.array([-1,1])*b[5-k]
    return p


def add_route(path,scene,m,number,curbs):
    route = m.route(number)[20:]
    pts,dirs,meta = _load(path,route,number)
    parents,meta["audit"] = _match(pts,scene,m.points)
    meta["accepted_samples"] = int((parents>=0).sum())
    previous = [face_ends(item) for item in curbs]
    initial = len(curbs)
    for off in range(2):
        xy = pts[off::2,:2]
        rays = dirs[off::2]
        ids = parents[off::2]
        for i,j in segments(xy,rays,ids>=0):
            d = xy[j]-xy[i]
            inward = np.array([-d[1],d[0]])/np.linalg.norm(d)
            inward *= np.sign(inward@rays[(i+j)//2])
            if (rays[i:j+1]@inward<.25).any():
                continue
            parent_counts = Counter(map(int,ids[i:j+1]))
            row = parent_counts.most_common(1)[0][0]
            parent = {k:scene.objects[row][k] for k in ("row","id","name","label")}
            height = float(scene.raw[row,2]+scene.raw[row,5])
            for a,b in _trim(xy[i],xy[j],previous):
                center = (a+b)*.5+inward*THICKNESS*.5
                box = [*center,height*.5,float(np.arctan2(d[1],d[0])),
                       float(np.linalg.norm(b-a)*.5),THICKNESS*.5,height*.5]
                item = dict(parent=parent,source="route_normal",survey=number,index=len(curbs),
                            side=2*off-1,face=[a.tolist(),b.tolist()],box=list(map(float,box)),
                            arc_m=[i/5,j/5],first_line=2*i+off+1,last_line=2*j+off+1,line_stride=2,
                            sample_count=j-i+1,parent_samples=dict(parent_counts))
                curbs.append(item)
                previous.append([a,b])
    meta["added_boxes"] = len(curbs)-initial
    return meta
