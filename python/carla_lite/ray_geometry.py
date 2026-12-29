"""Conservative local survey reconstruction. No trajectories or event times are read."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import numpy as np


def _scan(path):
    path = Path(path)
    data = path.read_bytes()
    records = []
    counts = Counter()
    grid = set()
    for line,raw in enumerate(data.splitlines(),1):
        obj = json.loads(raw)
        a,b = np.array([obj["start"],obj["end"]],dtype=float)
        if not np.isfinite([a,b]).all() or a.shape!=(3,):
            raise ValueError("Invalid ray endpoint")
        axis = int(np.argmax(abs(b-a)))
        if axis==2 or np.count_nonzero(b-a)!=1 or not np.isclose(abs(b[axis]-a[axis]),10.):
            raise ValueError("Expected axis-aligned 10 m horizontal rays")
        sign = int(np.sign(b[axis]-a[axis]))
        key = (axis,sign,*a)
        if key in grid:
            raise ValueError("Duplicate ray")
        grid.add(key)
        hits = []
        for hit in obj["hits"]:
            p = np.array(hit["location"])
            if (p.shape!=(3,) or not np.isfinite(p).all() or
                    np.any(p<np.minimum(a,b)-.001) or np.any(p>np.maximum(a,b)+.001)):
                raise ValueError("Off-ray hit")
            dist = sign*(p[axis]-a[axis])
            counts[hit["label"]]+=1
            hits.append((float(dist),hit["label"],p))
        records.append((line,axis,sign,a,sorted(hits,key=lambda h:h[0])))
    return records,dict(file=str(path),sha256=hashlib.sha256(data).hexdigest(),rays=len(records),hits=dict(counts))


def _parent(scene,row):
    return {k:scene.objects[row][k] for k in ("row","id","name","label")}


def _curbs(scene,records):
    # Only consider first entrances from outside a sidewalk. A start-inside hit
    # at zero distance is not a measurement of an edge.
    side = np.array([i for i,obj in enumerate(scene.objects) if obj["label"]=="Sidewalks"],dtype=int)
    raw = scene.raw[side].astype(float)
    x,y,z,hx,hy,hz,pitch,yaw,roll = raw.T
    c,s = np.cos(yaw),np.sin(yaw)
    groups = {}
    for line,axis,sign,a,hits in records:
        if abs(a[2]-.045)>.0001 or not hits or hits[0][0]<.001 or hits[0][1]!="Sidewalks":
            continue
        p = hits[0][2]
        dx,dy = p[0]-x,p[1]-y
        k = np.flatnonzero((np.abs(dx*c+dy*s)<=hx+.01)&(np.abs(dy*c-dx*s)<=hy+.01)&
                           (np.abs(z-p[2])<=hz+.01)&(z+hz>.045)&(z+hz<.115)&
                           (np.abs(pitch)<.01)&(np.abs(roll)<.01))
        if len(k)!=1:
            continue
        row = int(side[k[0]])
        groups.setdefault((row,axis,sign),[]).append([a[1-axis],p[axis],line])
    for (row,axis,sign),values in groups.items():
        a = np.array(sorted(values))
        breaks = np.flatnonzero((np.abs(np.diff(a[:,0])-.1)>.001)|(np.abs(np.diff(a[:,1]))>.002))+1
        for run in np.split(a,breaks):
            if len(run)<11 or np.ptp(run[:,1])>.003:
                continue
            edge = float(np.median(run[:,1]))
            top = float(scene.raw[row,2]+scene.raw[row,5])
            # Model the first 5 cm inside the measured face, without extending
            # the observed length to an intersection or assuming a solid pavement.
            box = np.zeros(7,dtype=float)
            box[axis] = edge+sign*.025
            box[1-axis] = (run[0,0]+run[-1,0])*.5
            box[2] = box[6] = top*.5
            box[4+axis] = .025
            box[5-axis] = np.ptp(run[:,0])*.5
            yield dict(parent=_parent(scene,row),axis=axis,sign=sign,edge_m=edge,height_m=top,
                       surface_z_m=.045,spread_m=float(np.ptp(run[:,1])),sample_count=len(run),
                       lines=run[:,2].astype(int).tolist(),box=box.tolist())


def _posts(scene,scans):
    # Match only recognised lamp pivots. Fit each independently at each height,
    # requiring multiple parallel returns on all four faces.
    rows = np.flatnonzero(scene.audit=="lamp_pivot_proxy")
    pivots = np.array([scene.objects[i]["pose"][:2] for i in rows],dtype=float).reshape(-1,2)
    samples = {}
    for source,scan in enumerate(scans):
        for line,axis,sign,a,hits in scan:
            if not .1<a[2]<=1.:
                continue
            for dist,label,p in hits:
                if label!="Poles" or dist<.001:
                    continue
                idx = np.flatnonzero((np.abs(pivots-p[:2])<.35).all(1))
                if len(idx)!=1:
                    continue
                i = int(idx[0])
                if (pivots[i,axis]-p[axis])*sign<=0:
                    continue
                faces = samples.setdefault((i,float(a[2])),{})
                faces.setdefault((axis,sign),[]).append((float(p[axis]),source,line))
    supported = {}
    for (i,z),faces in sorted(samples.items()):
        if len(faces)!=4 or any(len(f)<3 or np.ptp([v[0] for v in f])>.003 for f in faces.values()):
            continue
        low,high = [np.array([np.median([v[0] for v in faces[a,s]]) for a in (0,1)]) for s in (1,-1)]
        center = (low+high)*.5
        half = (high-low)*.5
        if np.max(abs(center-pivots[i]))>.02 or not (.08<half.min()<=half.max()<.32):
            continue
        evidence = [[source,line] for f in faces.values() for _,source,line in f]
        supported.setdefault(i,[]).append(dict(z=z,center=center.tolist(),half=half.tolist(),source_lines=evidence))
    for i,sections in supported.items():
        if len(sections)<2:
            continue
        # Median section approximates the surveyed base, not the lamp arm.
        xy = np.median([r["center"] for r in sections],axis=0)
        hx,hy = np.median([r["half"] for r in sections],axis=0)
        lo,hi = sections[0]["z"],sections[-1]["z"]
        box = [*xy,(lo+hi)*.5,0.,hx,hy,(hi-lo)*.5]
        yield dict(parent=_parent(scene,int(rows[i])),box=list(map(float,box)),sections=sections)


def reconstruct(scene,forward,reverse):
    """Return two [N,7] arrays and provenance for one bidirectional survey."""
    scans,meta = zip(*(_scan(p) for p in (forward,reverse)))
    def keys(records,sign):
        if any(row[2]!=sign for row in records):
            raise ValueError("Incorrect scan direction")
        return {(axis,round(a[axis]+sign*5,4),round(a[1-axis],4),round(a[2],4))
                for _,axis,_,a,_ in records}
    if len(scans[0])!=1010 or keys(scans[0],1)!=keys(scans[1],-1):
        raise ValueError("Incomplete or unmatched surveys")
    curbs = [dict(edge,source=i) for i,scan in enumerate(scans) for edge in _curbs(scene,scan)]
    solids = list(_posts(scene,scans))
    def boxes(rows):
        return np.asarray([r["box"] for r in rows],dtype=np.float32).reshape(-1,7)
    return boxes(curbs),boxes(solids),dict(sources=meta,curbs=curbs,solids=solids)
