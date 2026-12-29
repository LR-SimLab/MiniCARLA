"""Extract route-local CARLA UE static obstacles as independent PhysX overlays.

The base roadway package is read-only. Do not substitute environment boxes or
XODR primitives for authored collision geometry. All coordinates below are cm.
"""
import os
for env in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[env]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"

import argparse
from collections import Counter,defaultdict
import ctypes as ct
import functools
import gc
import json
import math
from pathlib import Path
import re
import shutil
import struct

import numpy as np
from b2d_map_cooked import ROOT, ASSETS, OUTPUT, Town, Extra, load_route_assets, digest, sha, read_asset, additional_index
from b2d_traffic_anchors import check_ram
from cooked_town import i32, vector

OUT=OUTPUT/"overlays"
LOG=ROOT/"logs/b2d-map-assets/overlays"
STREAM=OUT/"streams"
IDENTITY=(np.zeros(3),np.eye(3),np.ones(3))
RADIUS=15.


def guard():
    if (LOG/"pause").exists():
        raise SystemExit("Paused at a safe boundary")
    if check_ram()<7*2**30 or shutil.disk_usage(OUTPUT).free<7*2**30:
        raise MemoryError("Preserve at least 7 GiB RAM and disk")


def constrain():
    k=ct.windll.kernel32
    h=ct.c_void_p(-1)
    mask,system=ct.c_size_t(),ct.c_size_t()
    if not (k.GetProcessAffinityMask(h,ct.byref(mask),ct.byref(system))
            and k.SetProcessAffinityMask(h,ct.c_size_t(mask.value & -mask.value))
            and k.SetPriorityClass(h,0x4000)):
        raise RuntimeError("Cannot establish single-core job")
    guard()


def emit(path,obj):
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(",",":")),encoding="utf8")
    tmp.replace(path)


def rotation(rot):
    # Unreal FRotator, column vectors.
    p,y,r=np.radians(rot)
    cp,cy,cr=np.cos((p,y,r))
    sp,sy,sr=np.sin((p,y,r))
    return np.array([[cp*cy,sr*sp*cy-cr*sy,-cr*sp*cy-sr*sy],
                     [cp*sy,sr*sp*sy+cr*cy,-cr*sp*sy+sr*cy],
                     [sp,-sr*cp,cr*cp]])


def pose(loc,mat):
    pitch=math.atan2(mat[2,0],math.hypot(mat[0,0],mat[1,0]))
    yaw=math.atan2(mat[1,0],mat[0,0])
    roll=math.atan2(-mat[2,1],mat[2,2])
    if abs(math.cos(pitch))<1e-7:
        yaw,roll=math.atan2(-mat[0,1],mat[1,1]),0.
    angles=np.degrees([pitch,yaw,roll])
    if not np.allclose(mat,rotation(angles),atol=3e-5,rtol=0):
        raise ValueError("Unsupported component rotation/shear")
    return [*loc.tolist(),*angles.tolist()]


def combine(parent,local):
    a,r,s=parent
    b,t,z=local
    if (s<0).any() and not np.allclose(t,np.eye(3)):
        raise ValueError("Rotated negative parent scale")
    return a+r@(s*b),r@t,s*z


def instance(data):
    m=data[:3,:3].T.astype(float)
    scale=np.linalg.norm(m,axis=0)
    if np.min(scale)<1.e-6:
        raise ValueError("Zero instance scale")
    if np.linalg.det(m)<0:
        scale[0]*=-1
    return data[3,:3].astype(float),m/scale,scale


def profile(pkg,props,key):
    if key not in props:
        return None
    data=pkg.properties(props[key])[0]
    if "CollisionProfileName" in data:
        return pkg.names[i32(data["CollisionProfileName"],0)]
    return None


class Level:
    def __init__(self,town):
        self.town=town
        self.children=defaultdict(list)
        for idx,e in town.exports.items():
            if town.name(e[0]) in ("StaticMeshComponent","InstancedStaticMeshComponent","HierarchicalInstancedStaticMeshComponent"):
                self.children[e[3]].append(idx)
        self.templates={}
        self.missing_templates=set()
        self.resolved={}

    def component(self,k):
        if k in self.resolved:
            return self.resolved[k]
        town=self.town
        record=town.exports[k]
        actor=record[3]
        props,end=town.properties(town.data(k))
        template={}
        pkg=None
        cls=town.exports[actor][0]
        if cls<0 and record[2]<0 and town.name(record[2]).endswith("_GEN_VARIABLE"):
            asset_path=town.asset(cls)
            try:
                path=package_path(asset_path).with_suffix(".uasset")
            except FileNotFoundError:
                self.missing_templates.add(asset_path.relative_to(ASSETS).as_posix())
                raise
            if path not in self.templates:
                self.templates[path]=Extra(path)
            pkg=self.templates[path]
            template=pkg.properties(pkg.data(pkg.named(town.name(record[2]))))[0]
        fields={**template,**props}
        local=vector(fields,"RelativeLocation"),rotation(vector(fields,"RelativeRotation")),vector(fields,"RelativeScale3D",(1,1,1))
        parent=i32(props["AttachParent"],0) if "AttachParent" in props else 0
        world=combine(self.component(parent)[0],local) if parent>0 else local
        if "StaticMesh" in fields:
            owner=town if "StaticMesh" in props else pkg
            asset=owner.asset(i32(fields["StaticMesh"],0))
        else:
            asset=None
        override=profile(town,props,"BodyInstance") or profile(pkg,template,"BodyInstance")
        self.resolved[k]=world,asset,override,end
        return self.resolved[k]

    def parts(self,actor,j=None):
        town=self.town
        if j is None:
            j=town.named(actor)
        for k in self.children[j]:
            world,path,override,end=self.component(k)
            if path is None:
                continue
            fields=dict(actor=actor,actor_export=j,component=town.name(k),component_export=k)
            if town.name(town.exports[k][0])=="StaticMeshComponent":
                yield fields,world,path,override
                continue
            data=town.data(k)
            if struct.unpack_from("<4i",data,end)!=(0,0,1,64):
                raise ValueError("Unexpected instance encoding")
            count=i32(data,end+16)
            transforms=np.frombuffer(data,"<f4",16*count,end+20).reshape(-1,4,4)
            for idx,tr in enumerate(transforms):
                yield dict(**fields,instance=idx),combine(world,instance(tr)),path,override


def property_array(pkg,agg,key):
    if key not in agg:
        return
    raw=agg[key]
    name,kind,pos,end=pkg.tag(raw,4)
    if name!=key or kind!="StructProperty":
        raise ValueError("Unrecognized shape property")
    for _ in range(i32(raw,0)):
        p,pos=pkg.properties(raw,pos)
        yield p
    if pos!=end:
        raise ValueError("Truncated shape")


def scalar(props,name):
    return struct.unpack("<f",props[name])[0]


@functools.lru_cache(maxsize=40)
def asset_info(path):
    guard()
    src=package_path(path)
    if src.with_suffix(".uexp").stat().st_size>96*2**20:
        raise ValueError("Oversized asset")
    pkg=Extra(src.with_suffix(".uasset"))
    j,=[i for i,e in pkg.exports.items() if pkg.name(e[0])=="BodySetup"]
    p=pkg.properties(pkg.data(j))[0]
    mode=pkg.names[i32(p["CollisionTraceFlag"],0)] if "CollisionTraceFlag" in p else "CTF_UseSimpleAndComplex"
    default=profile(pkg,p,"DefaultInstance")
    agg=pkg.properties(p["AggGeom"])[0] if "AggGeom" in p else {}
    if mode not in ("CTF_UseSimpleAndComplex","CTF_UseComplexAsSimple","CTF_UseSimpleAsComplex"):
        raise ValueError("Unsupported complexity "+mode)
    components=[]
    hulls=[]
    if mode!="CTF_UseComplexAsSimple":
        for key,kind in (("BoxElems","BOX"),("SphylElems","CAPSULE"),("ConvexElems","CVXM")):
            for i,props in enumerate(property_array(pkg,agg,key)):
                if "CollisionEnabled" in props:
                    code=pkg.names[i32(props["CollisionEnabled"],0)].split("::")[-1]
                    if code!="QueryAndPhysics":
                        raise ValueError("Element flags "+code)
                if kind=="CVXM":
                    tr=pkg.properties(props["Transform"])[0]
                    scale=vector(tr,"Scale3D",(1,1,1))
                    if (np.any(vector(tr,"Translation")) or not np.all(np.isfinite(scale) & (scale>0))
                            or struct.unpack("<4f",tr["Rotation"])!=(0,0,0,1)):
                        raise ValueError("Unsupported hull transform")
                    raw=props["VertexData"]
                    _,_,lo,hi=pkg.tag(raw,4)
                    # FKConvexElem's local scale is baked into CVXM. Only scale the
                    # authoring vertices for validation, never the cooked geometry.
                    hulls.append(np.frombuffer(raw[lo:hi],"<f4").reshape(i32(raw,0),3)*scale)
                else:
                    ext=[scalar(props,k)*.5 for k in "XYZ"] if kind=="BOX" else [scalar(props,"Radius"),scalar(props,"Length")*.5,0.]
                    components.append(dict(kind=kind,element=i,center=vector(props,"Center"),
                                           rotation=rotation(vector(props,"Rotation")),extent=np.array(ext)))
    streams=read_local(src.with_suffix(".uexp"))
    cvs=[v for v in streams if v["kind"]=="CVXM"]
    meshes=[v for v in streams if v["kind"]=="MESH"]
    if len(meshes)>1:
        raise ValueError("Ambiguous complex mesh")
    if hulls and len(cvs) not in (len(hulls),2*len(hulls)):
        raise ValueError("Hull stream count")
    def payload(r):
        raw=pkg.d[r["offset"]:r["offset"]+r["length"]]
        if sha(raw)!=r["sha256"] or not raw.startswith(b"NXS\x01"+r["kind"].encode()):
            raise ValueError("Stream identity")
        return dict(kind=r["kind"],sha256=r["sha256"],offset=r["offset"],bytes=raw)
    for i,h in enumerate(hulls):
        cvx=cvs[i]
        if max(min(np.linalg.norm(h-pt,axis=1)) for pt in cvx["vertices"])>.011:
            raise ValueError("Hull vertex mismatch")
        item=dict(element=i,**payload(cvx))
        if len(cvs)==2*len(hulls):
            mirror=cvs[len(hulls)+i]
            if max(min(np.linalg.norm(h-pt*[-1,1,1],axis=1)) for pt in mirror["vertices"])<=.011:
                item["mirror"]=payload(mirror)
        components.append(item)
    if meshes and mode!="CTF_UseSimpleAsComplex":
        components.append(dict(element=0,**payload(meshes[0])))
    return mode,default,pkg.hashes,components


def world_shapes(fields,world,path,override,label):
    loc,r,s=world
    mode,default,hashes,items=asset_info(path)
    profile_name=override or default
    if profile_name not in ("BlockAll","BlockAllDynamic"):
        raise ValueError(f"Profile {profile_name}")
    if np.min(abs(s))<1.e-5:
        raise ValueError("Zero component scale")
    for item in items:
        kind=item["kind"]
        query=kind=="MESH" or mode=="CTF_UseSimpleAsComplex"
        simulation=kind!="MESH" or mode=="CTF_UseComplexAsSimple"
        shape=dict(**fields,label=label,asset=path.relative_to(ASSETS).as_posix()+".uexp",
                   trace=mode,profile=profile_name,kind=kind,element=item["element"],simulation=simulation,
                   query=query,sha256=None,extent_cm=None,scale=[1.,1.,1.])
        if kind in ("BOX","CAPSULE"):
            ext=item["extent"]*abs(s)
            rr=r@item["rotation"]
            if kind=="CAPSULE":
                if np.ptp(abs(s))>1.e-5:
                    raise ValueError("Nonuniform capsule")
                rr=rr@rotation((90,0,0))
            shape.update(pose_cm=pose(loc+r@(s*item["center"]),rr),extent_cm=ext.tolist())
            yield shape,None
        else:
            signed=np.sign(s)
            if np.prod(signed)<0:
                if "mirror" not in item:
                    continue
                item=item["mirror"]
                signed=signed*[-1,1,1]
                shape["mirrored"]=True
            shape.update(pose_cm=pose(loc,r@np.diag(signed)),scale=abs(s).tolist(),
                         sha256=item["sha256"],offset=item["offset"])
            yield shape,item["bytes"]


def root_name(name):
    return re.split(r"_Inst_|_SM_|_TrafficLight_|_Poles_",name)[0]


def candidates(a):
    src=ROOT/"data/exports/Town01"
    rows=list(map(json.loads,(src/"objects.jsonl").read_text(encoding="utf8").splitlines()))
    boxes=np.load(src/"boxes.npy",allow_pickle=False)
    groups=defaultdict(list)
    for i,box in enumerate(boxes):
        x,y,z,hx,hy,hz,_,yaw,_=box
        if z-abs(hz)>4. or z+abs(hz)<-.5:
            continue
        route=a.route
        dx,dy=route[:,0]-x,route[:,1]-y
        c,s=np.cos(yaw),np.sin(yaw)
        px=np.maximum(0.,abs(dx*c+dy*s)-abs(hx))
        py=np.maximum(0.,abs(dy*c-dx*s)-abs(hy))
        if np.min(px*px+py*py)>RADIUS**2:
            continue
        obj=rows[i]
        if obj["label"] in ("Dynamic","NONE","Other","Roads","RoadLines","Sidewalks"):
            continue
        groups[root_name(obj["name"])].append(obj)
    return groups


def write_overlay(a,shapes,failed,extra):
    for i,s in enumerate(shapes):
        s["index"]=i
    meta=dict(schema=1,id=a.id,town=a.town,base_manifest_sha256=digest(a.cooked_folder/"manifest.json"),
              shapes=shapes,radius_m=RADIUS,**extra)
    emit(OUT/(a.id+".json"),meta)
    summary=dict(id=a.id,town=a.town,count=len(shapes),simulation=sum(x["simulation"] for x in shapes),
                 query=sum(x["query"] for x in shapes),actors=len(set(x["actor"] for x in shapes)),
                 by_label=Counter(x["label"] for x in shapes),kinds=Counter(x["kind"] for x in shapes))
    emit(LOG/(a.id+".json"),dict(**summary,failed=failed))
    print(summary,flush=True)


def retain(ps,shapes):
    for shape,raw in ps:
        if raw is not None:
            dest=STREAM/(shape["sha256"]+".bin")
            if not dest.exists():
                tmp=dest.with_suffix(".part")
                tmp.write_bytes(raw)
                tmp.replace(dest)
            elif digest(dest)!=shape["sha256"]:
                raise ValueError("Overlay cache hash")
        shapes.append(shape)


def export_one(a,level):
    base=json.loads((a.cooked_folder/"manifest.json").read_text())
    existing={obj["actor"] for obj in base["mesh"]}
    for item in base["suspension_queries"]:
        existing.update(o["actor"] for o in item["instances"])
    groups=candidates(a)
    shapes,failed=[],[]
    for actor,rows in groups.items():
        if actor in existing:
            continue
        guard()
        try:
            parts=list(level.parts(actor))
            if not parts:
                raise ValueError("No mesh component")
            for fields,world,path,override in parts:
                try:
                    row=min(rows,key=lambda v:math.dist(v["pose"][:3],world[0]*.01))
                    error=math.dist(row["pose"][:3],world[0]*.01)
                    if "instance" in fields and error>.002:
                        continue
                    if "instance" not in fields and len(parts)==1 and error>.002:
                        raise ValueError(f"World offset {error:.4f}m")
                    if np.min(np.linalg.norm(a.route[:,:2]-world[0][:2]*.01,axis=1))>60.:
                        continue
                    label=row["label"]
                    if actor.startswith("TrafficLight"):
                        label="Poles" if fields["component"]=="Cylinder" else "TrafficLight"
                    out=list(world_shapes(dict(**fields,row=row["row"]),world,path,override,label))
                    if not out:
                        raise ValueError("No registered collision geometry")
                    retain(out,shapes)
                except (ValueError,KeyError,FileNotFoundError,RuntimeError) as e:
                    failed.append(dict(actor=actor,asset=path.name,error=str(e)))
        except (ValueError,KeyError,FileNotFoundError,RuntimeError) as e:
            failed.append(dict(actor=actor,error=str(e)))
    write_overlay(a,shapes,failed,dict(level_hashes=level.town.hashes,source="Town01 package + world snapshot"))


LABELS={"Building":"Buildings","Fence":"Fences","Pole":"Poles","TrafficSign":"TrafficSigns",
        "Vegetation":"Vegetation","Car":"Car","Wall":"Walls","GuardRail":"GuardRail",
        "TrafficLight":"TrafficLight","Static":"Static","Truck":"Truck","Bus":"Bus",
        "Bicycle":"Bicycle","Motorcycle":"Motorcycle","RailTrack":"RailTrack"}
SOURCES=OUT/"sources"


@functools.lru_cache(maxsize=10000)
def available(asset):
    rel=asset.relative_to(ASSETS)
    for base in (ASSETS, SOURCES):
        if all((base/rel).with_suffix(ext).is_file() for ext in (".uexp",".uasset")):
            return base/rel


def package_path(asset):
    path=available(asset)
    if path is not None:
        return path
    rel=asset.relative_to(ASSETS)
    raise FileNotFoundError(rel.as_posix())


def read_local(file):
    import cooked_geometry
    base=cooked_geometry.ASSETS
    try:
        if file.is_relative_to(SOURCES):
            cooked_geometry.ASSETS=SOURCES
        return read_asset(file)
    finally:
        cooked_geometry.ASSETS=base


@functools.lru_cache(maxsize=1200)
def bounds(path):
    """Use actual mesh bounds to select candidates. Never use bounds as shapes."""
    source=package_path(path).with_suffix(".uexp")
    if source.stat().st_size>96*2**20:
        raise ValueError("Oversized asset")
    data=source.read_bytes()
    offset=data.find(b"NXS\x01MESH")
    if offset<0 or i32(data,offset+8)!=14:
        return np.zeros(3),np.ones(3)*300
    size=i32(data,offset+20)
    if not 0<size<8_000_000:
        raise ValueError("Unexpected mesh size")
    pts=np.frombuffer(data,"<f4",3*size,offset+28).reshape(-1,3)
    if not np.isfinite(pts).all():
        raise ValueError("Invalid local bounds")
    lo,hi=pts.min(0).astype(float),pts.max(0).astype(float)
    return (lo+hi)*.5,(hi-lo)*.5


def collect(level,records,delta,plans,missing,failed,existing):
    pkg=level.town
    xy_lo=np.array([rec.route[:,:2].min(0) for rec in records])
    xy_hi=np.array([rec.route[:,:2].max(0) for rec in records])
    spread_lo=xy_lo.min(0)-50.
    spread_hi=xy_hi.max(0)+50.
    for j in level.children:
        if j%100==0:
            guard()
        name=pkg.name(j)
        if j<=0 or name.startswith(("Road_","SM_Road","Landscape","InstancedFoliageActor")):
            continue
        if "_Roads_" in name or "_Terrain_" in name:
            continue
        # The original BP_Prop has one root StaticMesh; distant prop anchors
        # are excluded from this local overlay, not claimed as full coverage.
        if name.startswith("BP_Prop_") and len(level.children[j])==1:
            p=pkg.properties(pkg.data(level.children[j][0]))[0]
            if "RelativeLocation" in p and "AttachParent" not in p:
                loc=(vector(p,"RelativeLocation")+delta)[:2]*.01
                if (loc<spread_lo).any() or (loc>spread_hi).any():
                    continue
        try:
            for fields,world,path,override in level.parts(name,j):
                parts=path.relative_to(ASSETS).parts
                if len(parts)<3 or parts[0]!="Static" or parts[1] not in LABELS:
                    continue
                if override in ("NoCollision","OverlapAll","OverlapAllDynamic"):
                    continue
                label=LABELS[parts[1]]
                loc,rot,scale=world
                loc=loc+delta
                if np.min(abs(scale))<1e-6:
                    continue
                try:
                    origin,extent=bounds(path)
                except FileNotFoundError:
                    pos=loc[:2]*.01
                    if (parts[1]=="GuardRail" or "GuardRail" in parts or
                            np.any(np.all((pos>=xy_lo-40)&(pos<=xy_hi+40),axis=1))):
                        missing.add(path.relative_to(ASSETS).as_posix())
                    continue
                center=(loc+rot@(origin*scale))*.01
                half=abs(extent*scale)*.01
                radius=np.linalg.norm(half)+RADIUS
                nearby=np.all((center[:2]>=xy_lo-radius)&(center[:2]<=xy_hi+radius),axis=1)
                for n in np.flatnonzero(nearby):
                    a=records[n]
                    if name in existing[a.id]:
                        continue
                    d=np.maximum(0.,abs((a.route[:,:3]-center)@rot)-half)
                    if not np.any((np.sum(d[:,:2]**2,1)<=RADIUS**2)&(d[:,2]<=4.)):
                        continue
                    plans[a.id].append((dict(**fields,level=pkg.path.stem),(loc,rot,scale),path,override,label))
        except (ValueError,KeyError,FileNotFoundError,RuntimeError,struct.error,IndexError) as exc:
            failed[str(exc)[:160]]+=1
    missing.update(level.missing_templates)


def plan_town(town,plan_only=False):
    from b2d_map_cooked import ADDITIONAL,coverage_index,tile_routes
    guard()
    records=[load_route_assets(r["id"]) for r in coverage_index()["routes"] if r["town"]==town]
    existing={}
    for rec in records:
        base=json.loads((rec.cooked_folder/"manifest.json").read_text())
        existing[rec.id]={x["actor"] for x in base["mesh"]}
        for entry in base["suspension_queries"]:
            existing[rec.id].update(x["actor"] for x in entry["instances"])
    missing=set()
    plans=defaultdict(list)
    failures=Counter()
    hashes={}
    def one(pkg,shift,selected):
        hashes.update(pkg.hashes)
        collect(Level(pkg),selected,shift,plans,missing,failures,existing)
    if town in ("Town11","Town12","Town13","Town15"):
        groups,origin,side,manager=tile_routes(town)
        hashes.update(manager)
        by_tile=defaultdict(list)
        for group,recs in groups.items():
            for key in group or [None]:
                by_tile[key].extend(recs)
        for key,recs in by_tile.items():
            guard()
            tile=town if key is None else f"{town}_Tile_{key[0]}_{key[1]}"
            shift=origin if key is None else origin+np.array([key[0]*side,-key[1]*side,0.])
            one(Extra(ADDITIONAL/"Maps"/town/(tile+".umap")),shift*100.,recs)
            gc.collect()
    elif town in ("Town06","Town07"):
        one(Extra(ADDITIONAL/"Maps"/(town+".umap")),np.zeros(3),records)
    else:
        one(Town(OUTPUT/"levels"/(town+".umap")),np.zeros(3),records)
    info=dict(town=town,missing=sorted(missing),load_errors=failures,selected={k:len(v) for k,v in plans.items()})
    emit(LOG/(town+".json"),info)
    print("Plan",town,len(records),sum(map(len,plans.values())),len(missing),"missing",sum(failures.values()),"unresolved",flush=True)
    if plan_only:
        return
    for a in records:
        guard()
        shapes,failed=[],[]
        for args in plans[a.id]:
            fields,w,path,override,label=args
            try:
                ps=list(world_shapes(*args))
                if not ps:
                    raise ValueError("No usable collision elements")
                retain(ps,shapes)
            except (ValueError,KeyError,FileNotFoundError,RuntimeError,struct.error,IndexError) as e:
                failed.append(dict(actor=fields["actor"],asset=path.name,error=str(e)[:160]))
        if shapes:
            write_overlay(a,shapes,failed,dict(level_hashes=hashes,source="CARLA cooked components"))
        else:
            emit(LOG/(a.id+".json"),dict(id=a.id,town=town,count=0,failed=failed))
    asset_info.cache_clear()
    gc.collect()


def download_missing(towns):
    import urllib.request,zlib
    from fetch_maps import BASE
    name="WindowsNoEditor/CarlaUE4/Content/Carla/"
    rows=sorted(json.loads((ROOT/".sources/dist.json").read_text()),key=lambda v:v[1])
    lookup={v[0]:i for i,v in enumerate(rows)}
    paths=set()
    for town in towns:
        paths.update(json.loads((LOG/(town+".json")).read_text())["missing"])
    files=[]
    for rel in sorted(paths):
        if not re.fullmatch(r"Static/[\w/.-]+",rel) or ".." in rel:
            continue
        for ext in (".uasset",".uexp"):
            key=name+rel+ext
            if key not in lookup or (ASSETS/(rel+ext)).exists() or (SOURCES/(rel+ext)).exists():
                continue
            idx=lookup[key]
            r=rows[idx]
            if r[2]>12_000_000 or r[3]>20_000_000:
                continue
            files.append((r,rows[idx+1][1]))
    ranges=[]
    for r,end in sorted(files,key=lambda item:item[0][1]):
        if not ranges or ranges[-1][1]!=r[1] or end-ranges[-1][0]>12_000_000:
            ranges.append([r[1],end,[]])
        ranges[-1][1]=end
        ranges[-1][2].append(r)
    size=sum(r[3] for r,_ in files)
    used=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(len(files),"members",len(ranges),"ranges",sum(b-a for a,b,_ in ranges),"transfer",size,"output",flush=True)
    if used+size>1_400_000_000:
        raise OSError("Overlay budget")
    for start,end,group in ranges:
        guard()
        request=urllib.request.Request(BASE+"CARLA_0.9.15.zip",headers={"Range":f"bytes={start}-{end-1}"})
        with urllib.request.urlopen(request,timeout=90) as response:
            if response.status!=206 or response.headers["Content-Range"].split("/")[0]!=f"bytes {start}-{end-1}":
                raise OSError("Unexpected server range")
            blob=response.read(end-start)
        for key,offset,cs,usz,code,crc in group:
            i=offset-start
            n,extra=struct.unpack_from("<HH",blob,i+26)
            if blob[i:i+4]!=b"PK\x03\x04" or blob[i+30:i+30+n].decode()!=key:
                raise ValueError("Bad member")
            first=i+30+n+extra
            raw=blob[first:first+cs]
            if code==8:
                raw=zlib.decompress(raw,-15)
            if len(raw)!=usz or zlib.crc32(raw)!=crc:
                raise ValueError("CRC mismatch")
            target=SOURCES/key[len(name):]
            target.parent.mkdir(exist_ok=True,parents=True)
            target.write_bytes(raw)
        print("CRC OK",group[0][0],len(group),flush=True)


def request_overlay_members(relpaths,from_additional=True,limit=90_000_000):
    """Resolve only missing split mesh / blueprint members by original ZIP records."""
    from fetch_maps import BASE
    import urllib.request,zlib
    prefix="CarlaUE4/Content/Carla/"
    if from_additional:
        rows=sorted(additional_index().values(),key=lambda r:r[1])
        url=BASE+"AdditionalMaps_0.9.15.zip"
    else:
        rows=sorted(json.loads((ROOT/".sources/dist.json").read_text()),key=lambda r:r[1])
        prefix="WindowsNoEditor/"+prefix
        url=BASE+"CARLA_0.9.15.zip"
    positions={r[0]:i for i,r in enumerate(rows)}
    selections=[]
    total=0
    for path in sorted(set(relpaths)):
        if not re.fullmatch(r"(Static|Blueprints|Maps/Town\d{2}(?:HD)?)/[\w/.-]+",path) or ".." in path:
            continue
        keys=[prefix+path+ext for ext in (".uasset",".uexp")]
        if not all(k in positions for k in keys):
            continue
        assets=[]
        for key in keys:
            rel=key[len(prefix):]
            if (ASSETS/rel).exists() or (SOURCES/rel).exists():
                continue
            i=positions[key]
            assets.append((rows[i],rows[i+1][1]))
        if not assets:
            continue
        if any(row[3]>96*2**20 or nxt-row[1]>40_000_000 for row,nxt in assets):
            continue
        required=sum(nxt-row[1] for row,nxt in assets)
        if total+required<=limit:
            selections.extend(assets)
            total+=required
    stages=[]
    for row,end in sorted(selections,key=lambda pair:pair[0][1]):
        if not stages or stages[-1][1]!=row[1] or end-stages[-1][0]>24_000_000:
            stages.append([row[1],end,[]])
        stages[-1][1]=end
        stages[-1][2].append(row)
    size=sum(row[3] for row,_ in selections)
    used=sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print("Transfer",url,len(selections),"members",len(stages),"ranges",total,"compressed",size,"raw",flush=True)
    if used+size>1_430_000_000:
        raise OSError("Source budget exceeded")
    for start,end,group in stages:
        guard()
        req=urllib.request.Request(url,headers={"Range":f"bytes={start}-{end-1}"})
        with urllib.request.urlopen(req,timeout=75) as response:
            if response.status!=206 or response.headers.get("Content-Range","").split("/")[0]!=f"bytes {start}-{end-1}":
                raise OSError("Wrong byte range")
            blob=response.read(end-start)
        guard()
        for key,offset,size,length,code,crc in group:
            i=offset-start
            n,extra=struct.unpack_from("<HH",blob,i+26)
            if blob[i:i+4]!=b"PK\x03\x04" or blob[i+30:i+30+n].decode()!=key:
                raise ValueError("Incorrect ZIP member")
            first=i+30+n+extra
            raw=blob[first:first+size]
            if code==8:
                raw=zlib.decompress(raw,-15)
            if len(raw)!=length or zlib.crc32(raw)!=crc:
                raise ValueError("CRC mismatch")
            dest=SOURCES/key[len(prefix):]
            dest.parent.mkdir(exist_ok=True,parents=True)
            tmp=dest.with_suffix(dest.suffix+".part")
            tmp.write_bytes(raw)
            tmp.replace(dest)
        print("Checked",group[0][0],len(group),flush=True)
        with (LOG/"ranges.jsonl").open("a") as f:
            print(json.dumps(dict(url=url,start=start,size=end-start,count=len(group))),file=f)
    available.cache_clear()


def request_templates(towns):
    """Select blueprint archetypes actually referenced by the chosen cooked levels."""
    from b2d_map_cooked import ADDITIONAL,tile_routes
    wanted=Counter()
    for town in towns:
        guard()
        if town not in ("Town11","Town12","Town13","Town15"):
            continue
        groups,_,_,_=tile_routes(town)
        tiles={item for keys in groups for item in keys}
        for key in sorted(tiles) or [None]:
            guard()
            name=town if key is None else f"{town}_Tile_{key[0]}_{key[1]}"
            pkg=Extra(ADDITIONAL/"Maps"/town/(name+".umap"))
            for j,e in pkg.exports.items():
                if e[3]<=0 or e[2]>=0 or pkg.name(e[0]) not in ("StaticMeshComponent","InstancedStaticMeshComponent"):
                    continue
                if not pkg.name(e[2]).endswith("_GEN_VARIABLE"):
                    continue
                cls=pkg.exports[e[3]][0]
                if cls>=0:
                    continue
                try:
                    template=pkg.asset(cls)
                except ValueError:
                    continue
                if not available(template):
                    wanted[template.relative_to(ASSETS).as_posix()]+=1
            del pkg
    emit(LOG/"templates.json",wanted)
    return wanted


def audit():
    """Summarize exactly what the runtime can load, including absent overlays."""
    import csv
    from b2d_map_cooked import coverage_index
    rows=[]
    verified=set()
    for route in coverage_index()["routes"]:
        guard()
        rid=route["id"]
        path=OUT/(rid+".json")
        base=digest(OUTPUT/"cooked"/rid/"manifest.json")
        shapes=[]
        if path.is_file():
            data=json.loads(path.read_text(encoding="utf8"))
            if (data["id"],data["town"],data["schema"],data["base_manifest_sha256"])!=(rid,route["town"],1,base):
                raise ValueError(f"Incompatible overlay {rid}")
            shapes=data["shapes"]
        for i,s in enumerate(shapes):
            if s["index"]!=i:
                raise ValueError(f"Invalid shape index {rid} {i}")
            key=s["sha256"]
            if key and key not in verified:
                if not re.fullmatch("[0-9a-f]{64}",key) or digest(STREAM/(key+".bin"))!=key:
                    raise ValueError(f"Invalid stream {rid} {i}")
                verified.add(key)
        labels=Counter(s["label"] for s in shapes if s["simulation"])
        rows.append(dict(id=rid,town=route["town"],scenario=route["scenario"],
                         status="partial" if shapes else "absent",shapes=len(shapes),
                         simulation=sum(labels.values()),query=sum(s["query"] for s in shapes),
                         actors=len({(s.get("level"),s["actor_export"]) for s in shapes}),
                         simulation_labels=json.dumps(labels,sort_keys=True,separators=(",",":")),
                         base_manifest_sha256=base,overlay_sha256=digest(path) if shapes else ""))
    dest=ROOT/"docs/b2d_semantics/map_assets_overlay.csv"
    tmp=dest.with_suffix(".part")
    with tmp.open("w",newline="",encoding="utf8") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dest)
    print(Counter(r["status"] for r in rows),len(verified),"unique streams")


def main():
    constrain()
    for d in (LOG,STREAM):
        d.mkdir(exist_ok=True,parents=True)
    parser=argparse.ArgumentParser()
    parser.add_argument("--towns",nargs="+",default=["Town01"])
    parser.add_argument("--plan",action="store_true")
    parser.add_argument("--fetch",action="store_true")
    parser.add_argument("--templates",action="store_true")
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    if args.audit:
        audit()
        return
    if args.templates:
        names=request_templates(args.towns)
        if args.fetch:
            # Limit downloads to the four known archetypes used by this pack.
            keep={"BP_Prop","BP_HighwayLight_simple_LB","BP_Lamppost_street1","BP_StreetLight_simple_Banners_LB"}
            request_overlay_members([n for n in names if Path(n).name in keep],True,18_000_000)
        return
    if args.fetch:
        download_missing(args.towns)
        return
    for town in args.towns:
        if town=="Town01":
            level=Level(Town(ASSETS/"Maps/Town01.umap"))
            for rid in ("24721","25051"):
                export_one(load_route_assets(rid),level)
            del level
            asset_info.cache_clear()
        else:
            plan_town(town,args.plan)
        gc.collect()


if __name__=="__main__":
    main()
