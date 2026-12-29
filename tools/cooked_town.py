"""Resolve Town01 actors to cooked UE 4.26 static-mesh collision data offline.

Only supports tagged, split packages of this CARLA build. A mismatched package,
component hierarchy or transform fails explicitly. No reconstruction from a
vehicle trajectory or fit to raycast samples.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import numpy as np
from cooked_geometry import ASSETS,read_asset,ROOT


def i32(b,p):
    return struct.unpack_from("<i",b,p)[0]


class Package:
    def __init__(self,path):
        h=path.read_bytes()
        self.path=path
        self.d=path.with_suffix(".uexp").read_bytes()
        self.hsize=len(h)
        if h[:4]!=b"\xc1\x83*\x9e" or i32(h,24)!=len(h) or i32(h,45)!=193:
            raise ValueError(f"Unexpected package version: {path}")
        self.names=[]
        p=i32(h,45)
        for _ in range(i32(h,41)):
            size=i32(h,p)
            p+=4
            if size<=0:
                raise ValueError("Only narrow names supported")
            self.names.append(h[p:p+size-1].decode())
            p+=size+4
        if p!=i32(h,69) or i32(h,73)-i32(h,61)!=104*i32(h,57):
            raise ValueError("Unexpected name/export table layout")
        self.imports={-j-1:struct.unpack_from("<7i",h,p+j*28) for j in range(i32(h,65))}
        self.exports={j+1:struct.unpack_from("<7iqq",h,i32(h,61)+j*104) for j in range(i32(h,57))}
        self.hashes={path.name:hashlib.sha256(h).hexdigest(),
                     path.with_suffix(".uexp").name:hashlib.sha256(self.d).hexdigest()}

    def name(self,j):
        if j==0:
            return "None"
        k,n=self.exports[j][4:6] if j>0 else self.imports[j][5:7]
        return self.names[k]+(f"_{n-1}" if n else "")

    def data(self,j):
        size,offset=self.exports[j][7:9]
        p=offset-self.hsize
        if p<0 or p+size>len(self.d):
            raise ValueError("Export outside data")
        return self.d[p:p+size]

    def named(self,text):
        found=[j for j in self.exports if self.name(j)==text]
        if len(found)!=1:
            raise ValueError(f"Non-unique export {text}: {found}")
        return found[0]

    def tag(self,b,p):
        field=self.names[i32(b,p)]
        if field=="None":
            return field,None,p+8,p+8
        kind=self.names[i32(b,p+8)]
        size=i32(b,p+16)
        extra=dict(StructProperty=24,ByteProperty=8,BoolProperty=1,EnumProperty=8,
                   ArrayProperty=8,SetProperty=8,MapProperty=16).get(kind,0)
        start=p+25+extra
        if b[start-1]!=0 or size<0 or start+size>len(b):
            raise ValueError((self.path.name,p,field,kind,size))
        return field,kind,start,start+size

    def properties(self,b,p=0):
        props={}
        while True:
            key,kind,start,p=self.tag(b,p)
            if key=="None":
                return props,p
            props[key]=b[start:p]

    def asset(self,j):
        if j>=0:
            raise ValueError("Expected import")
        path=self.name(self.imports[j][4])
        if not path.startswith("/Game/Carla/"):
            raise ValueError(path)
        return ASSETS/path[len("/Game/Carla/"):]


def vector(props,key,default=(0,0,0)):
    return np.array(struct.unpack("<3f",props[key]) if key in props else default,float)


def matrix(p):
    loc=vector(p,"RelativeLocation")
    pitch,yaw,roll=np.radians(vector(p,"RelativeRotation"))
    if abs(pitch)+abs(roll)>1.e-5 or not np.allclose(vector(p,"RelativeScale3D",(1,1,1)),1):
        raise ValueError("Expected unit scale and yaw-only root")
    c,s=np.cos(yaw),np.sin(yaw)
    m=np.eye(4)
    m[:3,:3]=np.array([[c,-s,0],[s,c,0],[0,0,1]])*.01
    m[:3,3]=loc*.01
    return m,yaw


def actor_mesh(town,actor):
    j=town.named(actor)
    ap,_=town.properties(town.data(j))
    root=i32(ap["RootComponent"],0)
    e=town.exports[root]
    if e[3]!=j or town.name(e[0])!="StaticMeshComponent":
        raise ValueError("Unexpected root")
    p,_=town.properties(town.data(root))
    if "AttachParent" in p:
        raise ValueError("Non-root component")
    source=dict(actor_export=j,component_export=root,component=town.name(root))
    if "StaticMesh" in p:
        asset=town.asset(i32(p["StaticMesh"],0))
    else:
        archetype=e[2]
        bp=Package(town.asset(town.exports[j][0]).with_suffix(".uasset"))
        template=bp.named(town.name(archetype))
        tp,_=bp.properties(bp.data(template))
        asset=bp.asset(i32(tp["StaticMesh"],0))
        source.update(blueprint=bp.path.name,template_export=template,template=bp.name(template),
                      template_hashes=bp.hashes)
        p={**tp,**p}
    return asset,source,matrix(p)


def body(asset):
    package=Package(asset.with_suffix(".uasset"))
    j=package.named("BodySetup_0")
    data=package.data(j)
    props,_=package.properties(data)
    trace=package.names[i32(props["CollisionTraceFlag"],0)] if "CollisionTraceFlag" in props else "not_serialized"
    agg=package.properties(props["AggGeom"])[0] if "AggGeom" in props else {}
    boxes=[]
    hulls=[]
    for field in ("BoxElems","ConvexElems"):
        if field not in agg:
            continue
        array=agg[field]
        name,kind,p,end=package.tag(array,4)
        if name!=field or kind!="StructProperty":
            raise ValueError("Unexpected element header")
        for _ in range(i32(array,0)):
            elem,p=package.properties(array,p)
            if field=="BoxElems":
                ext=np.array([struct.unpack("<f",elem[k])[0] for k in "XYZ"])*.005
                boxes.append((vector(elem,"Center"),vector(elem,"Rotation"),ext))
            else:
                tr=package.properties(elem["Transform"])[0]
                if not (np.allclose(vector(tr,"Translation"),0) and
                        np.allclose(vector(tr,"Scale3D",(1,1,1)),1) and
                        np.allclose(struct.unpack("<4f",tr["Rotation"]),[0,0,0,1])):
                    raise ValueError("Nonidentity hull transform")
                v=elem["VertexData"]
                _,_,pos,last=package.tag(v,4)
                hulls.append(np.frombuffer(v[pos:last],"<f4").reshape(i32(v,0),3))
        if p!=end:
            raise ValueError("Truncated element array")
    return package,trace,boxes,hulls


def dump(folder,key,data):
    (folder/(key+".json")).write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf8")


def build(folder):
    folder.mkdir(exist_ok=True,parents=True)
    town=Package(ASSETS/"Maps/Town01.umap")
    export=ROOT/"data/exports/Town01"
    objects=list(map(json.loads,(export/"objects.jsonl").read_text(encoding="utf8").splitlines()))
    bounds=np.load(export/"boxes.npy")
    manifest,roads,complexes,boxes,convex=[],[],[],[],[]
    for label in ("Roads","Sidewalks","Static","Poles"):
        for record,b in zip(objects,bounds,strict=True):
            if record["label"]!=label:
                continue
            x,y,z,hx,hy,hz,_,angle,_=b
            c,s=abs(np.cos(angle)),abs(np.sin(angle))
            if (x+hx*c+hy*s<.5 or x-hx*c-hy*s>5.5 or y+hy*c+hx*s<8 or y-hy*c-hx*s>24
                    or z-hz>2.25 or z+hz<-.5):
                continue
            actor=record["name"].rsplit("_SM_",1)[0]
            asset,source,(m,yaw)=actor_mesh(town,actor)
            package,trace,local_boxes,hulls=body(asset)
            rel=asset.relative_to(ASSETS).as_posix()+".uexp"
            if not (np.allclose(m[:3,3],record["pose"][:3],atol=1.e-5,rtol=0) and
                    abs(np.sin(yaw-record["pose"][4]))<1.e-5 and np.cos(yaw-record["pose"][4])>0):
                raise ValueError(f"Actor mismatch: {record}")
            parent={k:record[k] for k in ("row","name","id","label")}
            streams=read_asset(asset.with_suffix(".uexp"))
            meshes=[r for r in streams if r["kind"]=="MESH"]
            if len(meshes)!=1:
                raise ValueError(rel)
            stream=meshes[0]
            row=dict(asset=rel,offset=stream["offset"],matrix=m.tolist())
            print(parent["row"],rel,trace,flush=True)
            manifest.append(dict(parent=parent,**source,**row,collision_trace=trace,hashes=package.hashes,
                                 box_count=len(local_boxes),convex_count=len(hulls)))
            if label=="Roads":
                roads.append(row)
                continue
            complexes.append(row)
            for idx,(pos,rot,ext) in enumerate(local_boxes):
                if abs(rot[0])+abs(rot[2])>1.e-5:
                    raise ValueError("Tilted local box")
                center=(m@np.r_[pos,1])[:3]
                boxes.append(dict(parent=parent,asset=rel,element=idx,
                                  box=[*center,float(yaw+np.radians(rot[1])),*ext]))
            volumes=[r for r in streams if r["kind"]=="CVXM"]
            if len(volumes) not in (len(hulls),2*len(hulls)):
                raise ValueError("Unmatched convex payload")
            for hull,r in zip(hulls,volumes):
                # The first group contains unmirrored convex shapes. Check that
                # each cooked vertex matches a source vertex to within .01 cm.
                error=np.linalg.norm(hull[:,None]-r["vertices"][None],axis=2).min(0).max()
                if error>.01:
                    raise ValueError((rel,error))
                convex.append(dict(asset=rel,offset=r["offset"],matrix=m.tolist()))
    dump(folder,"instances",roads)
    dump(folder,"complex",complexes)
    dump(folder,"boxes",boxes)
    dump(folder,"convex",convex)
    dump(folder,"manifest",dict(map_hashes=town.hashes,objects=manifest))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"logs/cooked-town")
    build(parser.parse_args().out)
