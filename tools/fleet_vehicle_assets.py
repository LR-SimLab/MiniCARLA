"""Offline CARLA 0.9.15 vehicle definitions, body setups and native PhysX streams."""
import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import zlib
for flag in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[flag]="1"
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
import numpy as np
from cooked_vehicle import BP, Package, unpack, require
from cooked_geometry import ROOT as BASE, ASSETS as ROOT, read_asset, describe

OUT=BASE/'data/fleet-vehicles'
PRIORITY=("mini.cooper_s_2021","lincoln.mkz_2017","lincoln.mkz_2020","chevrolet.impala","nissan.patrol_2021",
          "dodge.charger_2020","audi.tt","ford.mustang","mercedes.coupe_2020","dodge.charger_police",
          "dodge.charger_police_2020","tesla.model3")
PREFIX="WindowsNoEditor/CarlaUE4/Content/Carla/"
INDEX={}


def guard():
    buf=ctypes.create_string_buffer(64)
    ctypes.c_uint32.from_buffer(buf).value=64
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
        raise ctypes.WinError()
    if ctypes.c_uint64.from_buffer(buf,16).value<6*2**30:
        raise MemoryError("Reserve 6 GiB")


def constrain():
    k=ctypes.windll.kernel32
    mask,system=ctypes.c_size_t(),ctypes.c_size_t()
    h=ctypes.c_void_p(-1)
    require(k.GetProcessAffinityMask(h,ctypes.byref(mask),ctypes.byref(system)) and
            k.SetProcessAffinityMask(h,ctypes.c_size_t(mask.value & -mask.value)) and k.SetPriorityClass(h,0x4000),"CPU guard")
    guard()


def package(path):
    guard()
    for ext in ('.uasset','.uexp'):
        rel=path.with_suffix(ext)
        row=INDEX[rel.as_posix()]
        file=ROOT/rel
        require(file.resolve().is_relative_to(ROOT.resolve()) and file.stat().st_size==row[3]<128*1024**2,rel.as_posix())
        with file.open("rb") as f:
            crc=0
            for chunk in iter(lambda:f.read(1024**2),b''):
                crc=zlib.crc32(chunk,crc)
        require(crc==row[5],rel.as_posix()+" CRC")
    return Package(ROOT,path)


def factory():
    s=package(BP/'VehicleFactory')
    e=s.exports[3]
    pos=e[-1]-s.base
    key,t,sub,n,ne=s.tag(pos,pos+e[-2])
    require(key=='Vehicles',"VehicleFactory CDO")
    o=s.tag(n+4,ne)[3]
    models={}
    for j in range(unpack(s.e,n,'i')[0]):
        d={"index":j}
        while s.fname(o)!='None':
            key,t,sub,b,o=s.tag(o,ne)
            if t=='StrProperty':
                d[key]=s.e[b+4:o].rstrip(b'\0').decode()
            if t=='IntProperty':
                d[key]=unpack(s.e,b,"i")[0]
            if t=='ObjectProperty':
                d[key]=s.ancestry(unpack(s.e,b,"i")[0])[0][12:]
            if t=='BoolProperty':
                d[key]=sub
        o+=8
        name=("vehicle."+d["Make"]+"."+d["Model"]).lower()
        require(name not in models and Path(name).name==name,"duplicate/invalid model")
        models[name]=d
    require(o==ne,"Incomplete factory")
    return dict(models=models,package=s.result)


def link(pkg,key):
    path=pkg.audit[key]["object_path"][0]
    require(path.startswith('/Game/Carla/'),path)
    return Path(path[12:])


def export(pkg,name):
    index,=[i for i in range(1,len(pkg.exports)+1) if pkg.obj(i)==name]
    return pkg.read(index)


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".part")
    tmp.write_bytes(data if isinstance(data,bytes) else json.dumps(data,allow_nan=False,indent=1).encode())
    tmp.replace(path)


def transform(points,xyz,xyzw,scale):
    v=np.asarray(points)*np.asarray(scale)
    q=np.asarray(xyzw[:3])
    return v+2*np.cross(q,np.cross(q,v)+xyzw[3]*v)+np.asarray(xyz)


def bike_reference(pkg,kind,expected=None):
    # 4WheeledBike stores socket exports before its Skeleton and a Guid field.
    j,=[i for i,e in enumerate(pkg.exports,1) if pkg.obj(e[0])==kind]
    row=pkg.exports[j-1]
    pos=row[-1]-pkg.base
    stop=pos+row[-2]
    while pkg.fname(pos)!="None":
        key,t,sub,b,pos=pkg.tag(pos,stop)
        if key=="BoneTree":
            expected=unpack(pkg.e,b,"i")[0]
    require(expected and 1<expected<1000,"missing bike bone count")
    sig=struct.pack("<4i",expected,pkg.names.index("Bike_Rig"),0,-1)
    off=pkg.e.index(sig,pos+8,stop)
    begin=off+4+12*expected
    require(unpack(pkg.e,begin,"i")[0]==expected and begin+4+40*expected<=stop,"bike reference")
    result={}
    for i in range(expected):
        p=off+4+i*12
        parent=unpack(pkg.e,p+8,"i")[0]
        tr=unpack(pkg.e,begin+4+40*i,"10f")
        require((-1<parent<i if i else parent==-1) and abs(sum(x*x for x in tr[:4])-1)<1e-5,"bike transform")
        result[pkg.fname(p)]=dict(index=i,parent=parent,xyzw=tr[:4],xyz_cm=tr[4:7],scale=tr[7:])
    pkg.result.update(bones=result,reference_offset=off)
    return result


def extract(name,model):
    folder=OUT/name
    packages={}
    def load(path):
        p=package(path)
        packages[path.as_posix()]=p.result
        return p
    main=load(Path(model["Class"]))
    veh=export(main,"VehicleMesh")
    parent=main.result['exports']['VehicleMesh']['template_path'][0]
    base=load(Path(parent[12:]))
    parent_mesh=export(base,"VehicleMesh")
    mesh_path=link(main if "SkeletalMesh" in veh else base,"SkeletalMesh")
    parent_movement=export(base,"MovementComp")
    com=veh.get("BodyInstance",{}).get("COMNudge",parent_mesh.get("BodyInstance",{}).get("COMNudge"))
    motion=export(main,"MovementComp")
    wheel_source=main if "WheelSetups" in motion else base
    if wheel_source is base:
        motion=dict(motion,WheelSetups=parent_movement["WheelSetups"])
    wheels=[]
    tire_paths=[]
    wheel_sources=[]
    for i,setup in enumerate(motion["WheelSetups"]):
        path=link(wheel_source,f"WheelSetups[{i}].WheelClass")
        wheel=load(path)
        obj=export(wheel,"Default__"+setup["WheelClass"])
        wheels.append(obj)
        tire_paths.append(link(wheel,"TireConfig").as_posix())
        wheel_sources.append(path.as_posix())
    configs={p:load(Path(p)).read(1) for p in dict.fromkeys(tire_paths)}
    tire_path=tire_paths[0] if len(configs)==1 else None
    tire=configs.get(tire_path)
    mesh=load(mesh_path)
    links=mesh.read(1)
    skeleton=load(link(mesh,"Skeleton"))
    phys_path=link(mesh,"PhysicsAsset")
    asset=load(phys_path)
    if model["NumberOfWheels"]==2:
        reference=bike_reference(skeleton,"Skeleton")
        bones=bike_reference(mesh,"SkeletalMesh",len(reference))
        root_name="Bike_Rig"
    else:
        count=len(skeleton.read(1)["BoneTree"])
        bones=mesh.reference(count)
        reference=skeleton.reference(count)
        root_name="Vehicle_Base"
    root=bones[root_name]
    poses=[]
    bodies={}
    anchors={}
    for j,e in enumerate(asset.exports,1):
        kind=asset.obj(e[0])
        if kind=="PhysicsConstraintTemplate":
            obj=asset.read(j)["DefaultInstance"]
            anchors[obj["JointName"]]=obj.get("Pos2")
        if kind=="SkeletalBodySetup":
            obj=asset.read(j)
            bodies[obj['BoneName']]=(j,obj)
    for setup in motion["WheelSetups"]:
        # UE FName comparisons do not distinguish the original casing.
        bone,=[b for b in bones if b.casefold()==setup["BoneName"].casefold()]
        require(bones[bone]["parent"]==0,bone)
        offset=setup.get("AdditionalOffset",[0.,0.,0.])
        xyz=(transform(bones[bone]["xyz_cm"],root["xyz_cm"],root["xyzw"],root["scale"])+offset).tolist()
        poses.append(dict(bone=bone,mesh_plus_offset_cm=xyz,skeleton_parent_cm=reference[bone]["xyz_cm"],
                          constraint_pos2_cm=anchors.get(bone)))
    j,chassis=bodies[root_name]
    meta=asset.result['exports'][asset.obj(j)]
    streams=[s for s in read_asset((ROOT/phys_path).with_suffix(".uexp"))
             if meta["tagged_end"]<=s["offset"]<meta["end"] and s["kind"]=="CVXM"]
    convexes=chassis["AggGeom"].get("ConvexElems",[])
    require(len(streams) in (len(convexes),2*len(convexes)),"unexpected CVXM count")
    pairs=[]
    binary={}
    for i,convex in enumerate(convexes):
        tag=meta["tags"][f"AggGeom.ConvexElems[{i}].VertexData"]
        raw=np.frombuffer(asset.e,dtype="<f4",count=3*tag["count"],offset=tag["elements_offset"]).reshape(-1,3)
        tr=convex["Transform"]
        # FKConvexElem's transform is already baked into NXS. Never apply it twice.
        raw=transform(raw,tr["Translation"],tr["Rotation"],tr["Scale3D"])
        pair=dict(index=i,transform=tr,transform_baked=True)
        for key,idx in (("chassis",i),("mirror",i+len(convexes))):
            if idx>=len(streams):
                continue
            s=streams[idx]
            vertices=s["vertices"]
            expected=raw if key=="chassis" else raw*[-1.,1.,1.]
            error=float(np.linalg.norm(vertices[:,None]-expected[None,:],axis=2).min(1).max())
            require(error<.05,f"convex {i} {key} source mismatch {error}")
            file=f"{key}_{i}.bin"
            b=asset.e[s["offset"]:s["offset"]+s["length"]]
            require(sha256(b).hexdigest()==s["sha256"] and b.startswith(b'NXS\x01CVXM'),file)
            binary[file]=b
            pair[key]=dict(**describe(s),file=file,max_source_error_cm=error)
        pairs.append(pair)
    mesh_pose=dict(xyz_cm=veh.get('RelativeLocation',[0,0,0]),pyr_deg=veh.get('RelativeRotation',[0,0,0]),scale=veh.get('RelativeScale3D',[1,1,1]))
    record=dict(schema=1,blueprint=name,package=model["Class"],factory=model,movement=motion,
                tire_path=tire_path,wheel_sources=wheel_sources,wheel_tire_paths=tire_paths,
                wheel_tires=[configs[path] for path in tire_paths],
                wheel_setup_source=wheel_source.result["path"],
                vehicle_mesh=veh,parent_mesh=parent_mesh,parent_movement=parent_movement,
                COMNudge_cm=com,wheel_defaults=wheels,wheel_positions=poses,tire=tire,
                chassis=chassis,root_pose=root,mesh_pose=mesh_pose,convexes=pairs,packages=packages,
                physics_asset=phys_path.as_posix(),skeletal_mesh=mesh_path.as_posix(),
                scope="Cooked tagged values and native streams. Untagged engine defaults and runtime mutations are not inferred.")
    for file,b in binary.items():
        save(folder/file,b)
    save(folder/'vehicle.json',record)
    return dict(wheels=len(wheels),factory_wheels=model["NumberOfWheels"],convexes=len(pairs),
                mass=motion.get("Mass",parent_movement.get("Mass")),physics_asset=phys_path.as_posix())


def main():
    constrain()
    parser=argparse.ArgumentParser()
    parser.add_argument("--ids",nargs="+")
    args=parser.parse_args()
    INDEX.update({r[0][len(PREFIX):]:r for r in json.loads((BASE/".sources/dist.json").read_text()) if r[0].startswith(PREFIX)})
    definitions=factory()
    save(OUT/"factory.json",definitions)
    models=definitions["models"]
    order=list(dict.fromkeys(["vehicle."+n for n in PRIORITY]+list(models)))
    report={}
    for name in args.ids or order:
        model=models[name]
        try:
            report[name]=extract(name,model)
            print(name,report[name]["convexes"],flush=True)
        except (ValueError,KeyError,IndexError,struct.error,RuntimeError) as e:
            report[name]=dict(error=str(e))
            print(name,type(e).__name__,str(e)[:140],flush=True)
    if not args.ids:
        save(OUT/"index.json",report)


if __name__=="__main__":
    main()
