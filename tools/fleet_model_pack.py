"""Bind measured PhysX setup to the exact cooked CARLA chassis. CPU-only, offline."""
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
STOCK=ROOT/"logs/fleet-models/stock"
OUT=ROOT/"data/fleet-vehicles"


def read(path):
    return json.loads(path.read_bytes())


def check(ok,field):
    if not ok:
        raise ValueError(field)


def same(a,b,field):
    check(math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-5),f"{field}: {a} vs {b}")


def model(folder):
    name=folder.name
    p=read(folder/"physx.json")
    v=read(folder/"vehicle.json")
    asset=read(OUT/name/"vehicle.json")
    check(p["blueprint"]==v["blueprint"]==asset["blueprint"]==name,"model identity")
    # Only top-level actor state is ephemeral. Preserve the original shape frame,
    # filter words, suspension offsets, drivetrain latency and measured API data.
    for k in ("actor_id","frame","timestamp","transform","velocity","angular_velocity",
              "position","rotation","pose","linear_velocity","speed","acceleration"):
        p.pop(k,None)
    ctl=v["physics_control"]
    n=p["curve_count"]
    check(0<n==len(ctl["torque_curve"])<=8 and len(p["curve"])>=2*n,"torque curve count")
    p["curve"]=p["curve"][:2*n]
    for j,(rpm,torque) in enumerate(ctl["torque_curve"]):
        # The first model3 API knot is negative. Its PhysX normalized RPM is zero.
        same(p["curve"][2*j],max(0,min(1,rpm/ctl["max_rpm"])),"normalized RPM")
        same(p["curve"][2*j+1],torque*10000/p["engine"][1],"normalized torque")
    same(p["latency"],p["down"][0],"autobox latency")
    same(p["mass"],ctl["mass"],"mass")
    same(p["mass"],asset["movement"]["Mass"],"cooked mass")
    nudge=asset["COMNudge_cm"]
    check(len(asset["convexes"])==1 and len(nudge)==3,"single chassis and nudge")
    cv=asset["convexes"][0]["chassis"]
    path=OUT/name/"chassis_0.bin"
    raw=path.read_bytes()
    token=hashlib.sha256(raw).hexdigest()
    check(cv["file"]==path.name and token==cv["sha256"] and len(raw)==cv["length"]
          and raw.startswith(b"NXS\x01CVXM"),"native hull")
    for k in range(3):
        same(nudge[k],100*ctl["center_of_mass"][k],"blueprint COM nudge")
        same(100*p["com"][k],cv["com_cm"][k]+nudge[k],"hull COM")
    check(len(p["shapes"])==5,"shape count")
    body=p["shapes"][0]
    check(body["simulation"] and body["geometry"]=="convex" and body["mesh_scale"]==[1,1,1]
          and body["contact_offset_m"]>0 and body["position_m"]==[0,0,0]
          and body["rotation_xyzw"]==[0,0,0,1],"body geometry")
    check(len(ctl["wheels"])==len(p["wheels"])==len(asset["wheel_positions"])==4,"wheel count")
    for j,(wheel,api) in enumerate(zip(p["wheels"],ctl["wheels"],strict=True)):
        entry=asset["wheel_defaults"][j]
        same(api["tire_friction"],asset["wheel_tires"][j]["FrictionScale"],"tire friction")
        same(wheel["wheel"][0],api["radius"],"radius")
        same(wheel["wheel"][5],api["max_brake_torque"]*10000,"max brake torque")
        for k,key in enumerate(("lat_stiff_max_load","lat_stiff_value","long_stiff_value")):
            same(wheel["tire"][k],api[key],key)
        for key,measured in (("ShapeRadius",wheel["wheel"][0]),("ShapeWidth",wheel["wheel"][1]),
                             ("SuspensionMaxRaise",wheel["suspension"][2]),
                             ("SuspensionMaxDrop",wheel["suspension"][3])):
            if key in entry:
                same(measured,entry[key],key)
        for k,x in enumerate(asset["wheel_positions"][j]["mesh_plus_offset_cm"]):
            same(x,wheel["centre"][k]+p["com"][k]*100,"wheel center")
    # Process-local component and owner IDs are replaced by slot IDs on import.
    for shape in p["shapes"]:
        shape["simulation_filter"][2]=0
        shape["query_filter"][0]=0
    for wheel in p['wheels']:
        wheel['filter'][0]=0
    drag_size=[asset['movement'].get(key,0.) for key in ('ChassisWidth','ChassisHeight')]
    return dict(physx=p,physics_control=ctl,bounding_box=v["bounding_box"],nudge=nudge,drag_size_cm=drag_size,
                hull=path.relative_to(OUT).as_posix(),sha256=token)


def main():
    catalog=read(STOCK/"catalog.json")
    ids={item["id"] for item in catalog["catalog"]}
    models={}
    for folder in sorted(STOCK.glob("vehicle.*")):
        if not folder.is_dir():
            continue
        check(folder.name in ids,"unknown vehicle "+folder.name)
        try:
            models[folder.name]=model(folder)
        except (KeyError,ValueError) as exc:
            raise ValueError(f"{folder.name}: {exc}") from exc
    check(models,"no models")
    path=OUT/"runtime.json"
    tmp=path.with_suffix(".part")
    tmp.write_text(json.dumps(dict(catalog=catalog,models=models),allow_nan=False,indent=1),encoding="utf8")
    tmp.replace(path)
    print(len(models),"verified models,",len(ids),"catalog entries,",path.stat().st_size,"bytes")


if __name__=="__main__":
    main()
