"""Live CARLA 0.9.15 snapshots for the existing DecisionEncoder.

collect_frame runs in the CARLA ABI process while the synchronous world is
stationary. No tick, controller, rendering or Mini world is involved. LiveSnapshot
runs in the encoder process. Only JSON-native numbers and strings cross the ABI.
"""
from __future__ import annotations

import math

import numpy as np


def _xyz(v):
    return [v.x, v.y, v.z]


def _state(actor, state, signal_ids, gaps):
    tr=state.get_transform()
    r=tr.rotation
    v=state.get_velocity()
    q=[*_xyz(tr.location),math.radians(r.yaw),v.x,v.y,
       math.radians(state.get_angular_velocity().z)]
    a=dict(id=actor.id,type=actor.type_id,q=q,pitch=r.pitch,roll=r.roll,vz=v.z)
    attrs=actor.attributes
    for key in ("base_type","special_type","mesh_path","scale","role_name"):
        if key in attrs:
            a[key]=attrs[key]
    box=actor.bounding_box
    a["box"]=dict(location=_xyz(box.location),extent=_xyz(box.extent),
                  rotation=[box.rotation.pitch,box.rotation.yaw,box.rotation.roll])
    if actor.type_id.startswith("vehicle."):
        c=actor.get_control()
        a["control"]=[c.steer,c.throttle,c.brake]
        try:
            a["lights"]=int(actor.get_light_state())
        except (AttributeError,RuntimeError):
            a["lights"]=-1
            gaps.add("vehicle_light_state_missing")
        a["at_light"]=bool(actor.is_at_traffic_light())
        a["light"]=int(actor.get_traffic_light_state())
        linked=actor.get_traffic_light() if a["at_light"] else None
        a["sid"]=str(signal_ids[linked.id]) if linked and linked.id in signal_ids else None
        if a["at_light"] and a["sid"] is None:
            gaps.add("linked_traffic_light_id_missing")
    return a


def collect_frame(world,hero,snap,*,background_ids,signal_ids):
    """Observe the supplied completed tick BEFORE advancing the scenario tree.

    signal_ids maps runtime traffic-light IDs to OpenDRIVE IDs. Each dynamic
    object uses its persistent stock ID, never the iteration position.
    """
    gaps=set()
    state=snap.find(hero.id)
    if state is None or not hero.is_alive:
        raise RuntimeError("No ego in the supplied CARLA tick")
    ego=_state(hero,state,signal_ids,gaps)
    ego["limit_kmh"]=hero.get_speed_limit()
    if not all(map(math.isfinite,(*ego["q"],*ego["control"],ego["limit_kmh"]))):
        raise ValueError("Non-finite ego state or command from CARLA")
    lights={}
    actors=[]
    skipped=[]
    for a in world.get_actors():
        if a.id==hero.id:
            continue
        lamp=a.id in signal_ids
        if not lamp and not a.type_id.startswith(("vehicle.","walker.pedestrian.","static.prop.")):
            continue
        s=snap.find(a.id)
        if s is None or not a.is_alive:
            skipped.append(a.id)
            continue
        if lamp:
            sid=str(signal_ids[a.id])
            phase=int(a.get_state())
            if sid in lights and lights[sid]!=phase:
                gaps.add("conflicting_traffic_light_phases")
                phase=4
            lights[sid]=phase
            continue
        if getattr(a,"is_dormant",False):
            skipped.append(a.id)
            continue
        obj=_state(a,s,signal_ids,gaps)
        # Stock HardBreak can return NaN for an NPC's brake command. This
        # diagnostic is not a BEV input. Never infer a brake light from it.
        for j,value in enumerate(obj.get("control",())):
            if not math.isfinite(value):
                obj.setdefault("invalid_control",{})[("steer","throttle","brake")[j]]=str(value)
                obj["control"][j]=None
                gaps.add("nonfinite_npc_control")
        obj["background"]=a.id in background_ids
        actors.append(obj)
    if world.get_snapshot().frame!=snap.frame:
        raise RuntimeError("CARLA advanced during snapshot collection")
    actors.sort(key=lambda a:(not a["background"],a["id"]))
    return dict(frame=int(snap.frame),ego=ego,actors=actors,lights=lights,
                skipped_ids=skipped,gaps=sorted(gaps))


def _signal(a,refs):
    phase=a.get("light")
    if phase is None or not 0<=phase<=4:
        return 0
    linked=bool(a["at_light"])
    index=refs.get(a.get("sid"),0) if linked else 0
    return (index<<4)|(int(linked)<<3)|(phase+1)


def _geometry(a,gaps):
    from . import decision_snapshot as ds
    from .b2d_speed_limits import _axes
    from .decision_bike_native import BIKES

    name=a["type"]
    flags=0 if a["background"] else ds.SCENARIO
    yaw=a["q"][3]
    orientation=_axes(yaw,math.radians(a["pitch"]),math.radians(a["roll"]))
    box=a["box"]
    center=box["location"]
    extent=box["extent"][:2]
    if name.startswith("vehicle."):
        kind=3 if a.get("base_type")=="bicycle" or name in BIKES else 1
        if a.get("special_type")=="emergency" or name in ds._catalog_info()[1]:
            flags|=ds.EMERGENCY
        mask=a["lights"]
        flags|=(ds.LIGHT_UNKNOWN if mask<0 else
                ((mask & (2047^8))<<ds.LIGHT_SHIFT)|((mask & 8)>>3))
    elif name.startswith("walker."):
        kind=2
    else:
        kind=5 if name in ds._CONSTRUCTION else 4
    if name=="static.prop.mesh":
        from .decision_parked import _catalog
        mesh=_catalog()[0]["assets"].get(a.get("mesh_path"))
        if mesh and a.get("scale"):
            scale=float(a["scale"])
            center=np.asarray(mesh["bounds_m"]["center"])*scale
            extent=np.asarray(mesh["bounds_m"]["extent"][:2])*scale
            flags=ds.PARKED|ds.COOKED_BOX|ds.LIGHT_UNKNOWN
            kind=1
        else:
            gaps.add("unclassified_static_mesh")
    if not flags&ds.COOKED_BOX:
        if min(extent)<=0:
            # A zero-sized live box cannot be rasterized. Only substitute a
            # previously measured CARLA box for precisely the same blueprint.
            measured=ds._catalog_info()[0].get(name)
            if measured is None:
                gaps.add("actor_box_missing:"+name)
                return None
            center,extent=measured[:3],measured[3:]
            gaps.add("catalog_box_used:"+name)
        else:
            pitch,offset,roll=box["rotation"]
            if pitch or offset or roll:
                ax=_axes(math.radians(offset),math.radians(pitch),math.radians(roll))@orientation
                yaw=math.atan2(ax[0,1],ax[0,0])
        flags|=ds.MEASURED_BOX
    xyz=np.asarray(a["q"][:3])+np.asarray(center)@orientation
    return [*xyz,yaw,*a["q"][4:6],*extent,kind,0.],flags


class LiveSnapshot:
    """Pack exactly one live world in DecisionPool.view format. Reuses buffers."""
    def __init__(self,route_id,capacity=192,*,static_radius=56.):
        from .b2d_map_assets import load_route_assets
        from .decision_pool import _arrays,_layout
        if not isinstance(capacity,int) or isinstance(capacity,bool) or capacity<1:
            raise ValueError("Invalid actor capacity")
        self.assets=load_route_assets(str(route_id))
        self.static_radius=static_radius
        self.distant_meshes=0
        self.capacity=capacity
        layout,length=_layout(1,capacity)
        self.view={k:v for k,v in _arrays(layout,np.zeros(length,np.uint8)).items()
                   if not k.startswith("_")}
        self.lamps=self.assets.anchors["lights"]
        self.refs={}
        for i,r in enumerate(self.lamps,1):
            self.refs.setdefault(str(r["id"]),i)
        self.gaps=()
        self._last=None

    def pack(self,frame):
        from .decision_snapshot import UNKNOWN
        i=frame["i"]
        stamp=frame["frame"]
        if i<0 or (i and self._last!=(i-1,stamp-1)):
            raise ValueError("Expected reset or consecutive CARLA and episode frame numbers")
        ego=frame["ego"]
        q=np.asarray(ego["q"],dtype=float)
        delta=self.assets.route[:,:3]-q[:3]
        index=int(np.argmin(np.einsum("ij,ij->i",delta,delta)))
        gaps=set(frame.get("gaps",()))
        rows=[]
        uids={ego["id"]}
        self.distant_meshes=0
        for a in frame["actors"]:
            uid=a["id"]
            if uid<=0 or uid in uids:
                raise ValueError("Invalid or duplicate CARLA actor id")
            uids.add(uid)
            # Town01 registers movable furniture throughout the town. Retain
            # all raw observations but pack static meshes only in the local
            # scene, expanded by the full measured box and origin offset.
            if a["type"]=="static.prop.mesh":
                box=a["box"]
                reach=math.hypot(*box["location"])+math.hypot(*box["extent"])
                if math.dist(a["q"][:2],q[:2])>self.static_radius+reach:
                    self.distant_meshes+=1
                    continue
            data=_geometry(a,gaps)
            if data is not None:
                row,flags=data
                rows.append((uid,row,flags,_signal(a,self.refs)))
        for j,r in enumerate(self.lamps):
            sid=str(r["id"])
            phase=frame["lights"].get(sid)
            if phase not in (0,1,2,3,4):
                gaps.add("signal_phase_missing:"+sid)
                phase=UNKNOWN
            rows.append((-1-j,[*r["stop_xyz"],r["stop_yaw"],0.,0.,.2,r["half_width"],6.,phase],0,0))
        if len(rows)>self.capacity:
            raise ValueError(f"Live frame needs {len(rows)} actor slots, got {self.capacity}")
        v=self.view
        v["state"][0]=q
        v["control"][0]=ego["control"] if i else 0.
        v["index"][0]=index
        v["frame"][0]=i
        v["limit"][0]=ego["limit_kmh"]/3.6
        v["active"][0]=frame["active"]
        v["collision"][0]=bool(frame["hits"])
        v["done"][0]=bool(frame["hits"] or frame["reason"])
        v["changed"][0]=True
        v["reset"][0]=i==0
        v["count"][0]=len(rows)
        for k in ("actors","ids","flags","signal_codes"):
            v[k].fill(0)
        v["signal_codes"][0,0]=_signal(ego,self.refs)
        for j,(uid,row,flags,signal) in enumerate(rows):
            v["actors"][0,j]=row
            v["ids"][0,j]=uid
            v["flags"][0,j]=flags
            v["signal_codes"][0,j+1]=signal
        self.gaps=tuple(sorted(gaps))
        self._last=(i,stamp)
        return v
