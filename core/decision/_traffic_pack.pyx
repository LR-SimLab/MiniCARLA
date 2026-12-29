# distutils: language = c++
# cython: language_level=3
"""Typed data adapters. No controller, vehicle dynamics or time integration."""
from libc.stdint cimport int32_t, int64_t, uint64_t, uint32_t, uint8_t
from libc.math cimport isfinite
import math
import numpy as np

cdef extern from "traffic_pack.hpp" namespace "carla_lite":
    bint gather_plan(const int32_t*, int, int, int, const float*, const uint64_t*,
                     const uint8_t*, float*, uint64_t*, uint8_t*) noexcept
    float velocity(double) noexcept
    float vector_distance(double, double, double) noexcept

ABI = 1

def float32(double x):
    return <float>x

def vector_init(v, double x, double y, double z):
    v.x=<float>x
    v.y=<float>y
    v.z=<float>z

def distance(a,b):
    return vector_distance(<double>a.x-<double>b.x, <double>a.y-<double>b.y, <double>a.z-<double>b.z)

def read_poses(const float[:,::1] states, world, actors, Vec, Transform, Rotation):
    """Build fresh actor transforms in fleet order. Keep exact UE yaw if available."""
    cdef Py_ssize_t i
    cdef bint rotator=states.shape[1]==26
    cdef double pitch,roll,yaw
    drives=world.drives
    if states.shape[1] not in (25,26):
        raise ValueError("Expected native vehicle state")
    # Keep the same NumPy float32 hypot for Actor.speed.
    speed=np.hypot(np.asarray(states)[:,5],np.asarray(states)[:,6]).tolist()
    for i in range(states.shape[0]):
        key=int(states[i,0])
        a=drives[key] if key in drives else actors[key]
        if not a.is_alive: continue
        p=Vec(states[i,1],states[i,2],states[i,3])
        pitch=math.radians(states[i,23])
        roll=math.radians(states[i,24])
        yaw=states[i,25] if rotator else math.degrees(states[i,4])
        a.observed=True
        a._has_body_velocity=True
        a.transform=Transform(p,Rotation(yaw=yaw,pitch=pitch,roll=roll))
        if getattr(a,'retrack_after_teleport',False):
            a.track(world.get_waypoint(a.get_location()))
            a.retrack_after_teleport=False
        a.v=Vec(states[i,5],states[i,6],states[i,21])
        a.speed=speed[i]
        yield key,a,i

def geometry(nodes, previous):
    """Prepack each immutable exported waypoint using road_plan's exact casts."""
    n=len(nodes)
    angles=np.radians(np.column_stack([nodes[x] for x in ('yaw_deg','pitch_deg','roll_deg')]).astype(float))
    points=np.empty((n,5),np.float32)
    points[:,:3]=nodes['xyz']
    points[:,3]=angles[:,0]
    points[:,4]=np.where(nodes['is_junction'],1+np.maximum(nodes['junction_id'],0),0)
    meta=np.empty((n,3),np.uint64)
    meta[:,0]=nodes['waypoint_id']
    meta[:,1]=previous+1
    meta[:,2]=nodes['total_next']
    options=(np.ascontiguousarray(nodes['road_option']) if 'road_option' in nodes.dtype.names
             else np.full(n,255,np.uint8))
    for array in (points,meta,options,angles):
        array.setflags(write=False)
    return points,meta,options,angles

def network_prefix(tm, list fleet, routes, actor_type, desired, double following,
                   double lane_offset, dict signals, dict fronts, list signs, state):
    """Pack only an initial consecutive group of stock road-network actors.
    Remaining arbitrary route providers are visited by the original loop.
    """
    cdef const float[:,::1] points=routes[0]
    cdef const uint64_t[:,::1] links=routes[1]
    cdef const uint8_t[::1] choices=routes[2]
    cdef const double[:,::1] angles=routes[3]
    cdef const int32_t[::1] plan=tm._plan
    cdef float[:,::1] path=tm.path, rows=tm.actors, orientations=tm._orientations, meta=tm._meta
    cdef uint64_t[:,::1] graph=tm._graph
    cdef uint8_t[::1] options=tm._options, auto_lights=tm._automatic
    cdef uint32_t[::1] masks=tm._masks
    cdef float[::1] ignore=tm._ignore, physics=tm._physics
    cdef const int64_t[::1] starts=tm.landmark_table[0]
    cdef const double[:,::1] table=tm.landmark_table[1]
    cdef float detection=tm.landmark_table[2], radius, target
    cdef double limit=tm.landmark_table[3]
    cdef int i=0,n=0,off=0,j=0
    cdef Py_ssize_t k
    if (points.shape[0]==0 or points.shape[1]!=5 or links.shape[1]!=3 or
        points.shape[0]!=links.shape[0] or points.shape[0]!=choices.shape[0] or
        path.shape[1]!=5 or graph.shape[1]!=3 or path.shape[0]!=graph.shape[0] or
        options.shape[0]!=path.shape[0] or path.shape[0]<len(fleet)*(len(plan)-1)):
        raise ValueError("TM buffer sizes inconsistent")
    for a in fleet:
        if type(a) is not actor_type or not getattr(a,"network",False) or "control_path" in vars(a):
            break
        # Calls the original tm_road_plan even with unchanged navigation.
        n=tm._query_network(a)
        if n<=0 or n>=len(plan) or not gather_plan(&plan[0],n,len(points),len(path)-off,
                &points[0,0],&links[0,0],&choices[0],&path[off,0],&graph[off,0],&options[off]):
            raise ValueError("Invalid CARLA waypoint index or count")
        j=plan[0]
        a.network_front=j
        ident=a.id
        p=a.get_location()
        r=a.transform.rotation
        v=a.v
        ignore[i]=getattr(a,'ignore_vehicles',0.)
        auto_lights[i]=bool(getattr(a,'auto_lights',False))
        masks[i]=int(getattr(a,'lights',0)) & 0xffffffff
        a.hybrid_target=None
        physics[i]=a.hybrid_decision.enabled
        if physics[i]==0:
            fronts[ident]=(points[j,0],points[j,1],points[j,2],angles[j,0],angles[j,1],angles[j,2])
        target=velocity(desired.get(ident,0.))
        rows[i,0]=2*ident
        rows[i,1]=p.x
        rows[i,2]=p.y
        rows[i,3]=p.z
        rows[i,4]=math.radians(r.yaw)
        rows[i,5]=v.x
        rows[i,6]=v.y
        rows[i,7]=a.size[0]
        rows[i,8]=a.size[1]
        rows[i,9]=a.kind
        rows[i,10]=target
        rows[i,11]=off
        rows[i,12]=n
        rows[i,13]=getattr(a,'lead_distance',following)
        orientations[i,0]=math.degrees(r.pitch)
        orientations[i,1]=r.yaw
        orientations[i,2]=v.z
        meta[i,0]=getattr(a,'lane_offset',lane_offset)
        active,phase=state(signals,a)
        meta[i,1]=active
        meta[i,2]=phase
        meta[i,3]=getattr(a,'ignore_lights',0.)
        meta[i,4]=getattr(a,'ignore_signs',0.)
        radius=detection*target
        if radius>limit: tm.gaps.add('tm_landmark_export_range_exceeded')
        for k in range(starts[j],starts[j+1]):
            if table[k,0]<=radius:
                signs.append((i,table[k,1],table[k,2],table[k,3],table[k,4],table[k,5]))
        off+=n
        i+=1
    return i,off

def commands(list actors, const float[:,::1] output, dict last, dict controls):
    cdef int i
    cdef float hazard, speed, emergency
    for i in range(len(actors)):
        key=actors[i].id
        speed=output[i,0]
        emergency=output[i,1]
        hazard=output[i,2]
        if speed<0 or (emergency!=0 and emergency!=1):
            raise RuntimeError(f"Invalid TM decision for actor {key}")
        last[key]=(speed,bool(emergency),int(hazard),output[i,3])
        controls[key]=(output[i,4],output[i,5],output[i,6])

def hybrid_rows(hybrid, ids, actors, float[:,::1] rows):
    """Marshal prior and current poses without changing hybrid mode decisions."""
    cdef Py_ssize_t i=0,k
    poses={}
    for key in ids:
        q=tuple(actors[key])
        if len(q)!=9 or not all(map(math.isfinite,q)):
            raise ValueError("Expected a finite pose and velocity")
        poses[key]=q[:6]
        previous=hybrid._decisions.get(key)
        for k in range(3):
            rows[i,k]=q[k]
            rows[i,3+k]=q[6+k]
        if previous is None:
            rows[i,6]=-1
        else:
            rows[i,6]=previous.enabled
            old=hybrid._poses[key]
            end=hybrid._ends[key] if not previous.enabled else None
            v=previous.velocity
            for k in range(3):
                rows[i,7+k]=old[k]
                if end is not None: rows[i,10+k]=end[k]
                rows[i,13+k]=v[k]
        i+=1
    return poses

def hybrid_output(ids, const float[:,::1] rows, decision):
    cdef Py_ssize_t i=0
    result={}
    for key in ids:
        result[key]=decision(bool(rows[i,0]),bool(rows[i,1]),(rows[i,2],rows[i,3],rows[i,4]),
            (rows[i,6],rows[i,7],rows[i,8]) if rows[i,5] else None)
        i+=1
    return result

def stage_background(indices, actors, controls, slots, float[:,::1] batch):
    """Stage the ordinary already-spawned slots. Preserve order of special requests."""
    cdef Py_ssize_t j
    requests=[]
    for ident,slot in indices.items():
        j=slot
        a=actors[ident]
        slots[j]=a
        p=a.get_location()
        u=controls[ident]
        batch[j,0]=ident
        batch[j,1]=p.x
        batch[j,2]=p.y
        batch[j,3]=p.z
        batch[j,4]=math.radians(a.transform.rotation.yaw)
        batch[j,5]=u[0]
        batch[j,6]=u[1]
        batch[j,7]=u[2]
        if a.teleport is not None or a.velocity_request is not None:
            requests.append((slot,a))
    return requests
