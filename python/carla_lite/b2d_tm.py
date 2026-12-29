"""ctypes bridge to the isolated CARLA TM collision and motion-plan stages.

Only background vehicles receive commands. Ego ID 1, background ID 2*slot,
scenario ID 2*actor.id+1. All three namespaces are stable throughout an episode.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
from threading import Lock
import weakref
from types import SimpleNamespace as NS

import numpy as np
from .decision_accel import pack as _pack

LIBRARY=Path(__file__).resolve().parents[2]/'build-physx-mini/Release/lite_tm.dll'
FLEET_LIBRARY=LIBRARY.parents[2]/'build-physx-fleet/Release/lite_tm.dll'
DECISION_LIBRARY=LIBRARY.parents[2]/'build-physx-decision/Release/lite_tm.dll'
_FLOAT_PTR=ct.POINTER(ct.c_float)
_SHARING_ABI=('tm_pin_network','tm_bind_network','tm_release_network')
_networks=weakref.WeakValueDictionary()
_network_lock=Lock()


def fleet_library(default=FLEET_LIBRARY):
    """Explicit override for the decision TM. PhysX itself is unaffected."""
    return DECISION_LIBRARY if os.environ.get('CARLA_LITE_DECISION_TM')=='1' else default


@dataclass(frozen=True,eq=False)
class VerifiedGraph:
    """Identity key for a validated, read-only pair. Never key by town alone."""
    nodes: np.memmap
    locations: np.ndarray
    metadata_digest: bytes

    def __getitem__(self,i):
        return (self.nodes,self.locations)[i]

    def __len__(self):
        return 2


class _Network:
    """Token lifetime is independent of the Host which built the native map."""
    def __init__(self,tm,graph):
        self.graph=graph
        self.prev=tm._prev
        self.landmarks=tm.landmark_table
        self.token=tm.dll.tm_pin_network(tm.handle)
        if not self.token: raise RuntimeError('Could not pin completed TM network')
        weakref.finalize(self,tm.dll.tm_release_network,self.token)


@lru_cache(2)
def _load(path):
    manifest=json.loads(path.with_name('runtime.json').read_text(encoding='utf-8-sig'))
    expected=manifest.get('traffic_manager',{}).get('dll_sha256')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise RuntimeError(f'Traffic manager DLL hash mismatch: {path}')
    dll=ct.CDLL(str(path))
    # Pre-existing adapters use the same pinned ALSM version.
    dll.unregistered_prefixes=tuple(manifest["traffic_manager"].get("unregistered_type_prefixes",("v","w")))
    if hasattr(dll,"tm_inspect"):
        dll.tm_inspect.argtypes=[ct.c_void_p,ct.c_uint32,ct.c_void_p,ct.c_void_p,ct.c_int]
        dll.tm_inspect.restype=ct.c_int
    dll.tm_create.argtypes=[]
    dll.tm_create.restype=ct.c_void_p
    dll.tm_destroy.argtypes=[ct.c_void_p]
    dll.tm_destroy.restype=None
    if all(hasattr(dll,name) for name in _SHARING_ABI):
        dll.tm_pin_network.argtypes=[ct.c_void_p]
        dll.tm_pin_network.restype=ct.c_void_p
        dll.tm_bind_network.argtypes=[ct.c_void_p,ct.c_void_p]
        dll.tm_bind_network.restype=ct.c_int
        dll.tm_release_network.argtypes=[ct.c_void_p]
        dll.tm_release_network.restype=None
    dll.tm_update.argtypes=[ct.c_void_p,_FLOAT_PTR,ct.c_int,_FLOAT_PTR,ct.c_int,_FLOAT_PTR]
    dll.tm_update.restype=ct.c_int
    if hasattr(dll,'tm_control'):
        dll.tm_control.argtypes=[ct.c_void_p,_FLOAT_PTR,ct.c_int,_FLOAT_PTR,ct.c_int,
                                 _FLOAT_PTR,_FLOAT_PTR,ct.c_int,ct.c_double,_FLOAT_PTR]
        dll.tm_control.restype=ct.c_int
        if hasattr(dll,'tm_control3d'):
            dll.tm_control3d.argtypes=dll.tm_control.argtypes+[_FLOAT_PTR]
            dll.tm_control3d.restype=ct.c_int
            if hasattr(dll,'tm_control_hybrid'):
                dll.tm_control_hybrid.argtypes=dll.tm_control3d.argtypes+[_FLOAT_PTR]
                dll.tm_control_hybrid.restype=ct.c_int
            if hasattr(dll,'tm_control_fleet'):
                dll.tm_control_fleet.argtypes=dll.tm_control3d.argtypes[:-1]+[
                    _FLOAT_PTR,_FLOAT_PTR,ct.c_void_p,ct.c_int,ct.c_void_p,_FLOAT_PTR]
                dll.tm_control_fleet.restype=ct.c_int
                if hasattr(dll,'tm_control_fleet_lights'):
                    dll.tm_control_fleet_lights.argtypes=dll.tm_control_fleet.argtypes+[ct.c_void_p]*5
                    dll.tm_control_fleet_lights.restype=ct.c_int
                if hasattr(dll,'tm_set_grid'):
                    dll.tm_set_grid.argtypes=[ct.c_void_p,ct.c_int,_FLOAT_PTR,ct.c_void_p,ct.c_void_p]
                    dll.tm_set_grid.restype=ct.c_int
                if hasattr(dll,'tm_road_plan'):
                    dll.tm_set_links.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p]
                    dll.tm_set_links.restype=ct.c_int
                    if hasattr(dll,'tm_set_rotations'):
                        dll.tm_set_rotations.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p]
                        dll.tm_set_rotations.restype=ct.c_int
                    dll.tm_road_plan.argtypes=[ct.c_void_p,ct.c_uint,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int]
                    dll.tm_road_plan.restype=ct.c_int
                    if hasattr(dll,'tm_upload_path'):
                        dll.tm_upload_path.argtypes=[ct.c_void_p,ct.c_uint,ct.c_void_p,ct.c_int]
                        dll.tm_upload_path.restype=ct.c_int
        dll.tm_cursor.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int]+[ct.c_float]*4
        dll.tm_cursor.restype=ct.c_int
    return dll


def track(actor,waypoints):
    """Cache exact route geometry once per replan, sharing Vehicle.plan's cursor."""
    points=np.empty((len(waypoints),5),np.float32)
    rotations=np.empty((len(waypoints),3),np.float64)
    lengths=np.empty(len(waypoints),np.float64)
    prev=actor.get_location()
    arc=0.
    for i,w in enumerate(waypoints):
        t=w.transform
        p=t.location
        points[i]=(p.x,p.y,p.z,math.radians(t.rotation.yaw),1+max(0,w.junction_id) if w.is_junction else 0)
        # b2d_native._pose stores yaw in degrees, pitch and roll in radians.
        rotations[i]=(math.radians(t.rotation.yaw),getattr(t.rotation,'pitch',0.),getattr(t.rotation,'roll',0.))
        arc+=p.distance(prev)
        lengths[i]=arc
        prev=p
    actor.tm_points=points
    actor.tm_rotations=rotations
    actor.tm_arc=lengths
    actor.tm_lanes=[(w.road_id,w.lane_id) for w in waypoints]
    # Only the directed TM export has complete 64-bit node identities.
    # Never synthesize intersections from spatial tolerances.
    actor.tm_nodes=None
    actor.tm_options=None
    if len(waypoints) and all(getattr(w,'waypoint_id',None) and hasattr(w,'next_count') for w in waypoints):
        actor.tm_nodes=np.asarray([(w.waypoint_id,
            0 if getattr(w,'previous_is_junction',None) is None else 1+int(w.previous_is_junction),
            w.next_count) for w in waypoints],dtype=np.uint64)
        actor.tm_options=np.array([getattr(w,'road_option',255) for w in waypoints],dtype=np.uint8)


def _light_batch(clock, world, fleet, ego_yaw):
    """Send one complete batch. Background IDs start at 1, ego is 0."""
    rows=[]
    tilted=getattr(clock,"tilted_vehicles",False)
    def box(a,yaw):
        p=a.get_location()
        h=a.bounding_box.extent.z
        local=getattr(a.bounding_box,'location',None)
        if tilted:
            pitch,roll=a.transform.rotation.pitch,a.transform.rotation.roll
            x,y,z=(0.,0.,h) if local is None else (local.x,local.y,local.z)
            cp,sp=math.cos(pitch),math.sin(pitch)
            cr,sr=math.cos(roll),math.sin(roll)
            c,s=math.cos(yaw),math.sin(yaw)
            # LibCarla Rotation::RotateVector applied to the local box centre.
            t=cp*x+sp*(sr*y-cr*z)
            b=cr*y+sr*z
            return (p.x+c*t-s*b,p.y+s*t+c*b,p.z+sp*x+cp*(cr*z-sr*y),yaw,*a.size,h,pitch,roll)
        if local is None:
            return p.x,p.y,p.z+h,yaw,*a.size,h
        c,s=math.cos(yaw),math.sin(yaw)
        return (p.x+c*local.x-s*local.y,p.y+s*local.x+c*local.y,p.z+local.z,yaw,*a.size,h)
    for a in fleet:
        rows.append((a.id,*box(a,math.radians(a.transform.rotation.yaw))))
    if getattr(clock,"stop_ids",None) and getattr(world,"drives",None):
        # UStopSignComponent casts actual vehicles, including non-TM actors.
        registered={r[0] for r in rows}
        for k,a in world.drives.items():
            if k not in registered and a.is_alive and a.observed and a.get_location().z>=world.floor-30.:
                rows.append((k,*box(a,math.radians(a.transform.rotation.yaw))))
    ego=world.actors.get(0)
    if ego is not None and ego.is_alive:
        yaw=ego_yaw if ego_yaw is not None else math.radians(ego.transform.rotation.yaw)
        rows.append((0,*box(ego,yaw)))
    return clock.vehicles(rows)


def _state(signals,actor):
    if signals is None: return False,2
    if isinstance(signals,dict):
        state=signals.get(actor.id)
        if state is None: return False,2
        if isinstance(state,(tuple,list)):
            return bool(state[0]),int(state[1])
        return True,int(state)
    # When no LightClock exists, only use overlap with supplied stop-line boxes.
    p=actor.get_location()
    yaw=math.radians(actor.transform.rotation.yaw)
    for x,y,z,heading,_,_,hl,hw,kind,phase in signals:
        if kind!=6 or abs(z-p.z)>2. or math.cos(yaw-heading)<=0.: continue
        c,s=math.cos(heading),math.sin(heading)
        dx,dy=p.x-x,p.y-y
        if abs(dx*c+dy*s)<=hl+actor.size[0] and abs(dy*c-dx*s)<=hw+actor.size[1]:
            return True,int(phase)
    return False,2


@lru_cache(1)
def _landmark_table(file,expected_digest=None):
    raw=file.with_suffix('.meta.json').read_bytes()
    if expected_digest is not None and hashlib.sha256(raw).digest()!=expected_digest:
        raise ValueError('TM graph and landmark metadata generation mismatch')
    meta=json.loads(raw)
    if not meta.get('landmark_sha256'): return None
    source=file.with_suffix('.landmarks.npz')
    with source.open("rb") as stream:
        actual=hashlib.file_digest(stream,"sha256").hexdigest()
    if actual!=meta['landmark_sha256']:
        raise ValueError('Different TM landmarks')
    with np.load(source,allow_pickle=False) as data:
        starts,rows=data['starts'],data['rows']
    if (len(starts)!=meta['nodes']+1 or starts[0]!=0 or starts[-1]!=len(rows)
            or (np.diff(starts)<0).any() or rows.shape!=(len(rows),6)
            or not np.isfinite(rows).all()):
        raise ValueError('Malformed TM landmark export')
    starts.setflags(write=False)
    rows.setflags(write=False)
    return starts,rows,meta['detection_s'],meta['landmark_range_m']


def _markers(index,actor,landmarks):
    if not landmarks or actor.cursor>=len(actor.path): return
    # Associate projected road signs by actual lane and forward trace. Upstream
    # GetLandmarkTargetVelocity then applies its own type and distance checks.
    pos=actor.cursor
    points=actor.tm_points[pos:]
    lanes=actor.tm_lanes[pos:]
    for marker in landmarks:
        kind=str(marker.get('kind','1000001'))
        if kind not in ('1000001','205','206','274'): continue
        lane=marker.get('lane')
        if lane and (lane[0],lane[-1]) not in lanes: continue
        xyz=marker['stop_xyz']
        d=points[:,:3]-xyz
        ds=np.einsum('ij,ij->i',d,d)
        i=ds.argmin()
        if ds[i]>max(1.,float(marker.get('half_width',1.75)))**2: continue
        if math.cos(points[i,3]-marker['stop_yaw'])<=0.: continue
        yield (index,*xyz,int(kind),float(marker.get('value',0.) or 0.))


class TrafficManager:
    """One native instance per BackgroundTraffic, with simultaneous fleet decisions."""
    def __init__(self,gaps,enabled=True,library=None,*,fleet=False):
        self.last={}
        self.controls={}
        self.diagnostics={}
        self.collect_diagnostics=True
        self.light_stage=False
        self.light_weather=np.full(3,np.nan,np.float32)
        self.fleet=fleet
        self.hybrid=None
        self._forget_grid()
        self.elapsed=0.
        self.gaps=gaps
        self.handle=None
        self._destroy=None
        if not enabled: return
        library=Path(library) if library is not None else (fleet_library() if fleet else LIBRARY)
        if not library.is_file():
            if fleet: raise FileNotFoundError(f'Fleet TM required: {library}')
            gaps.add('tm_collision_stage_dll_missing_using_requested_speed')
            return
        self.dll=_load(library)
        if fleet:
            if not hasattr(self.dll,'tm_control'): raise RuntimeError('Fleet TM control ABI missing')
            if not hasattr(self.dll,'tm_control3d'): gaps.add('tm_velocity_input_planar')
            if not hasattr(self.dll,'tm_control_fleet'):
                gaps.add('tm_junction_exit_occupancy_not_exported')
            gaps.add('tm_route_buffer_uses_exported_waypoints')
        self.handle=self.dll.tm_create()
        if not self.handle: raise RuntimeError('tm_create failed')
        self._destroy=weakref.finalize(self,self.dll.tm_destroy,self.handle)
        self.actors=np.empty((32,14),np.float32)
        self.out=np.empty((32,12 if fleet else 4),np.float32)
        self.path=np.empty((2048,5),np.float32)
        if fleet:
            self._graph=np.empty((len(self.path),3),np.uint64)
            self.light_stage=hasattr(self.dll,"tm_control_fleet_lights")
            if not self.light_stage:gaps.add("tm_vehicle_light_stage_missing")
            self._options=np.empty(len(self.path),np.uint8)
            self._buffers()

    def inspect(self,actor_id):
        """Read one completed TM tick, using a managed actor's host ID.

        Background actors retain 2*id when autopilot is disabled. Other
        actors have 2*id+1. No query in the regular observation loop.
        """
        if not self.handle or not hasattr(self.dll,"tm_inspect"):
            raise RuntimeError("Rebuild the decision Traffic Manager with diagnostic support")
        state=np.empty(18,np.float64)
        ids=np.empty(len(self.actors)+2,np.uint64)
        n=self.dll.tm_inspect(self.handle,2*actor_id,state.ctypes.data,ids.ctypes.data,len(ids))
        if n==-2:return None
        if not 0<=n<=len(ids)-2:raise RuntimeError(f"tm_inspect failed: {n}")
        return dict(buffer=int(state[0]),grid=int(state[2]) if state[1] else None,
                    front=state[3:6].tolist(),first=int(ids[0]),last=int(ids[1]),
                    lead_id=int(state[6]),lead_distance=state[7],lock_distance=state[8],
                    desired_kmh=state[9],following_m=state[10],tail=state[11:14].tolist(),
                    original_buffer=int(state[14]),original_tail=state[15:18].tolist(),
                    candidates=ids[2:2+n].tolist())

    def _buffers(self):
        """Private contiguous TM staging. Never shared with another episode."""
        n=len(self.actors)
        self._meta=np.empty((n,5),np.float32)
        self._orientations=np.empty((n,3),np.float32)
        self._physics=np.empty(n,np.float32)
        self._ignore=np.empty(n,np.float32)
        self._exit=np.empty(n,np.int32)
        self._automatic=np.empty(n,np.uint8)
        self._masks=np.empty(n,np.uint32)
        self._next_masks=np.empty(n,np.uint32)

    def close(self):
        if self._destroy is not None: self._destroy()
        self.handle=None
        self._forget_grid()

    def _forget_grid(self):
        self._packed_geometry=None
        self._grid_graph=None
        self._node_view=None
        self._shared_network=None
        self._prev=None
        self._plan=self._road_state=None
        self._plan_addr=self._road_state_addr=None
        self.landmark_table=None
        self.network=False

    def _set_grid(self,graph):
        """Bind one immutable export. Plans and all mutable TM state stay local."""
        if not self.handle: raise RuntimeError('Cannot set grid on closed TM')
        if graph is self._grid_graph: return
        if not hasattr(self.dll,'tm_set_grid'):
            self.gaps.add('tm_grid_abi_missing')
            return
        self._forget_grid()
        try:
            self._bind_grid(graph)
            if self.network:
                # Keep the read-only mapping and filename on the graph.
                # Index a plain view to avoid per-actor memmap dispatch.
                self._node_view=np.asarray(graph[0])
        except Exception:
            # A bad link or landmark table must not leave a half-installed
            # network reachable via a later road_plan() on this Host.
            self._forget_grid()
            self.dll.tm_set_grid(self.handle,0,None,None,None)
            raise

    def _bind_grid(self,graph):
        if not (isinstance(graph,VerifiedGraph) and all(hasattr(self.dll,k) for k in _SHARING_ABI)):
            return self._upload_grid(graph)
        if graph.nodes.flags.writeable or graph.locations.flags.writeable:
            raise ValueError('Cannot share writable TM geometry')
        # Only construction/binding takes a lock. The DLL copies the const
        # shared_ptr, so all reads, closes and ticks of other Hosts are independent.
        key=(self.dll._handle,graph)
        with _network_lock:
            shared=_networks.get(key)
            if shared is None:
                self._upload_grid(graph)
                if not self.network: return
                shared=_Network(self,graph)
                _networks[key]=shared
            else:
                status=self.dll.tm_bind_network(self.handle,shared.token)
                if status: raise RuntimeError(f'tm_bind_network failed: {status}')
                self._prev=shared.prev
                self._allocate_plan()
                self.landmark_table=shared.landmarks
                self._grid_graph=graph
                self.network=True
            self._shared_network=shared

    def _upload_grid(self,graph):
        args=(0,None,None,None)
        if graph is not None:
            nodes,locations=graph
            def column(name):
                if isinstance(nodes,np.ndarray): return nodes[name]
                return [node[name] for node in nodes]
            try:
                xyz=np.ascontiguousarray(locations,dtype=np.float32)
                ids=np.ascontiguousarray(column('waypoint_id'),dtype=np.uint64)
                grids=np.column_stack((column('junction_id'),column('geodesic_grid_id')))
                grids=np.ascontiguousarray(grids,dtype=np.int32)
                n=len(nodes)
                if (not n or xyz.shape!=(n,3) or ids.shape!=(n,) or grids.shape!=(n,2)
                        or not np.isfinite(xyz).all() or not ids.all()):
                    raise ValueError('Incomplete TM graph')
                args=(n,xyz.ctypes.data_as(_FLOAT_PTR),ids.ctypes.data,grids.ctypes.data)
            except (KeyError,TypeError,ValueError,OverflowError):
                self.gaps.add('tm_grid_incomplete')
        status=self.dll.tm_set_grid(self.handle,*args)
        if status: raise RuntimeError(f'tm_set_grid failed: {status}')
        self.network=False
        if (args[0] and hasattr(self.dll,'tm_road_plan') and isinstance(nodes,np.ndarray)
                and 'lane_width' in nodes.dtype.names):
            prev=np.full(n,-1,np.int32)
            one=nodes['total_previous']==1
            prev[one]=nodes['is_junction'][nodes['previous'][one,0]]
            edges=np.column_stack((nodes['is_junction'],nodes['junction_id'],prev,
                                   nodes['total_next'],nodes['next'],nodes['road_id'])).astype(np.int32,copy=False,order='C')
            status=self.dll.tm_set_links(self.handle,n,edges.shape[1],edges.ctypes.data)
            if status: raise RuntimeError(f'tm_set_links failed: {status}')
            if hasattr(self.dll,'tm_set_rotations'):
                names=('pitch_deg','yaw_deg','roll_deg')
                if not set(names).issubset(nodes.dtype.names):
                    self.gaps.add('tm_waypoint_rotations_missing')
                else:
                    pyr=np.ascontiguousarray(np.column_stack([nodes[k] for k in names]),dtype=np.float32)
                    if pyr.shape!=(n,3):raise ValueError("Invalid TM waypoint rotations")
                    status=self.dll.tm_set_rotations(self.handle,n,pyr.ctypes.data)
                    if status:raise RuntimeError(f'tm_set_rotations failed: {status}')
            prev.setflags(write=False)
            self._prev=prev
            self._allocate_plan()
            if getattr(nodes,'filename',None):
                self.landmark_table=_landmark_table(Path(nodes.filename),getattr(graph,'metadata_digest',None))
            self.network=True
        self._grid_graph=graph

    def _allocate_plan(self):
        # The native planner consumes the six floats during this call. Its
        # result is copied to the per-actor token before processing a peer.
        self._road_state=np.empty(6,np.float32)
        self._road_state_addr=self._road_state.ctypes.data
        self._plan=np.empty(2049,np.int32)
        self._plan_addr=self._plan.ctypes.data

    def _query_network(self,a):
        """Advance CARLA's real LocalizationStage exactly once, in actor order."""
        if getattr(a,'tm_import_path',None):
            targets=np.ascontiguousarray(a.tm_import_path,dtype=np.float32)
            if targets.ndim!=2 or targets.shape[1]!=3: raise ValueError('Expected a list of XYZ goals')
            status=self.dll.tm_upload_path(self.handle,2*a.id,targets.ctypes.data,len(targets))
            if status: raise RuntimeError(f'tm_upload_path failed: {status}')
            a.tm_import_path=None
        p=a.get_location()
        r=a.transform.rotation
        self._road_state[:]=(p.x,p.y,p.z,math.degrees(r.pitch),r.yaw,math.hypot(a.v.x,a.v.y,a.v.z))
        n=self.dll.tm_road_plan(self.handle,2*a.id,self._road_state_addr,a.world.town=='Town03',
                                self._plan_addr,len(self._plan))
        if not 0<n<len(self._plan): raise RuntimeError(f'tm_road_plan failed: {n}')
        if self._plan[-1]: self.gaps.add('tm_dead_end_on_exported_graph')
        return n

    def road_plan(self,a):
        """Preserve the original LocalizationStage buffer across junctions and ticks."""
        n=self._query_network(a)
        # Always execute CARLA's road planner. Its exact waypoint sequence
        # often stays unchanged for many 50 ms ticks. Only reuse the packing
        # of an identical result on the same immutable network.
        token=self._plan[:n].tobytes()
        last=getattr(a,'_tm_plan_pack',None)
        if last is not None and last[0] is self._grid_graph and last[1]==token:
            a.network_front=int(self._plan[0])
            return NS(cursor=0,get_location=a.get_location,**last[2])
        ix=np.frombuffer(token,dtype=self._plan.dtype)
        nodes=self._node_view[ix]
        pos=nodes['xyz']
        a.network_front=int(ix[0])
        angles=np.radians(np.column_stack([nodes[x] for x in ('yaw_deg','pitch_deg','roll_deg')]).astype(float))
        points=np.empty((n,5),np.float32)
        points[:,:3]=pos
        points[:,3]=angles[:,0]
        points[:,4]=np.where(nodes['is_junction'],1+np.maximum(nodes['junction_id'],0),0)
        meta=np.empty((n,3),np.uint64)
        meta[:,0]=nodes['waypoint_id']
        meta[:,1]=self._prev[ix]+1
        meta[:,2]=nodes['total_next']
        options=nodes["road_option"] if "road_option" in nodes.dtype.names else np.full(n,255,np.uint8)
        for buf in (points,angles,meta,pos,options):buf.setflags(write=False)
        packed=dict(indices=ix,tm_points=points,tm_rotations=angles,tm_nodes=meta,
                    tm_options=options,
                    tm_lanes=tuple(zip(nodes['road_id'],nodes['lane_id'])),path=pos,network=True)
        a._tm_plan_pack=(self._grid_graph,token,packed)
        return NS(cursor=0,get_location=a.get_location,**packed)

    def advance_cursor(self,actor):
        """Apply CARLA's LocalizationStage purge to the measured pose before BA."""
        if not self.fleet or not self.handle: raise RuntimeError('Fleet TM required')
        points=actor.tm_points
        start=int(actor.cursor)
        if start<0 or start!=actor.cursor:raise ValueError("Invalid TM cursor")
        n=len(points)-start
        if n<=0:return actor.cursor
        if points.ndim!=2 or points.shape[1]!=5:raise ValueError("Expected Nx5 waypoints")
        if points.dtype!=np.float32 or not points.flags.c_contiguous or not points.flags.aligned:
            points=np.require(points,dtype=np.float32,requirements=("C","A"))
        pos=actor.get_location()
        yaw=math.radians(actor.transform.rotation.yaw)
        # Keep the array alive for the entire synchronous LocalizationStage
        # call. Its address is never retained by the native buffer view.
        count=self.dll.tm_cursor(self.handle,points.ctypes.data+start*points.strides[0],n,
                                 pos.x,pos.y,pos.z,yaw)
        if not 0<=count<=n: raise RuntimeError(f'tm_cursor returned {count}')
        actor.cursor+=count
        return actor.cursor

    def _append_path(self,offset,vehicle,include_graph=False):
        start=vehicle.cursor
        points=vehicle.tm_points
        pos=vehicle.get_location()
        stop=start
        if getattr(vehicle,'network',False):
            stop=len(points)
        elif start<len(points):
            remaining=(math.inf if self.fleet else 60.)-pos.distance(vehicle.path[start])
            if remaining>=0:
                arc=vehicle.tm_arc
                stop=int(arc.searchsorted(arc[start]+remaining,side='right'))
        count=max(1,stop-start)
        if offset+count>len(self.path):
            bigger=np.empty((max(2*len(self.path),offset+count),5),np.float32)
            bigger[:offset]=self.path[:offset]
            self.path=bigger
            if self.fleet:
                graph=np.empty((len(bigger),3),np.uint64)
                graph[:offset]=self._graph[:offset]
                self._graph=graph
                options=np.empty(len(bigger),np.uint8)
                options[:offset]=self._options[:offset]
                self._options=options
        if stop>start:
            self.path[offset:offset+count]=points[start:stop]
        else:
            self.path[offset]=(pos.x,pos.y,pos.z,math.radians(vehicle.transform.rotation.yaw),0.)
        if include_graph:
            nodes=getattr(vehicle,"tm_nodes",None)
            if self.light_stage:
                options=getattr(vehicle,"tm_options",None)
                dst=self._options[offset:offset+count]
                if options is not None and start+count<=len(options):
                    dst[:]=options[start:start+count]
                else:
                    dst.fill(255)
                    if options is not None and start<len(options):
                        dst[:len(options)-start]=options[start:]
            segment=self._graph[offset:offset+count]
            if nodes is None or start>=len(nodes):
                self.gaps.add('tm_junction_waypoint_ids_incomplete')
                segment.fill(0)
            else:
                segment[:]=nodes[start:start+count]
        return count

    def update(self,background,world,desired_kmh,lead_distance,*,ego_yaw=None,ego_velocity=None,
               lane_offset=0.,signals=None,elapsed=None,landmarks=None,detached=()):
        self.last.clear()
        self.controls.clear()
        self.diagnostics.clear()
        hybrid=self.hybrid
        if hybrid is not None and not (self.fleet and self.handle and hasattr(self.dll,'tm_control_hybrid')):
            raise RuntimeError('Hybrid TM requires a fleet build exporting tm_control_hybrid')
        # Disabled background spawning also disables the TM DLL. The ego
        # still enters and leaves traffic light triggers in that mode.
        clock=self.fleet and hasattr(signals,'vehicles')
        if not self.handle and not clock: return self.last
        fleet=[a for a in background.values() if a.is_alive]
        controlled={a.scenario_id for a in fleet if hasattr(a,'scenario_id')}
        if clock:
            signals=_light_batch(signals,world,(*fleet,*detached) if detached else fleet,ego_yaw)
        if not self.handle: return self.last
        if self.fleet:
            self.elapsed=self.elapsed+.05 if elapsed is None else float(elapsed)
            if signals is None: self.gaps.add('tm_vehicle_light_state_unavailable')
            elif not isinstance(signals,dict): self.gaps.add('tm_stop_line_overlap_without_light_clock')
            if landmarks is None: self.gaps.add('tm_road_landmarks_not_supplied')
            if isinstance(landmarks,dict):
                landmarks=landmarks.get('lights',[])+landmarks.get('signs',[])
            signs=[]
        if not fleet and not detached:
            if hybrid is not None: hybrid.move({})
            return self.last
        capacity=len(fleet)+len(world.actors)+len(detached)
        if capacity>len(self.actors):
            self.actors=np.empty((2*capacity,14),np.float32)
            self.out=np.empty((2*capacity,12 if self.fleet else 4),np.float32)
            if self.fleet:self._buffers()
        if self.fleet:
            meta=self._meta
            orientations=self._orientations
            # Only the controlled prefix is populated for traffic decisions.
            meta[len(fleet):capacity].fill(0)
        rows=self.actors
        offset=0
        native_front={}
        extended=self.fleet and hasattr(self.dll,'tm_control_fleet')
        if extended: self._set_grid(getattr(world,'tm_graph',None))
        if hybrid is not None or extended:
            physics=self._physics
            physics[:capacity].fill(1)
            fronts={}
        if extended:
            ignore=self._ignore
            ignore[len(fleet):capacity].fill(0)
            exit_status=self._exit
            exit_status[:capacity].fill(-1)
        prefix=0
        if (_pack is not None and extended and self.light_stage and hybrid is not None
                and not self.collect_diagnostics and isinstance(signals,dict)
                and self.landmark_table is not None and isinstance(self._grid_graph,VerifiedGraph)
                and self.network and fleet):
            from .b2d_background import Actor
            if self._packed_geometry is None:
                self._packed_geometry=_pack.geometry(self._node_view,self._prev)
            # The native ABI can supply up to 2048 indices plus a status.
            capacity_needed=len(fleet)*(len(self._plan)-1)
            if len(self.path)<capacity_needed:
                self.path=np.empty((capacity_needed,5),np.float32)
                self._graph=np.empty((capacity_needed,3),np.uint64)
                self._options=np.empty(capacity_needed,np.uint8)
            prefix,offset=_pack.network_prefix(self,fleet,self._packed_geometry,Actor,
                desired_kmh,lead_distance,lane_offset,signals,fronts,signs,_state)
        for i in range(prefix,len(fleet)):
            a=fleet[i]
            if self.fleet and not self.light_stage:
                a.tm_lights_unknown=bool(getattr(a,"auto_lights",False))
            if getattr(a,'parking_traffic',False):
                if not self.network: raise RuntimeError('ParkingExit needs the native TM road graph')
                route=self.road_plan(a)
            else:
                route=a.control_path(self) if self.fleet and hasattr(a,'control_path') else a
            if self.collect_diagnostics and route is not a: native_front[a.id]=int(route.indices[route.cursor])
            count=self._append_path(offset,route,extended)
            if extended:
                ignore[i]=getattr(a,'ignore_vehicles',0.)
                if self.light_stage:
                    self._automatic[i]=bool(getattr(a,'auto_lights',False))
                    self._masks[i]=int(getattr(a,'lights',0)) & 0xffffffff
            elif self.fleet and getattr(a,'ignore_vehicles',0.):
                raise RuntimeError('Rebuild TM for per-actor vehicle ignore settings')
            p=a.get_location()
            if hybrid is not None:
                a.hybrid_target=None
                physics[i]=a.hybrid_decision.enabled
                if not physics[i]:
                    if route.cursor<len(route.tm_points):
                        angles=route.tm_rotations[route.cursor]
                    else:
                        r=a.transform.rotation
                        angles=(math.radians(r.yaw),r.pitch,r.roll)
                        self.gaps.add('hybrid_empty_waypoint_buffer')
                    # Exactly the first point in this actor's native TM buffer.
                    fronts[a.id]=(*self.path[offset,:3],*angles)
            # Match MotionPlanStage's float / 3.6f. Dividing a Python double
            # and rounding afterwards turns 20 km/h into 19.999998 on the ABI.
            requested=desired_kmh.get(a.id,0.)
            target=np.float32(requested)/np.float32(3.6) if self.fleet else requested/3.6
            rows[i]=(2*a.id,p.x,p.y,p.z,math.radians(a.transform.rotation.yaw),
                     a.v.x,a.v.y,*a.size,a.kind,target,offset,count,getattr(a,'lead_distance',lead_distance))
            if self.fleet:
                orientations[i]=(math.degrees(a.transform.rotation.pitch),a.transform.rotation.yaw,a.v.z)
                meta[i]=(getattr(a,'lane_offset',lane_offset),*_state(signals,a),getattr(a,'ignore_lights',0.),
                         getattr(a,'ignore_signs',0.))
                if getattr(route,'network',False) and self.landmark_table is not None:
                    starts,table,detection,limit=self.landmark_table
                    radius=np.float32(detection)*np.float32(target)
                    if radius>limit: self.gaps.add('tm_landmark_export_range_exceeded')
                    ix=a.network_front
                    for row in table[starts[ix]:starts[ix+1]]:
                        if row[0]<=float(radius): signs.append((i,*row[1:]))
                else:
                    if getattr(route,'network',False): self.gaps.add('tm_landmarks_from_route_anchors')
                    signs.extend(_markers(i,route,landmarks))
            offset+=count
        n=len(fleet)
        for a in detached:
            if a.id in background or not a.is_alive:
                raise ValueError("Invalid detached TM vehicle")
            p=a.get_location()
            r=a.transform.rotation
            rows[n]=(2*a.id,p.x,p.y,p.z,math.radians(r.yaw),a.v.x,a.v.y,*a.size,a.kind,0.,0.,0.,0.)
            if self.fleet:
                orientations[n]=(math.degrees(r.pitch),r.yaw,a.v.z)
            n+=1
        for ident,a in world.actors.items():
            if ident in controlled: continue
            # ALSM::UpdateUnregisteredActorsData registers only vehicles
            # and walkers. Keep the hero even for a minimal synthetic host.
            if ident and not a.type_id.startswith(self.dll.unregistered_prefixes):continue
            p=a.get_location()
            if not a.is_alive or (ident and p.z<world.floor-30.): continue
            yaw=math.radians(a.transform.rotation.yaw)
            vx,vy=a.v.x,a.v.y
            if ident==0:
                if ego_yaw is not None: yaw=float(ego_yaw)
                if ego_velocity is None:
                    vx,vy=a.speed*math.cos(yaw),a.speed*math.sin(yaw)
                else:
                    vx,vy=map(float,ego_velocity[:2])
            rows[n]=(2*ident+1,p.x,p.y,p.z,yaw,vx,vy,*a.size,a.kind,0.,0.,0.,0.)
            if self.fleet:
                vz=ego_velocity[2] if ident==0 and ego_velocity is not None and len(ego_velocity)>2 else a.v.z
                orientations[n]=(math.degrees(a.transform.rotation.pitch),math.degrees(yaw),vz)
            n+=1
        if not np.isfinite(rows[:n]).all() or not np.isfinite(self.path[:offset]).all():
            raise ValueError('Nonfinite TM actor or path')
        args=(self.handle,rows.ctypes.data_as(_FLOAT_PTR),n,self.path.ctypes.data_as(_FLOAT_PTR),offset)
        if self.fleet:
            signs=np.asarray(signs,dtype=np.float32).reshape(-1,6)
            args+=meta.ctypes.data_as(_FLOAT_PTR),signs.ctypes.data_as(_FLOAT_PTR),len(signs),self.elapsed
            if extended:
                graph=self._graph
                town03=str(getattr(world,'town','')).split('/')[-1]=='Town03'
                args+= (orientations.ctypes.data_as(_FLOAT_PTR),
                    physics.ctypes.data_as(_FLOAT_PTR),ignore.ctypes.data_as(_FLOAT_PTR),
                    graph.ctypes.data,int(town03),exit_status.ctypes.data,self.out.ctypes.data_as(_FLOAT_PTR))
                if self.light_stage:
                    self._next_masks[:len(fleet)]=self._masks[:len(fleet)]
                    status=self.dll.tm_control_fleet_lights(*args,self._options.ctypes.data,
                        self._automatic.ctypes.data,self._masks.ctypes.data,
                        self.light_weather.ctypes.data,self._next_masks.ctypes.data)
                else:
                    status=self.dll.tm_control_fleet(*args)
            elif hybrid is not None:
                status=self.dll.tm_control_hybrid(*args,orientations.ctypes.data_as(_FLOAT_PTR),
                                                physics.ctypes.data_as(_FLOAT_PTR),
                                                self.out.ctypes.data_as(_FLOAT_PTR))
            elif hasattr(self.dll,'tm_control3d'):
                status=self.dll.tm_control3d(*args,orientations.ctypes.data_as(_FLOAT_PTR),
                                             self.out.ctypes.data_as(_FLOAT_PTR))
            else:
                status=self.dll.tm_control(*args,self.out.ctypes.data_as(_FLOAT_PTR))
        else:
            status=self.dll.tm_update(*args,self.out.ctypes.data_as(_FLOAT_PTR))
        if status: raise RuntimeError(f'tm_update returned {status}')
        if self.fleet:
            # The original straight-line radius is FLT_MAX. Its intermediate
            # product with gravity overflows to +inf. No speed cap is intended.
            limits=self.out[:len(fleet),8:10]
            limits[limits>=np.finfo(np.float32).max]=-1.
            deviation=self.out[:len(fleet),11].copy()
            clamped=(deviation==-np.finfo(np.float32).max)
            deviation[clamped]=np.nan
            self.out[:len(fleet),11][~np.isfinite(deviation)]=0.
        if not np.isfinite(self.out[:len(fleet)]).all():
            raise RuntimeError('Nonfinite TM decision')
        if self.light_stage:
            # These are the original VehicleLightStage results. In synchronous
            # mode GetLightState can already see this batch on tick return.
            for j,a in enumerate(fleet):
                mask=int(self._next_masks[j])
                if mask==0xffffffff:
                    self.gaps.add('tm_vehicle_light_source_unknown')
                    a.tm_lights_unknown=True
                else:
                    a.tm_lights_unknown=False
                    if mask!=int(self._masks[j]):
                        a.set_light_state(mask)
        native_output=_pack is not None and self.fleet and not self.collect_diagnostics
        if native_output:
            _pack.commands(fleet,self.out,self.last,self.controls)
        for i,a in enumerate(() if native_output else fleet):
            speed,emergency,hazard,margin=self.out[i,:4]
            if speed<0 or emergency not in (0,1):
                raise RuntimeError(f'Invalid TM decision for actor {a.id}')
            self.last[a.id]=(float(speed),bool(emergency),int(hazard),float(margin))
            if self.fleet:
                if not self.collect_diagnostics:
                    self.controls[a.id]=tuple(map(float,self.out[i,4:7]))
                    continue
                steer,throttle,brake,tl,turn,sign,angular,velocity=map(float,self.out[i,4:])
                self.controls[a.id]=(steer,throttle,brake)
                self.diagnostics[a.id]=dict(tl_hazard=bool(tl),turn_target_mps=turn,
                    landmark_target_mps=sign,angular_deviation=angular,
                    raw_brake_nan=bool(clamped[i]),
                    velocity_deviation=velocity if np.isfinite(deviation[i]) else None)
                if a.id in native_front: self.diagnostics[a.id]['native_tm_front']=native_front[a.id]
                if extended:
                    self.diagnostics[a.id]['junction_exit_status']=int(exit_status[i])
                    self.diagnostics[a.id]['junction_exit_blocked']=bool(exit_status[i]==3)
        if hybrid is not None:
            targets=hybrid.move({key:(*self.last[key][:2],front) for key,front in fronts.items()})
            for a in fleet:
                if self.collect_diagnostics:
                    self.diagnostics[a.id]['physics_enabled']=bool(a.hybrid_decision.enabled)
                if a.id in targets:
                    a.hybrid_target=targets[a.id]
                    # MotionPlanStage sends only ApplyTransform in hybrid
                    # mode. LastAppliedControl is retained by the actor.
                    self.controls[a.id]=getattr(a,"_applied_tm_control",(0.,0.,0.))
                else:
                    a._applied_tm_control=self.controls[a.id]
        return self.last
