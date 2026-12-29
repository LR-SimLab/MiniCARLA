"""Bench2Drive background activity on a cached road corridor, one isolated host per route.

The upstream Blackboard consumer, road spawner, light logic, stop/release,
lane changes, crossing clearances and desired speeds are executed verbatim.
In fleet mode actual Drive4W poses own motion. Cached road paths feed the
Traffic Manager, and the host never integrates these poses a second time.
Missing native collision support is recorded explicitly in BackgroundTraffic.gaps.
"""
import ast
from enum import IntFlag
from functools import lru_cache
import hashlib
import json
import math
from threading import Lock
from types import SimpleNamespace as NS
from weakref import WeakValueDictionary

import numpy as np

from .b2d_behavior_host import Vehicle
from .b2d_tm import TrafficManager, VerifiedGraph, fleet_library, track
from .b2d_sources import BackgroundSources, RoadWaypoint, SOURCES
from .b2d_native import SOURCE_ROOT, _Vec, _location, _pose

PATH=SOURCE_ROOT/'scenarios/background_activity.py'
SHA='c21cb9381323fd0ce26ad7afd4b7ea67e0e06d570ad68db63c91a00b8ec2adf6'
METHODS=(
    '_get_road_radius','_is_location_behind_ego','_is_junction','_update_ego_data',
    '_initialise_road_behavior','_update_parameters','_compute_parameters','_initialise_actor',
    '_stop_road_front_vehicles','_start_road_front_vehicles',
    '_stop_road_back_vehicles','_start_road_back_vehicles',
    '_move_actors_forward','_switch_route_sources','_leave_space_in_front',
    '_leave_crossing_space','_remove_road_lane','_readd_road_lane',
    '_handle_junction_scenario','_clear_junction_middle','_clear_ego_entry',
    '_remove_junction_entries','_remove_junction_exits','_stop_non_ego_route_entries',
    '_extent_road_exit_space','_update_road_actors','_set_road_actor_speed','_set_actors_speed'
)


class Lights(IntFlag):
    Position=1
    LowBeam=2
    HighBeam=4
    Brake=8
    RightBlinker=16
    LeftBlinker=32
    Reverse=64
    Fog=128
    Interior=256
    Special1=512
    Special2=1024


@lru_cache(maxsize=1)
def source():
    payload=PATH.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=SHA:
        raise RuntimeError('Unexpected BackgroundBehavior revision')
    tree=ast.parse(payload,filename=str(PATH))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BackgroundBehavior')
    initialize=[n for fn in cls.body if getattr(fn,'name','') in ('__init__','_get_route_data')
                for n in fn.body]
    defaults={}
    for item in initialize:
        if isinstance(item,ast.Assign) and len(item.targets)==1:
            t=item.targets[0]
            if isinstance(t,ast.Attribute) and isinstance(t.value,ast.Name) and t.value.id=='self':
                if isinstance(item.value,ast.Constant):
                    defaults[t.attr]=item.value.value
    selected=[n for n in tree.body if getattr(n,'name',None) in ('get_lane_key','get_road_key','Source')]
    selected+=[n for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
               and n.targets[0].id.startswith('JUNCTION_') and isinstance(n.value,ast.Constant)]
    cls.body=[n for n in cls.body if getattr(n,'name',None) in METHODS]
    if {n.name for n in cls.body}!=set(METHODS):
        raise ValueError('Missing upstream methods')
    cls.bases=[]
    tree.body=selected+[cls]
    return compile(tree,str(PATH),'exec'),defaults


class Board(dict):
    def set(self,name,value,*args,**kwargs):
        self[name]=value
        return True


_mapped_graphs=WeakValueDictionary()
_graph_lock=Lock()


def _town01_graph(town='Town01'):
    from .b2d_tm_maps import BIN_HASH
    compact=SOURCES.parent/'towns'/town/'tm_graph.npy'
    if compact.is_file():
        raw=compact.with_suffix('.meta.json').read_bytes()
        meta=json.loads(raw)
        if meta['schema']!=2 or meta['town']!=town or meta['source']!=BIN_HASH[town]:
            raise ValueError(f'Unrecognized {town} TM graph')
        digest=hashlib.sha256(raw).digest()
        key=(compact.resolve(),digest)
        with _graph_lock:
            graph=_mapped_graphs.get(key)
            if graph is None:
                with compact.open("rb") as source:
                    actual=hashlib.file_digest(source,"sha256").hexdigest()
                if meta['digest']!=actual:
                    raise ValueError(f'Unrecognized {town} TM graph')
                nodes=np.load(compact,mmap_mode='r',allow_pickle=False)
                if len(nodes)!=meta['nodes']: raise ValueError('Truncated TM graph')
                xyz=np.ascontiguousarray(nodes['xyz'],dtype=np.float64)
                xyz.setflags(write=False)
                graph=VerifiedGraph(nodes,xyz,digest)
                _mapped_graphs[key]=graph
            return graph
    if town!='Town01': return None
    file=SOURCES.parent/'towns/Town01/tm_graph.json'
    if not file.exists(): return None
    data=json.loads(file.read_text(encoding='utf8'))
    if (data['schema']!=1 or data['town']!='Town01' or data['sha256']['Town01.bin']!=
            '310de44ae411b0c957a7b6dec0bf34210ce633726c1b36e2425e8d78dad9bea1'):
        raise ValueError('Unrecognized Town01 TM graph')
    nodes=data['nodes']
    return nodes,np.asarray([n['xyz'] for n in nodes])


def _graph_buffer(actor,wp):
    """Match the nearest TM node and only unambiguous, on-corridor successors.

    Never replace a junction plan, alter a chosen road branch, or advance a
    road actor's BA lifecycle cursor on the coarser TM geometry.
    """
    nodes,xyz=actor.graph
    p=actor.get_location()
    delta=xyz-(p.x,p.y,p.z)
    node=int(np.einsum('ij,ij->i',delta,delta).argmin())
    points=[]
    indices=[]
    road=wp.path[max(0,wp.index-4):]
    if not road: return None
    locations=np.array([(w.transform.location.x,w.transform.location.y,w.transform.location.z) for w in road])
    def aligned(raw):
        diff=locations-raw['xyz']
        d2=np.einsum('ij,ij->i',diff,diff)
        j=int(d2.argmin())
        ref=road[j]
        return (d2[j]<=(ref.lane_width/2)**2 and
                (ref.road_id,ref.lane_id)==(raw['road_id'],raw['lane_id']) and
                math.cos(math.radians(ref.transform.rotation.yaw-float(raw['yaw_deg'])))>0.)
    while node not in indices:
        raw=nodes[node]
        if not aligned(raw): break
        if not points and math.cos(math.radians(actor.transform.rotation.yaw-raw['yaw_deg']))<=0.: break
        pose=_pose(_Vec(*map(float,raw['xyz'])),math.radians(raw['yaw_deg']),
                   math.radians(raw['pitch_deg']),math.radians(raw['roll_deg']))
        previous=(bool(nodes[raw['previous'][0]]['is_junction']) if raw['total_previous']==1 else None)
        points.append(NS(transform=pose,road_id=int(raw['road_id']),lane_id=int(raw['lane_id']),
                         is_junction=bool(raw['is_junction']),junction_id=int(raw['junction_id']),
                         waypoint_id=int(raw['waypoint_id']),next_count=int(raw['total_next']),
                         road_option=(int(raw['road_option']) if
                            'road_option' in (raw.dtype.names if isinstance(raw,np.void) else raw)
                            else 255),
                         geodesic_grid_id=(int(raw['geodesic_grid_id']) if
                            'geodesic_grid_id' in (raw.dtype.names if isinstance(raw,np.void) else raw)
                            else None),previous_is_junction=previous))
        indices.append(node)
        choices=raw['next'][:int(raw['total_next'])]
        if len(choices)>1: choices=[k for k in choices if aligned(nodes[k])]
        if len(choices)!=1: break
        node=int(choices[0])
    if len(points)<2: return None
    buffer=NS(cursor=0,get_location=actor.get_location,indices=indices,
              path=[w.transform.location for w in points],transform=actor.transform)
    track(buffer,points)
    return buffer


class Actor(Vehicle):
    def __init__(self,world,slot,wp,graph=None):
        super().__init__(world,slot,'vehicle.background',wp.transform)
        self.graph=graph
        self.lights=Lights(0)
        self.auto_lights=True
        self.teleport=None
        self.velocity_request=None
        self.track(wp)

    def track(self,wp):
        self.graph_start=wp if self.graph and wp.path else None
        self.graph_buffer=None
        future=wp.path[wp.index+1:] if wp.path else []
        self.plan([(p,None) for p in future])
        track(self,future)

    def control_path(self,tm):
        if getattr(self,'network',False) and tm.network:
            return tm.road_plan(self)
        if self.graph_start is not None:
            self.graph_buffer=_graph_buffer(self,self.graph_start)
            self.graph_start=None
        elif self.graph_buffer is not None:
            self.graph_buffer.transform=self.transform
            tm.advance_cursor(self.graph_buffer)
        buf=self.graph_buffer
        if buf is None or buf.cursor>=len(buf.path): return self
        # Require the full original LocalizationStage horizon before using
        # this graph. Near forks retain the original preselected BA path.
        speed=math.hypot(self.v.x,self.v.y,self.v.z)
        horizon=max(15.,speed*(4 if speed>60/3.6 else 2))
        if buf.path[buf.cursor].distance(buf.path[-1])<=horizon: return self
        return buf

    def set_transform(self,t):
        if getattr(self,'defer_transform',False):
            # Both the actor and CDP still see the just-published frame
            # until the next World.tick, including during a BA teleport.
            self.teleport=t
            self.retrack_after_teleport=True
            return
        super().set_transform(t)
        self.teleport=t
        self.track(self.world.get_waypoint(t.location))

    def set_target_velocity(self,v):
        self.velocity_request=v
        super().set_target_velocity(v)

    def enable_constant_velocity(self,v):
        self.constant_velocity=v

    def disable_constant_velocity(self):
        self.constant_velocity=None


class BackgroundTraffic:
    """Apply BA requests once on the *next* tick. IDs are 1-based stable slots."""
    def __init__(self,runtime,*,spawn=True,fleet=False,supported=None,route_timing=False,
                 blueprints=None,hybrid=False,initial_models=None,spawn_blocker=None,
                 defer_initial=False):
        self.runtime=runtime
        self.world=runtime.world
        self.board=Board()
        code,defaults=source()
        ns=dict(__name__=__name__,py_trees=NS(blackboard=NS(Blackboard=lambda:self.board)),
                carla=NS(VehicleLightState=Lights,Vector3D=_Vec),
                RoadOption=NS(CHANGELANELEFT=5,CHANGELANERIGHT=6),
                CarlaDataProvider=NS(get_velocity=lambda a:a.speed,get_location=lambda a:a.get_location()))
        exec(code,ns)
        self.get_lane_key=ns['get_lane_key']
        b=self.ba=ns['BackgroundBehavior']()
        b.__dict__.update(defaults)
        self.actors={}
        self.unregister_events=[]
        self.spawn_blocker=spawn_blocker
        self.destroy_actor=None
        self.gaps=set()
        self.fleet=fleet
        self.route_timing=route_timing
        if route_timing:
            self._drive_box(runtime.ego)
        self.road_graph=None
        self.blueprints=blueprints
        self.initial_models=dict(initial_models or {})
        self.assigned={}
        library=None
        if blueprints or hybrid:
            from .physx import FLEET_LIBRARY
            library=fleet_library(FLEET_LIBRARY.with_name('lite_tm.dll'))
        if fleet and spawn:
            from .b2d_map_assets import load_route_assets
            town=load_route_assets(runtime.route_id).town
            self.road_graph=_town01_graph(town)
            if self.road_graph is None: self.gaps.add(town.lower()+'_tm_graph_not_prepared')
        self.supported=supported
        self.tm=TrafficManager(self.gaps,enabled=spawn,fleet=fleet,library=library)
        if self.tm.handle and blueprints and self.road_graph:
            self.tm._set_grid(self.road_graph)
        if hybrid:
            from .b2d_hybrid import Hybrid
            self.tm.hybrid=Hybrid()
        self.lost_support=[]
        self.support_history={}
        self.support_losses=[]
        self.desired_kmh={}
        self.speed_limits=None
        self.consumed=set()
        self.requests=[]
        self.enabled=spawn
        b.debug=False
        b._tm_port=0
        b._ego_actor=runtime.ego
        b._road_dict={}
        b._fake_junction_ids=set()
        b._opposite_actors=[]
        b._opposite_sources=[]
        b._active_junctions=[]
        b._junctions=[]
        b._scenario_stopped_actors=[]
        b._scenario_stopped_back_actors=[]
        b._actors_speed_perc={}
        b._scenario_junction_entry_distance=b._road_spawn_dist
        b._map=self.world
        b._tm=NS(update_vehicle_lights=lambda actor,value:setattr(actor,'auto_lights',value),
                 auto_lane_change=lambda actor,value:setattr(actor,'lane_change',value),
                 vehicle_lane_offset=lambda actor,value:setattr(actor,'lane_offset',value),
                 distance_to_leading_vehicle=lambda actor,value:setattr(actor,'lead_distance',value),
                 set_desired_speed=lambda actor,value:self.desired_kmh.update({actor.id:float(value)}))
        b._spawn_actor=self._spawn
        b._spawn_actors=lambda wps:self._spawn_batch(wps,self._spawn)
        b._destroy_actor=self._remove
        b._route=self.world.paths[0][1]
        b._route_index=0
        b._ego_wp=b._route[0]
        b._ego_key=self.get_lane_key(b._ego_wp)
        b._get_road_radius()
        self._defer_initial=defer_initial
        self._start_lanes=None
        self.sources=BackgroundSources(self,runtime.route_id) if spawn else None
        self._carla_road=None
        if self.route_timing and spawn:
            self._upstream_move=b._move_actors_forward
            b._move_actors_forward=self._move_actors_forward
            self._upstream_road=b._update_road_actors
            b._update_road_actors=self._update_road_actors
        if self.tm.handle:
            self.gaps.discard('background_path_following_without_traffic_manager')
            if fleet:
                b._tm.ignore_lights_percentage=lambda a,v:setattr(a,'ignore_lights',v)
                b._tm.ignore_signs_percentage=lambda a,v:setattr(a,'ignore_signs',v)
                if not self.blueprints: self.gaps.add('background_mkz_2020_only')
            else:
                self.gaps.add('background_tm_collision_only_kinematic_path_following')
        if spawn and not getattr(self.sources,'has_road',False) and not b._is_junction(b._ego_wp):
            self.initial_roads([b._ego_wp])

    def _update_road_actors(self):
        # BackgroundBehavior queries each actor's current position. TM's
        # first look-ahead node can already be on the next road or lane.
        b=self.ba
        road=getattr(self.world,"agent_map",None)
        if road is None or not b._road_dict:
            return self._upstream_road()
        saved=b._map
        try:
            b._map=road
            return self._upstream_road()
        finally:
            b._map=saved

    def _move_actors_forward(self,actors,space):
        # The BA script asks Map.get_waypoint(cached_location).next(space).
        # A TM buffer points ahead of the car. Its first node cannot serve
        # as the origin of this continuous-distance road query.
        if not actors:
            return self._upstream_move(actors,space)
        if self._carla_road is None:
            from .road_sdk import available,road_map
            if not available():
                self.gaps.add('ba_move_without_native_map')
                return self._upstream_move(actors,space)
            self._carla_road=road_map(self.world.town)
        saved=self.ba._map
        try:
            self.ba._map=self._carla_road
            return self._upstream_move(actors,space)
        finally:
            self.ba._map=saved

    def initial_roads(self,lanes):
        if self._defer_initial:
            self._start_lanes=lanes
        else:
            self.ba._initialise_road_behavior(lanes)

    def start_after_reset(self):
        # BackgroundActivity starts after creation of the hero and scenario
        # actors. During reset the previous episode may still occupy PxScene.
        self._defer_initial=False
        lanes,self._start_lanes=self._start_lanes,None
        if lanes is not None:self.ba._initialise_road_behavior(lanes)

    @staticmethod
    def _drive_box(actor):
        # ALSM::UpdateRegisteredActors takes dimensions from GetBoundingBox,
        # independently of the PhysX chassis shape and its collision margin.
        from .b2d_speed_limits import _ego_box
        offset,extent=_ego_box()
        actor.size=tuple(map(float,extent[:2]))
        actor.bounding_box=NS(location=_Vec(*map(float,offset)),extent=_Vec(*map(float,extent)))

    def _spawn_batch(self,wps,spawn):
        if self.blueprints: self.blueprints.begin_batch()
        return [actor for wp in wps if (actor:=spawn(wp,batch=True)) is not None]

    def _choose(self,*,batch=False,source=False):
        if self.blueprints: return self.blueprints.choose(batch=batch,source=source)
        return 'vehicle.lincoln.mkz_2020' if self.fleet else 'vehicle.background'

    @staticmethod
    def _model_box(actor):
        from .fleet_models import catalog
        box=catalog()['models'][actor.type_id]['bounding_box']
        actor.size=tuple(box['extent'][:2])
        actor.bounding_box=NS(location=_Vec(*box['location']),extent=_Vec(*box['extent']))

    def create_flow(self,key,model,pose,kw):
        # ActorFlow supplies its own filter. CDP must select a blueprint (and
        # colour) before try_spawn_actor, even if that request is rejected.
        if (model!='vehicle.*' or kw.get('rolename')!='scenario' or kw.get('tick') is not False
                or kw.get('attribute_filter')!=self.blueprints.evidence['batch_filter']):
            return None
        actor=Actor(self.world,(1<<20)+key,NS(transform=pose,path=[]),self.road_graph)
        actor.network=self.tm.network and hasattr(self.tm.dll,'tm_upload_path')
        actor.type_id=self.blueprints.choose(source=True)
        self._model_box(actor)
        actor.scenario_id=key
        actor.flow_spawn=True
        actor.constant_velocity=None
        actor.observed=False
        actor.lane_offset=0.
        actor.lead_distance=2.
        actor.desired_kmh=0.
        return actor

    def _spawn_blocked(self,actor):
        # A waypoint is the unlifted BA pose in metres. The native query adds
        # BA's vertical shift and, for single requests, CDP's own offset.
        # Do not mutate this pose, which is also used for the actual Fleet spawn.
        if self.spawn_blocker is not None:
            pending=tuple(a for a in self.actors.values() if a.is_alive and not a.observed)
            cdp=tuple(a for a in getattr(self.world,'drives',{}).values()
                      if a.is_alive and not a.observed and getattr(a,'flow_spawn',False))
            blocker=self.spawn_blocker(actor,pending,self.ba._spawn_vertical_shift,
                                       **({'pending_cdp':cdp} if cdp else {}))
            if blocker is not None:
                return blocker!=0
            self.gaps.add('background_spawn_geometry_unavailable')
        # Compatibility for kinematic sources and models without native data.
        p=actor.get_location()
        return any(other.is_alive and p.distance(other.get_location())<4.8
                   for other in (*self.actors.values(),*self.world.actors.values()))

    def _spawn(self,wp,*,batch=False,model=None,source_check=False):
        actor=Actor(self.world,len(self.actors)+1,wp,self.road_graph)
        actor.defer_transform=self.route_timing
        actor.type_id=model or self._choose(batch=batch)
        if actor.id in self.initial_models:
            actor.type_id=self.initial_models[actor.id]
        if self.blueprints:
            self._model_box(actor)
        elif self.route_timing:
            self._drive_box(actor)
        actor.batch_spawn=batch
        actor.network=self.tm.network and self.blueprints is not None
        actor.observed=False
        if (source_check or self.spawn_blocker is not None) and self._spawn_blocked(actor):
            return None
        if actor.id in self.initial_models:
            self.assigned[actor.id]=self.initial_models.pop(actor.id)
        self.actors[actor.id]=actor
        return actor

    def _remove(self,actor):
        b=self.ba
        if actor.is_alive and getattr(actor,'observed',False) and getattr(self,'destroy_actor',None):
            self.destroy_actor(actor)
        if getattr(self,'sources',None):
            self.sources.forget(actor)
        actor.is_alive=False
        for group in [b._scenario_stopped_actors,b._scenario_stopped_back_actors,b._opposite_actors,
                      *(s.actors for s in b._road_dict.values())]:
            if actor in group:
                group.remove(actor)
        b._actors_speed_perc.pop(actor,None)
        self.desired_kmh.pop(actor.id,None)

    def queue(self,commands):
        for key,value in commands.items():
            if key.startswith('BA_') and value is not None:
                self.board[key]=value

    def _poses(self,states):
        from .decision_accel import pack
        if (pack is not None and isinstance(states,np.ndarray) and states.dtype==np.float32
                and states.ndim==2 and states.shape[1] in (25,26) and states.flags.c_contiguous
                and np.isfinite(states).all()):
            from .b2d_native import _Transform
            yield from pack.read_poses(states,self.world,self.actors,_Vec,_Transform,NS)
            return
        for index,row in enumerate(states):
            ident=int(row[0])
            a=self.world.drives[ident] if ident in self.world.drives else self.actors[ident]
            if not a.is_alive:
                continue
            a.observed=True
            a._has_body_velocity=True
            a.transform=_pose(_location(row[1:4]),float(row[4]),math.radians(row[23]),math.radians(row[24]))
            if len(row)==26:
                a.transform.rotation.yaw=float(row[25])
            if getattr(a,'retrack_after_teleport',False):
                a.track(self.world.get_waypoint(a.get_location()))
                a.retrack_after_teleport=False
            a.v=_Vec(float(row[5]),float(row[6]),float(row[21]))
            a.speed=float(np.hypot(*row[5:7]))
            yield ident,a,index

    def synchronize(self,states):
        """Read the previous solver frame before the upstream source and TM stages."""
        for ident,a,index in self._poses(states):
            row=states[index]
            if getattr(a,'parked',False) or getattr(a,'drive_agent',False): continue
            if self.speed_limits and (ident not in self.world.drives or getattr(a,'parking_traffic',False)):
                if not hasattr(a,'speed_controller'):
                    a.speed_controller=self.speed_limits.for_actor(a)
                r=a.transform.rotation
                a.limit_kmh=a.speed_controller.update(row[1:5],pitch=r.pitch,roll=r.roll)
            if getattr(a,'parking_traffic',False): continue
            self.tm.advance_cursor(a)
            if ident in self.world.drives:
                # ActorFlow itself owns the sink, its sensor and retirement.
                if a.path and a.cursor<len(a.path) and row[3]<a.path[a.cursor].z-3 and not row[10:14].any():
                    self.gaps.add('scenario_lost_support')
                continue
            if row[10:14].any():
                self.support_history[a.id]=row[1:4].tolist()
            if a.network and hasattr(a,'network_front'):
                target=self.road_graph[0][a.network_front]['xyz']
                if row[3]<target[2]-3. and not row[10:14].any():
                    self.lost_support.append(a.id)
                    self.support_losses.append(dict(id=a.id,xyz=row[1:4].tolist(),
                        last_supported=self.support_history.get(a.id),path=target.tolist()))
                    self.gaps.add('background_lost_support')
                    self._remove(a)
                continue
            if a.path and a.cursor>=len(a.path) and not a.network:
                self._remove(a)
            elif a.path and a.cursor<len(a.path) and row[3]<a.path[a.cursor].z-3. and not row[10:14].any():
                self.lost_support.append(a.id)
                target=a.path[a.cursor]
                self.support_losses.append(dict(id=a.id,xyz=row[1:4].tolist(),
                    last_supported=self.support_history.get(a.id),path=[target.x,target.y,target.z]))
                self.gaps.add('background_lost_support')
                self._remove(a)

    def _tick_tm(self,xyz,ego_yaw,ego_velocity,signals,landmarks,elapsed):
        b=self.ba
        previous_limits=self.desired_kmh.copy() if self.route_timing else self.desired_kmh
        # TM runs on a world snapshot. A newly spawned actor has no state in
        # that snapshot, so it cannot advance its PID until the next tick.
        visible=({k:a for k,a in self.actors.items() if a.observed}
                 if self.route_timing else self.actors)
        # The previous BA update may have unregistered a narrowing-lane
        # vehicle. Keep the actor and its sticky control, with no new PID or
        # hybrid teleport. It still occupies the original ALSM grids.
        detached=[]
        if self.route_timing and self.fleet:
            for k,a in tuple(visible.items()):
                if a.is_alive and not getattr(a,"autopilot",True):
                    del visible[k]
                    detached.append(a)
                    if not hasattr(a,"detached_control"):
                        a.detached_control=self.tm.controls.get(k,(0.,0.,0.))
                        mode=getattr(a,"hybrid_decision",None)
                        a.detached_off=bool(mode is not None and not mode.enabled)
                        a.hybrid_decision=a.hybrid_target=None
                        p=a.get_location()
                        self.unregister_events.append(dict(id=k,xyz=(p.x,p.y,p.z),elapsed=elapsed,
                            control=a.detached_control,physics=not a.detached_off))
                elif hasattr(a,"detached_control"):
                    del a.detached_control
                    a.detached_off=False
        if self.speed_limits:
            for k,a in visible.items():
                if a.is_alive: previous_limits.setdefault(k,a.limit_kmh)
        for k,a in self.world.drives.items():
            if a.is_alive and a.observed and not getattr(a,'parked',False):
                # The original navigation agent owns this vehicle's PID and
                # velocity command. It is not a TM-controlled hybrid actor.
                if getattr(a,'drive_agent',False): continue
                if getattr(a,'parking_traffic',False) and not getattr(a,'autopilot',False): continue
                visible[k]=a
                previous_limits[k]=a.limit_kmh if getattr(a,'parking_traffic',False) else a.desired_kmh
        if self.tm.hybrid is not None:
            poses={}
            for k,a in visible.items():
                if not a.is_alive: continue
                p,r=a.get_location(),a.transform.rotation
                poses[k]=(p.x,p.y,p.z,math.radians(r.yaw),r.pitch,r.roll,a.v.x,a.v.y,a.v.z)
            for k,d in self.tm.hybrid.observe(xyz,poses).items():
                a=visible[k]
                a.hybrid_decision=d
                a.hybrid_target=None
                a.v=_Vec(*d.velocity)
        result=self.tm.update(visible,self.world,previous_limits,b._vehicle_leading_distance,
                                 ego_yaw=ego_yaw,ego_velocity=ego_velocity,
                                 lane_offset=b._vehicle_offset if self.fleet else 0.,
                                 signals=signals,landmarks=landmarks,elapsed=elapsed,
                                 **({"detached":detached} if detached else {}))
        for a in detached:
            self.tm.controls[a.id]=a.detached_control
        return result

    def advance(self,dt,xyz,speed,limit_mps,*,ego_yaw=None,ego_velocity=None,
                signals=None,landmarks=None,elapsed=None,after_tm=None):
        b=self.ba
        b._ego_actor.speed=float(speed)
        b._ego_actor._has_body_velocity=ego_velocity is not None
        if ego_velocity is not None:
            b._ego_actor.v=_Vec(*map(float,ego_velocity))
        else:
            b._ego_actor.v=_Vec(float(speed),0.,0.)
        b._ego_actor.transform.location=_location(xyz)
        b._ego_target_speed=max(.1,float(limit_mps)*3.6)
        if self.route_timing and getattr(self.sources,'has_road',False):
            self.world.limit=b._ego_target_speed
            b._update_ego_data()
        else:
            b._ego_wp=self.world.get_waypoint(_location(xyz))
            b._ego_key=self.get_lane_key(b._ego_wp)
            q=self.world.paths[0][0]-np.asarray(xyz)
            b._route_index=int(np.argmin(np.einsum('ij,ij->i',q,q)))
        # Simulator::SynchronizeFrame -> TrafficManager::Tick is part of
        # World.tick(). BA runs afterwards. A teleport or removal requested
        # by BA must not enter this snapshot's localization or ALSM stage.
        if self.route_timing:
            decisions=self._tick_tm(xyz,ego_yaw,ego_velocity,signals,landmarks,elapsed)
            # LibCarla Simulator::SynchronizeFrame waits for TM's batch.
            # The client can read live lamps here, before BA writes its own.
            if after_tm is not None:
                after_tm()
        if self.sources:
            self.sources.prepare()
        pending={k:v for k,v in self.board.items() if v is not None}
        for key,value in pending.items():
            self.requests.append(key)
            if (key=='BA_HandleJunctionScenario' and any(value[:1]+value[2:])
                    and not any(j.entry_sources or j.entry_wps for j in b._active_junctions+b._junctions)):
                self.gaps.add('junction_sources_unavailable')
            if key in ('BA_ChangeOppositeBehavior','BA_LeaveCrossingSpace') and not b._opposite_sources:
                self.gaps.add('opposite_background_sources_unavailable')
            if key=='BA_LeaveSpaceInFront' and isinstance(value,(list,tuple)) and len(value)==1:
                self.board[key]=value[0]
            if key=='BA_RemoveRoadLane' and self.get_lane_key(value) not in b._road_dict:
                self.gaps.add('removed_lane_not_in_active_road_sources')
            if key=='BA_ReAddRoadLane' and not self.enabled:
                self.gaps.add('background_spawn_disabled')
                self.board[key]=None
        b._update_parameters()
        if self.sources:
            self.sources.update()
        for k in pending:
            if self.board.get(k) is None:
                self.consumed.add(k)
            else:
                self.gaps.add('unhandled_'+k)
        if not self.sources or not self.sources.handoff:
            b._update_road_actors()
        b._set_actors_speed()
        if not self.route_timing:
            decisions=self._tick_tm(xyz,ego_yaw,ego_velocity,signals,landmarks,elapsed)
        rows={}
        for number,a in self.actors.items():
            if not a.is_alive:
                continue
            if self.route_timing and not a.observed:
                self.tm.controls[number]=(0.,0.,0.)
            if number in decisions:
                a.target=decisions[number][0]
            else:
                a.target=self.desired_kmh.get(number,0.)/3.6
            if dt>0 and not self.fleet:
                a.advance(dt)
            if a.path and a.cursor>=len(a.path) and not a.network:
                self._remove(a)
                continue
            row=np.zeros(10,np.float32)
            a.write(row)
            rows[number]=row
        return rows
