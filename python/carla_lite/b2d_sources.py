"""Offline opposing and junction traffic. Source positions come from BackgroundBehavior on LibCarla."""
import ast
from collections import OrderedDict
from functools import lru_cache
import gzip
import hashlib
import json
import sys
from threading import Lock
from types import MappingProxyType, MethodType, SimpleNamespace as NS

import numpy as np
from .b2d_native import SOURCE_ROOT
from .b2d_behavior_host import Waypoint
from .b2d_behavior import ROOT

SOURCES=ROOT/'data/b2d-map-assets/sources'
PATH=SOURCE_ROOT/'scenarios/background_activity.py'
SHA='c21cb9381323fd0ce26ad7afd4b7ea67e0e06d570ad68db63c91a00b8ec2adf6'
METHODS={'_search_for_next_junction','_add_actor_dict_element','_update_junction_sources',
         '_update_opposite_sources','_update_opposite_actors','_remove_actor_info',
         '_update_junction_actors','_add_incoming_actors','_initialise_road_checker',
         '_monitor_topology_changes','_move_road_sources','_update_road_sources',
         '_monitor_incoming_junctions','_switch_to_junction_mode','_initialise_junction_sources',
         '_initialise_junction_exits','_initialise_connecting_lanes','_monitor_ego_junction_exit',
         '_end_junction_behavior'}


def _freeze(value, size):
    """Freeze one decoded document, accounting conservatively for shared scalar objects."""
    if type(value) is list:
        value=tuple(_freeze(x,size) for x in value)
    elif type(value) is dict:
        size[0]+=sys.getsizeof(value)+sum(map(sys.getsizeof,value))
        for k,v in value.items():
            value[k]=_freeze(v,size)
        value=MappingProxyType(value)
    size[0]+=sys.getsizeof(value)
    return value


class _SourceCache:
    """Per-process LRU for immutable BA exports, bounded independently of live hosts.

    Key by exact compressed bytes, so replacing a file without changing its length
    or timestamp still invalidates it. No world, waypoint or RNG enters this cache.
    """
    def __init__(self, entries=12, budget=16*1024**2):
        self.entries=entries
        self.budget=budget
        self.retained=0
        self.items=OrderedDict()
        self.lock=Lock()

    def read(self, raw):
        with self.lock:
            if raw in self.items:
                self.items.move_to_end(raw)
                return self.items[raw][0]
            size=[sys.getsizeof(raw)]
            doc=_freeze(json.loads(gzip.decompress(raw)),size)
            cost=size[0]
            if cost<=self.budget and self.entries:
                while len(self.items)>=self.entries or self.retained+cost>self.budget:
                    _,(_,old)=self.items.popitem(last=False)
                    self.retained-=old
                self.items[raw]=(doc,cost)
                self.retained+=cost
            return doc


_archives=_SourceCache()


@lru_cache(1)
def _definitions():
    raw=PATH.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SHA: raise RuntimeError('BackgroundBehavior revision mismatch')
    tree=ast.parse(raw,str(PATH))
    behavior=next(n for n in tree.body if getattr(n,'name','')=='BackgroundBehavior')
    tree.body=[n for n in tree.body if getattr(n,'name','') in {'get_lane_key','get_lane_key_from_ids','get_road_key','Source','Junction'}
               or isinstance(n,ast.Assign) and getattr(n.targets[0],'id','').startswith(('JUNCTION_','EGO_'))]
    functions=[n for n in behavior.body if getattr(n,'name','') in METHODS]
    # The pinned _end_junction_behavior loops over entry_sources but calls
    # .actors on the list instead of the matched entry_source at line 921.
    for fn in functions:
        if fn.name=='_end_junction_behavior':
            for attr in ast.walk(fn):
                if isinstance(attr,ast.Attribute) and attr.attr=='actors' and getattr(attr.value,'id',None)=='entry_sources':
                    attr.value.id='entry_source'
    if len(functions)!=len(METHODS): raise RuntimeError('Missing BackgroundBehavior methods')
    tree.body.extend(functions)
    ns=dict(OrderedDict=OrderedDict,carla=NS(LaneType=NS(Driving='Driving')),
            get_same_dir_lanes=lambda w:list(w.same),CarlaDataProvider=NS(get_location=lambda actor:actor.get_location(),
                                                        get_velocity=lambda actor:actor.speed))
    exec(compile(tree,str(PATH),'exec'),ns)
    return ns


class CommandWaypoint(Waypoint):
    """Exact consecutive next(1) samples used by BackgroundBehavior requests."""
    def next(self,distance):
        if distance!=1: raise ValueError('Unsupported command waypoint query')
        return self.path[self.index+1:self.index+2]

    def get_left_lane(self):
        return self.left


class RoadWaypoint(Waypoint):
    """Longitudinal paths contain consecutive one-metre LibCarla queries."""
    same=()
    order=0

    def next(self,distance):
        j=self.index+round(distance)
        return [self.path[j]] if 0<=j<len(self.path) else []

    def get_left_lane(self):
        return self.same[self.order-1] if self.order>0 else None

    def get_right_lane(self):
        return self.same[self.order+1] if self.order+1<len(self.same) else None


class EntryWaypoint(Waypoint):
    """One exact previous(5) query in the stock entry-source walk."""
    prev=None

    def previous(self,distance):
        if hasattr(self,'reuse') and distance==self.reuse_distance:
            return self.reuse
        if distance==5:
            return [self.prev] if self.prev else []
        return super().previous(distance)


class BackgroundSources:
    """Companion for BackgroundTraffic. Uses the same stable slot IDs and BA blackboard.

    Run prepare() after computing the current route index. Call update() after
    BA command consumption and before _set_actors_speed(). Route all deleted
    actors through forget(actor) to avoid stale Source and Junction references.
    """
    def __init__(self, traffic, route_id):
        self.traffic, self.ba, self.world=traffic,traffic.ba,traffic.world
        self.available=False
        self.handoff=False
        self.has_road=False
        self.last_index=0
        self.road_paths={}
        self.owners={}
        self.unsupported=set()
        self.paths={}
        self.opposite={}
        self.lookup={}
        self.stats=dict(opposite_spawned=0,junction_spawned=0,junctions_entered=0,
                        retired=0,blocked_spawn=0,road_spawned=0,road_remapped=0)
        self.gaps=traffic.gaps
        self.route_id=str(int(route_id))
        file=SOURCES/(self.route_id+'.json.gz')
        if not file.exists():
            self.gaps.add('source_cache_unavailable')
            return
        base=file.read_bytes()
        # Only the top-level merge varies by host. Nested geometry stays read-only.
        data=dict(_archives.read(base))
        if 'error' in data:
            self.gaps.add('source_cache_export_error')
            return
        if data['digest']!=SHA or data['schema']!=1 or data['route_id']!=self.route_id:
            raise ValueError('Source cache revision mismatch')
        supplement=SOURCES.parent/'junction_handoff'/file.name
        if traffic.route_timing and traffic.blueprints and supplement.is_file():
            source=supplement.read_bytes()
            actual=_archives.read(source)
            if (actual['route_id']!=self.route_id or actual['digest']!=SHA or
                actual['base_sha256']!=hashlib.sha256(base).hexdigest()):
                raise ValueError('Different junction handoff base')
            data.update(actual)
            self.handoff=True
            # RouteScenario raises the first route transform before BA calls
            # Map.get_waypoint. CDP's extra actor offset does not change it.
            start=SOURCES.parent/'road_starts'/file.name
            if start.is_file():
                record=_archives.read(start.read_bytes())
                if (record['schema']!=1 or record['route_id']!=self.route_id or
                    record['digest']!=SHA or record['base_sha256']!=actual['base_sha256'] or
                    record['town']!=actual['town'] or record['xodr_sha256']!=actual['xodr_sha256'] or
                    record['handoff_sha256']!=hashlib.sha256(source).hexdigest() or
                    record['route_sha256']!=hashlib.sha256(
                        (SOURCES.parent/'routes'/(self.route_id+'.npz')).read_bytes()).hexdigest() or
                    record['changed']!=('road' in record)):
                    raise ValueError('Invalid CDP road start '+self.route_id)
                if record['changed']:data['road']=record['road']
                data['initialise_road']=record['initialise_road']
                self.stats['road_start_changed']=int(record['changed'])
            else:
                self.gaps.add('background_initial_lanes_not_reprojected')
        b=self.ba
        if len(data['opposite'])!=len(b._route):
            raise ValueError('Incompatible background route sample count')
        self.available=True
        self.data=data
        self.gaps.update(data['gaps'])
        self.ns=ns=_definitions()
        self.key=ns['get_lane_key']
        for name in METHODS:
            setattr(b,name,MethodType(ns[name],b))
        b._all_actors=[]
        b._accum_dist=self.world.arc[id(b._route)]
        if self.handoff:
            b._accum_dist=list(data['accum_dist'])
            b._rng=traffic.blueprints.rng
            b._ego_state=ns['EGO_ROAD']
            b._initialise_opposite_sources=self._prepare_opposite
        b._fake_junction_ids=set(data['fake'])
        b._spawn_source_actor=self._spawn
        b._tm.ignore_lights_percentage=lambda actor,value:None
        b._tm.ignore_signs_percentage=lambda actor,value:None
        b._map=NS(get_waypoint=self.get_waypoint)
        b._junctions=[self._junction(j) for j in data['junctions']]
        self.has_junction=bool(b._junctions)
        self.has_opposite=any(data['opposite'])
        self.rng=np.random.RandomState(int(traffic.runtime.world.rng.get_state()[1][0]))
        if (self.has_junction or self.has_opposite) and not traffic.fleet:
            self.gaps.add('background_path_following_without_traffic_manager')
        if self.has_junction and not self.handoff:
            self.gaps.add('background_junction_road_handoff_partial')
        if 'road' in data and traffic.enabled:
            self._initialise_roads(data['road'])
            if self.handoff:
                self._prepare_opposite()
        elif traffic.enabled:
            self.gaps.add('same_direction_road_graph_unavailable')

    def _road_path(self,index):
        if index not in self.road_paths:
            path=[]
            path.extend(RoadWaypoint(row,self.world,path,i)
                        for i,row in enumerate(self.data['road']['paths'][index]))
            self.road_paths[index]=path
        return self.road_paths[index]

    def _initialise_roads(self,graph):
        b=self.ba
        if len(graph['sections'])!=len(b._route): raise ValueError('Road cache count mismatch')
        self.has_road=True
        # Older hosts preloaded the centre lane. Clear only their temporary
        # road sources before the first tick, never live scenario actors.
        for src in list(b._road_dict.values()):
            for actor in list(src.actors): self.traffic._remove(actor)
        b._road_dict.clear()
        b._route=[]
        for ego,refs in graph['sections']:
            lanes=[RoadWaypoint(row,self.world,self._road_path(path),pos) for row,path,pos in refs]
            for i,w in enumerate(lanes): w.order,w.same=i,lanes
            b._route.append(lanes[ego])
        b._route_length=len(b._route)
        b._ego_wp=b._route[0]
        b._ego_key=self.key(b._ego_wp)
        b._spawn_actor=self._spawn_road
        b._spawn_actors=lambda wps:self.traffic._spawn_batch(wps,self._spawn_road)
        b._tm.set_path=self._merge
        with np.load(SOURCES.parent/'routes'/(self.route_id+'.npz'),allow_pickle=False) as route:
            b._route_options=route['raw_command']
        b._initialise_road_checker()
        if self.data.get('initialise_road') or not b._is_junction(b._ego_wp):
            self.traffic.initial_roads(b._ego_wp.same)
        if not self.traffic.tm.network: self.gaps.add('same_direction_paths_1m_stop_at_branch')

    def _merge(self,actor,points):
        tm=self.traffic.tm
        if tm.network and hasattr(tm.dll,'tm_upload_path'):
            actor.tm_import_path=[(p.x,p.y,p.z) for p in points]
            return
        pos=points[0]
        for w in self.ba._route[self.ba._road_checker_index].same:
            if w.transform.location.distance(pos)<.01:
                actor.track(w)
                actor.network=False  # explicit SetPath overrides the TM's random continuation
                self.owners[actor]=('road',w)
                return
        self.gaps.add('road_merge_target_unresolved')

    def _spawn_road(self,wp,*,batch=False,source=False):
        model=self.traffic._choose(batch=batch,source=source)
        if not wp.path or wp.index>=len(wp.path)-1: return None
        if not self._supported(wp,model): return None
        actor=self.traffic._spawn(wp,batch=batch,model=model,source_check=True)
        if actor is None:
            self.stats['blocked_spawn']+=1
            return None
        if self.handoff:
            self.ba._initialise_actor(actor)
        self.owners[actor]=('road',wp)
        self.stats['road_spawned']+=1
        return actor

    def _prepare_roads(self,exited):
        b=self.ba
        # Preserve the original forward-only route progress through self crossings.
        i=b._route_index=max(self.last_index,b._route_index)
        b._ego_wp=b._route[i]
        b._ego_key=self.key(b._ego_wp)
        if exited:
            for src in list(b._road_dict.values()):
                for a in list(src.actors): self.traffic._remove(a)
            b._road_dict.clear()
            b._initialise_road_checker()
            if not b._is_junction(b._ego_wp):
                b._initialise_road_behavior(b._ego_wp.same)
        for j in range(self.last_index+1,i+1):
            mapping=self.data['road']['changes'].get(str(j),{})
            if mapping and not exited:
                remapped={}
                for old,new in mapping.items():
                    if old in b._road_dict and new not in b._road_dict:
                        remapped[new]=b._road_dict.pop(old)
                        self.stats['road_remapped']+=1
                b._road_dict.update(remapped)
            if b._scenario_removed_lane and not self.traffic.route_timing:
                a,c=b._route[j-1:j+1]
                if a.transform.location.distance(c.transform.location)>2.5:
                    opts=b._route_options[j-1:j+1]
                    if 5 in opts: b._scenario_remove_lane_offset+=1
                    elif 6 in opts: b._scenario_remove_lane_offset-=1
        if not self.handoff and not b._active_junctions and not b._is_junction(b._ego_wp):
            b._monitor_topology_changes(self.last_index)
            b._move_road_sources(self.last_index)
        self.last_index=i

    def path(self,index):
        if index not in self.paths:
            values=self.data['paths'][index]
            xyz=np.asarray(values)[:,:3].copy()
            p=[]
            p.extend(Waypoint(row,self.world,p,i) for i,row in enumerate(values))
            self.world.arc[id(p)]=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
            self.paths[index]=p
        return self.paths[index]

    def _junction(self,info):
        ids=[NS(id=k) for k in info['ids']]
        junction=self.ns['Junction'](ids[0],info['id'],info['route_entry_index'],info['route_exit_index'])
        junction.junctions=ids
        for k,v in info.items():
            if k.endswith('_keys'): setattr(junction,k,list(v))
        if self.handoff:
            for key,rows in info['exit_paths'].items():
                path=[]
                path.extend(RoadWaypoint(row,self.world,path,i) for i,row in enumerate(rows))
                junction.exit_wps.append(path[0])
                junction.exit_dict[key]=dict(actors=[],max_distance=0,max_actors=0,ref_wp=path[0])
            branches={self.key(Waypoint(e['entry'],self.world)):dict(e['branches']) for e in info['entries']}
            for i,rows in enumerate(info['previous5']):
                line=[EntryWaypoint(row,self.world) for row in rows]
                if 'previous_reuse' in info:
                    for w,previous in zip(line,info['previous_reuse'][i],strict=True):
                        w.reuse_distance=self.ba._reuse_dist
                        w.reuse=[Waypoint(r,self.world) for r in previous]
                else:
                    self.gaps.add('junction_previous_lane_not_exported')
                for u,v in zip(line,line[1:]): u.prev=v
                entry=line[0]
                entry.branches=branches.get(self.key(entry),{})
                entry.junction=junction
                junction.entry_wps.append(entry)
            return junction
        for key,(wp,distance,capacity) in info['exits'].items():
            p=Waypoint(wp,self.world)
            junction.exit_wps.append(p)
            junction.exit_dict[key]=dict(actors=[],max_distance=distance,max_actors=capacity,ref_wp=p)
        for entry in info['entries']:
            p=Waypoint(entry['entry'],self.world)
            junction.entry_wps.append(p)
            paths=dict(entry['branches'])
            src=self.ns['Source'](self.path(next(iter(paths.values())))[0],[],p,entry['active'])
            src.branches=paths
            src.junction=junction
            junction.entry_sources.append(src)
        return junction

    def get_waypoint(self,location,*args,**kw):
        wp=self.lookup.get(id(location))
        return wp if wp is not None else self.world.get_waypoint(location,*args,**kw)

    def _supported(self,wp,model):
        check=self.traffic.supported
        if check is None: return True
        if self.traffic.blueprints:
            model=self.traffic.initial_models.get(len(self.traffic.actors)+1,model)
        if (check(wp,model) if self.traffic.blueprints else check(wp)):
            return True
        self.stats['no_static_support']=self.stats.get('no_static_support',0)+1
        p=wp.transform.location
        self.unsupported.add((p.x,p.y,p.z))
        self.gaps.add('background_spawn_outside_cooked_support')
        return False

    def _spawn(self,source,ego_dist=20):
        b=self.ba
        wp=source.wp
        mode='opposite'
        entry=getattr(source,'entry_lane_wp',None)
        if isinstance(entry,EntryWaypoint):
            source.branches=entry.branches
            source.junction=entry.junction
        if hasattr(source,'branches'):
            keys=[k for k in source.branches if k not in source.junction.inactive_exit_keys]
            if not self.traffic.tm.network:
                if not keys: return None
                wp=self.path(source.branches[keys[self.rng.randint(len(keys))]])[0]
            mode='junction'
        pos=wp.transform.location
        if pos.distance(b._ego_actor.get_location())<ego_dist: return None
        if isinstance(wp,RoadWaypoint): return self._spawn_road(wp,source=True)
        model=self.traffic._choose(source=True)
        if not self._supported(wp,model): return None
        actor=self.traffic._spawn(wp,model=model,source_check=True)
        if actor is None:
            self.stats['blocked_spawn']+=1
            return None
        if self.handoff:
            b._initialise_actor(actor)
        else:
            b._all_actors.append(actor)
            b._actors_speed_perc[actor]=100
        self.owners[actor]=(mode,wp)
        self.stats[mode+'_spawned']+=1
        return actor

    def forget(self,actor):
        if actor in self.owners:
            self.owners.pop(actor)
            self.ba._remove_actor_info(actor)
            self.stats['retired']+=1

    def _prepare_opposite(self):
        b=self.ba
        current={}
        for uid,index,offset in self.data['opposite'][b._route_index]:
            wp=self.path(index)[offset]
            src=self.opposite.get(uid)
            if src is None: src=self.ns['Source'](wp,[],active=b._active_opposite_sources)
            src.wp=wp
            current[uid]=src
        self.opposite=current
        b._opposite_sources=list(current.values())

    def _resolve(self,p,keys=None):
        ident=f'{p.road_id}*{p.lane_id}@{p.s:.4f}'
        data=self.data.get('commands',{}).get(ident)
        if not data:
            self.gaps.add('background_command_waypoint_not_exported')
            return p
        trace=[]
        trace.extend(CommandWaypoint(w,self.world,trace,i) for i,w in enumerate(data['path']))
        trace[0].left=Waypoint(data['left'],self.world) if data['left'] else None
        if keys is not None and not any(self.key(w) in keys and not self.ba._is_junction(w) for w in trace):
            clipped=len(trace)==251 and not self.ba._is_junction(trace[-1])
            self.gaps.add('background_command_search_capped_250m' if clipped
                          else 'background_command_lane_unreachable_from_source')
        return trace[0]

    def _bind_commands(self):
        board=self.traffic.board
        junctions=self.ba._active_junctions+self.ba._junctions
        request=board.get('BA_HandleJunctionScenario')
        if request and junctions:
            current=junctions[0]
            params=list(request)
            for i,keys in ((2,current.entry_lane_keys),(3,current.exit_dict)):
                if params[i]:
                    params[i]=[self._resolve(w,keys) for w in params[i]]
            board['BA_HandleJunctionScenario']=params
        crossing=board.get('BA_LeaveCrossingSpace')
        if crossing is not None:
            board['BA_LeaveCrossingSpace']=self._resolve(crossing)

    def prepare(self):
        if not self.available: return
        b=self.ba
        b._compute_parameters()
        exited=False
        for j in (() if self.handoff else list(b._active_junctions)):
            if j.route_exit_index is not None and b._route_index>=j.route_exit_index:
                for actor in list(j.actor_dict):
                    self.traffic._remove(actor)
                b._active_junctions.remove(j)
                exited=True
        if self.has_road and not self.handoff: self._prepare_roads(exited)
        junction=None if self.handoff else b._search_for_next_junction()
        if junction:
            for src in junction.entry_sources:
                if self.key(src.entry_lane_wp) in junction.inactive_entry_keys: src.active=False
            b._active_junctions.append(junction)
            self.stats['junctions_entered']+=1
        if not self.handoff: self._prepare_opposite()
        self._bind_commands()
        self.lookup.clear()
        for actor,(_,wp) in list(self.owners.items()):
            if not actor.is_alive:
                self.forget(actor)
                continue
            if actor.network and hasattr(actor,'network_front'):
                nodes,idx=actor.graph[0],actor.network_front
                cached=getattr(actor,"_source_waypoint",None)
                immutable=isinstance(nodes,np.ndarray) and not nodes.flags.writeable
                if immutable and cached is not None and cached[0] is nodes and cached[1]==idx:
                    row=cached[2]
                else:
                    w=nodes[idx]
                    row=(*map(float,w['xyz']),float(w['yaw_deg']),float(w['pitch_deg']),float(w['roll_deg']),
                         int(w['road_id']),int(w['lane_id']),float(w['s']),float(w['lane_width']),int(w['junction_id']))
                    if immutable:actor._source_waypoint=(nodes,idx,row)
                # The actor location and mutable Waypoint/Transform are new
                # each tick. Only scalars from the immutable graph survive.
                self.lookup[id(actor.get_location())]=Waypoint(row,self.world)
                continue
            if not wp.path:
                self.lookup[id(actor.get_location())]=wp
                continue
            # Actor.track() skips the spawn waypoint and cursor counts consumed nodes.
            i=min(len(wp.path)-1,wp.index+actor.cursor)
            p=actor.get_location()
            if i+1<len(wp.path) and p.distance(wp.path[i+1].transform.location)<p.distance(wp.path[i].transform.location):
                i+=1
            self.lookup[id(p)]=wp.path[i]
        cmd=self.traffic.board.get('BA_ChangeOppositeBehavior')
        if cmd and any(x is not None for x in cmd[:2]):
            self.gaps.add('opposite_source_positions_fixed_to_export_distances')
        if self.traffic.board.get('BA_ChangeJunctionBehavior'):
            self.gaps.add('junction_source_positions_fixed_to_export_distances')

    def update(self):
        if not self.available or not self.traffic.enabled: return
        b=self.ba
        if self.handoff:
            if b._ego_state==self.ns['EGO_JUNCTION']:
                b._monitor_ego_junction_exit()
            before=len(b._junctions)
            b._monitor_incoming_junctions()
            self.stats['junctions_entered']+=before-len(b._junctions)
            if b._ego_state==self.ns['EGO_JUNCTION']:
                self.last_index=b._route_index
                b._update_junction_actors()
                b._update_junction_sources()
            else:
                b._update_road_actors()
                b._move_road_sources(self.last_index)
                b._update_road_sources()
                b._monitor_topology_changes(self.last_index)
                self._prepare_roads(False)
                self._prepare_opposite()
                b._update_opposite_sources()
            b._update_opposite_actors()
            return
        b._update_opposite_actors()
        if b._active_junctions:
            b._update_junction_actors()
            b._update_junction_sources()
        else:
            b._update_opposite_sources()
            if self.has_road and not b._is_junction(b._ego_wp):
                b._update_road_sources()
