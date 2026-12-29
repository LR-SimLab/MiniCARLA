"""One first-failure episode. Sensor events, B2D infractions and contacts are separate."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from .b2d_criteria import B2DCriteria

DEFAULT_TYPES={1:'vehicle.proxy',2:'walker.pedestrian.proxy',3:'vehicle.bicycle',
               4:'static.prop.obstacle',5:'static.prop.construction'}
COLLISIONS=frozenset(('COLLISION_PEDESTRIAN','COLLISION_STATIC','COLLISION_VEHICLE'))


@lru_cache(maxsize=1)
def static_labels():
    """CARLA folder labels and the single-tag branch of CarlaGetRelevantTagAsString."""
    root=Path(__file__).resolve().parents[2]/'.sources/carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla'
    tagger=(root/'Game/Tagger.cpp').read_bytes()
    registry=(root/'Actor/ActorRegistry.cpp').read_bytes()
    if (hashlib.sha256(tagger).hexdigest()!='c798411d3d61d64c38390876804832b27d46310f53da57dcce4edf544fdb376f'
            or hashlib.sha256(registry).hexdigest()!='e967ed11852ef58bcc8ecc743d56850fd9f329c9ad96499de98918667d1b3c8a'):
        raise RuntimeError('CARLA static label mapping changed')
    tags=re.findall(r'String == "(\w+)"\)\s+return crp::CityObjectLabel::(\w+)',tagger.decode('utf8'))
    return {folder:'static.'+label.lower().removesuffix('s') for folder,label in tags
            if label not in ('None','Other')}


class ActorRegistry:
    """Allocate stable episode IDs for actor slots; never expose a solver face as an ID."""
    def __init__(self,bundle=None):
        self.tiles={}
        self.overlays={}
        if bundle is not None:
            labels=static_labels()
            meta=json.loads((Path(bundle)/'manifest.json').read_text(encoding='utf8'))
            for item in meta['mesh']:
                folder=item['asset'].split('/')[1]
                self.tiles[item['first_face']]=labels.get(folder,'static.unknown')
        self.reset()

    def reset(self):
        self.slots={}
        self.parked={}
        self.serial=1

    def update(self,targets,identities=None):
        live={}
        for i,row in enumerate(targets):
            if row[8]==0:
                continue
            if row[8] not in DEFAULT_TYPES:
                raise ValueError('Signal heads belong in the signal channel')
            kind=int(row[8])
            if identities is not None and i in identities:
                actor_id,type_id=identities[i]
                if not isinstance(type_id,str) or not type_id or int(actor_id)<=0:
                    raise ValueError('Expected positive actor ID and blueprint name')
                self.serial=max(self.serial,int(actor_id)+1)
                live[i]=(kind,int(actor_id),type_id)
            elif i in self.slots and self.slots[i][0]==kind:
                live[i]=self.slots[i]
            else:
                live[i]=(kind,self.serial,DEFAULT_TYPES[kind])
                self.serial+=1
        if len({v[1] for v in live.values()})!=len(live):
            raise ValueError('Duplicate actor ID')
        self.slots=live

    def resolve(self,hit,frame):
        k=hit['kind']
        if k in ('vehicle','walker','bicycle','obstacle','construction'):
            _,actor_id,type_id=self.slots[hit['index']]
        else:
            actor_id=0
            # ue_scene.install binds raw road tiles, one additional sidewalk
            # mesh, and individual pole hulls. Static objects have no RPC id.
            if k=='environment':
                if hit['index'] in self.parked:
                    actor_id,type_id=self.parked[hit['index']]
                else:
                    type_id=self.overlays[hit['index']]
            elif k=='mesh':
                first=hit['tile_start']
                type_id=self.tiles.get(first,'static.road') if first>=0 else 'static.sidewalk'
            elif k=='curb':
                type_id='static.sidewalk'
            elif k=='hull':
                type_id='static.pole'
            else:
                type_id='static.'+k
        return dict(hit,frame=frame,id=actor_id,type_id=type_id)


@dataclass(frozen=True)
class Frame:
    frame:int
    state:np.ndarray
    contacts:tuple
    hits:tuple
    infractions:tuple
    terminal:bool
    reason:str


class MiniEpisode:
    """Host controls the MKZ. Supply world targets before each solver step.

    stop_on_collision is the research early-stop switch. Use False for the
    original route-style bookkeeping that continues after a counted collision.
    No learned model, CARLA service or render loop.
    """
    def __init__(self,world,*,stop_on_collision=True,route=None,criteria_factory=None,
                 collision_snapshot='before_tick'):
        if not world.collision_sensor:
            raise ValueError('Create MKZWorld(collision_sensor=True) in a fresh process')
        self.world=world
        self.route=world.route if route is None else route
        self.create_criteria=criteria_factory or (lambda:B2DCriteria(self.route,dt=world.dt))
        self.stop_on_collision=stop_on_collision
        if collision_snapshot not in ('before_tick','after_tick'):
            raise ValueError('Choose the ordering of the sensor and data provider callbacks')
        self.collision_snapshot=collision_snapshot
        self.registry=ActorRegistry(world.bundle)
        self.latest=None
        self.criteria=None
        self.closed=True

    def _targets(self,actors,identities,reset):
        rows=np.zeros((1,10),np.float32) if actors is None or len(actors)==0 else np.asarray(actors,dtype=np.float32)
        if rows.ndim!=2 or rows.shape[1]!=10 or not np.isfinite(rows).all():
            raise ValueError('Expected finite world-space actor rows [slots,10]')
        if np.any((rows[:,8]!=0)&(rows[:,6:8]<=0).any(axis=1)):
            raise ValueError('Actor extents must be positive')
        self.registry.update(rows,identities)
        self.world.physics.set_traffic_targets(rows[None],[True] if reset else None)

    def reset(self,*,actors=None,identities=None):
        self.registry.reset()
        self.criteria=self.create_criteria()
        self._targets(actors,identities,True)
        state=self.world.reset()
        self.closed=False
        return self._record(state,(),(),{})

    def step(self,control,*,actors=None,identities=None,background_speeds=(),blocked_active=None,
             wrong_direction_active=None,scenario_timeout=None,scenario_name=None,emergency_pose=None):
        if self.closed or self.latest.terminal:
            raise RuntimeError('Reset before stepping a new episode')
        self._targets(actors,identities,False)
        state=self.world.step(control)
        physics=self.world.physics
        raw=tuple(physics.contact_events()[0])
        hits=tuple(self.registry.resolve(h,self.world.frame) for h in physics.carla_hits()[0])
        before=self.latest.state
        self.latest_speed=math.hypot(*before[4:6])
        cache=before if self.collision_snapshot=='before_tick' else state
        return self._record(state,raw,hits,dict(background_speeds=background_speeds,blocked_active=blocked_active,
            collision_speed=math.hypot(*cache[4:6]), collision_xyz=cache[:3],
            wrong_direction_active=wrong_direction_active,scenario_timeout=scenario_timeout,
            scenario_name=scenario_name, emergency_pose=emergency_pose))

    def _record(self,state,raw,hits,kwargs):
        x,y,z,yaw,vx,vy,_=map(float,state)
        vz=float(self.world.physics.body_motion()[0,5])
        emitted=tuple(self.criteria.step((x,y,z),math.hypot(vx,vy),yaw,hits,
                                         frame=self.world.frame,velocity_xyz=(vx,vy,vz),**kwargs))
        reason=next((n for n in emitted if n in COLLISIONS and self.stop_on_collision),'')
        if not reason:
            reason=self.criteria.terminal_reason or ''
        if z<float(self.route[:,2].min())-3.:
            reason='LOST_SUPPORT'
        self.latest=Frame(self.world.frame,state,raw,hits,emitted,bool(reason),reason)
        return self.latest

    def result(self,*,route_timeout=False):
        if self.latest is None:
            raise RuntimeError('Reset first')
        self.closed=True
        return dict(self.criteria.result(route_timeout=route_timeout),stop_reason=self.latest.reason,
                    collision_snapshot=self.collision_snapshot,stop_on_collision=self.stop_on_collision,
                    frames=self.latest.frame)
