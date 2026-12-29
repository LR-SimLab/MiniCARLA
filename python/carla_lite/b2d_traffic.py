"""Bench2Drive scene controllers for the live, solver-owned PhysX environment.

The scene name, activation thresholds, PRNG and scripts never enter policy tensors.
Use actual world coordinates on the corresponding map. The separate fixture
helper explicitly moves selected straight events to the MKZ contact test road.
"""
import json
import math
from pathlib import Path
import numpy as np
import torch

from .b2d_native import B2DEvent, SUPPORTED


ANCHORS = Path(__file__).resolve().parents[2]/'docs/b2d_semantics/traffic_anchors.json'


def source_spec(route_id):
    """Unmodified CARLA world anchors, for a matching route and physical scene only."""
    src=json.loads(ANCHORS.read_text(encoding='utf8'))['routes'][str(route_id)]
    spec=dict(name=src['scenario'], trigger_xyz=src['trigger_xyz'])
    if spec['name']=='PedestrianCrossing':
        spec.update(collision_xyz=src['collision_xyz'], sidewalk_xyz=src['sidewalk_xyz'],
                    yaw=src['sidewalk_yaw'],pitch=src['sidewalk_pitch'],roll=src['sidewalk_roll'])
    return spec


def fixture(route_id, route):
    """Preserve the source s/d and relative yaw on the flat start of the Town01 test road."""
    key = str(route_id)
    src = json.loads(ANCHORS.read_text(encoding='utf8'))['routes'][key]
    if key not in {'24721','14316'}:
        raise ValueError("Only the two audited straight fixtures can be reprojected")
    first = route[0]
    yaw = float(first[3])
    right = np.array([-math.sin(yaw),math.cos(yaw),0.])
    forward = np.array([math.cos(yaw),math.sin(yaw),0.])

    def point(k):
        return first[:3] + src[k+'_s']*forward + src[k+'_d']*right

    spec = dict(name=src['scenario'], trigger_xyz=point('trigger'))
    if src['scenario']=='PedestrianCrossing':
        spec.update(collision_xyz=point('collision'), sidewalk_xyz=point('sidewalk'),
                    yaw=yaw+src['sidewalk_yaw']-src['start_yaw'])
    return spec


class BenchTraffic:
    """Host one original scenario subtree per lane. Only the host advances actor motion."""
    def __init__(self, specs, *, mixed_pair=False):
        self.specs = specs
        self.mixed_pair = mixed_pair

    def bind(self, env, need, npc_count):
        specs = [self.specs]*env.num_envs if isinstance(self.specs,dict) else self.specs
        if len(specs)!=env.num_envs:
            raise ValueError("One Bench2Drive input per lane is required")
        self.specs = [dict(spec) for spec in specs]
        self.first = need
        self.background = npc_count
        if self.mixed_pair:
            if need!=1 or npc_count!=1 or env.max_actors!=4 or any(
                    s['name'] not in ('HardBreakRoute','PedestrianCrossing') for s in specs):
                raise ValueError('Expected exactly one road slot and three walker slots')
            # A walker lane must have a clear approach. Leave the reserved car slot empty.
            self.is_cross = np.array([s['name']=='PedestrianCrossing' for s in specs])
            self.cross_mask = torch.as_tensor(self.is_cross, device=env.device)
            env.events[self.cross_mask,0,:]=0
            self.pending = np.zeros((env.num_envs,3,21),np.float32)
            self.commands = np.zeros((env.num_envs,2),np.float32)
            self.commands[:,0] = ~self.is_cross
        self.routes = []
        for spec,(start,length) in zip(self.specs, env.config[:,:2].cpu().numpy().astype(int)):
            if spec['name'] not in SUPPORTED:
                raise NotImplementedError('No bound upstream subtree for '+spec['name'])
            if spec['name']=='HardBreakRoute' and not npc_count:
                raise ValueError("HardBreakRoute needs existing road actors (npc_count)")
            if spec['name']=='PedestrianCrossing' and npc_count and not self.mixed_pair:
                raise NotImplementedError("PedestrianCrossing needs a clear ego entry until BA lane clearing is bound")
            if spec['name']=='PedestrianCrossing' and need+3>env.max_actors:
                raise ValueError("Reserve three free slots for the upstream pedestrians")
            self.routes.append(env.roads[start:start+length].cpu().numpy())
        self.behavior = env.events[:,:npc_count,9].clone()
        self.events = [None]*env.num_envs
        self.last = [None]*env.num_envs
        self.walkers = [None]*env.num_envs
        self.brake_lights = torch.zeros((env.num_envs,npc_count),device=env.device,dtype=torch.bool)
        env.info['background_brake_lights'] = self.brake_lights

    def _reset(self,env,mask):
        seeds=env.config[:,4].cpu().numpy()
        for i in np.flatnonzero(mask):
            spec = self.specs[i].copy()
            trigger = spec.pop('trigger_xyz')
            event = B2DEvent(**spec,seed=int(seeds[i]))
            event.setup_trigger(self.routes[i][:,:3],trigger)
            self.events[i] = event
            self.last[i] = self.walkers[i] = None
            if self.mixed_pair:
                self.commands[i]=[int(not self.is_cross[i]),0]
                self.pending[i].fill(0)
                continue
            self.brake_lights[i].zero_()
            env.events[i,:self.background,9].copy_(self.behavior[i])
        if self.mixed_pair:
            self._publish(env)

    def _publish(self,env):
        commands=torch.as_tensor(self.commands,device=env.device)
        env.events[:,0,9].copy_(commands[:,0])
        self.brake_lights[:,0].copy_(commands[:,1])

    def before(self,env,mask):
        if mask is not None:
            self._reset(env,mask)
            return
        state = env.state.detach().cpu().numpy()
        bodies = env.bodies[:,:self.background,:10].detach().cpu().numpy()
        for i,(ev,q,route) in enumerate(zip(self.events,state,self.routes)):
            if self.last[i] is None and not ev.activated(q[:3]):
                continue
            # Do not turn clock samples, blackboard values or true future motions into features.
            road = route[int(q[28])]
            actors = {j+1:b[:3] for j,b in enumerate(bodies[i]) if b[8]==1} if ev.name=='HardBreakRoute' else None
            info = ev.step(env.dt,q[:3],math.hypot(q[4],q[5]),road_actors=actors,
                           route_xyz=road[:3],route_yaw=float(road[3]),route_pitch=float(road[8]))
            self.last[i] = info
            if ev.name=='HardBreakRoute':
                # BA snapshots front IDs once, restores their target speeds on the next request.
                if self.mixed_pair:
                    self.commands[i]=[4 if 1 in info['stopped_ids'] else 1, int(1 in info['brake_ids'])]
                    continue
                env.events[i,:self.background,9].copy_(self.behavior[i])
                self.brake_lights[i].zero_()
                for actor_id in info['stopped_ids']:
                    env.events[i,actor_id-1,9] = 4
                for actor_id in info['brake_ids']:
                    self.brake_lights[i,actor_id-1] = True
            elif ev.name=='PedestrianCrossing':
                if self.mixed_pair:
                    # No local road vehicles query neighbors in these lanes. The only
                    # required fields are the ten world-space observation/solver values.
                    self.pending[i,:,:10]=info['walkers']
                    continue
                rows = info['walkers'].copy()
                # WalkerControl applies over the coming interval, not one frame later.
                live = rows[:,8]==2
                rows[live,:2] += env.dt*rows[live,4:6]
                # The UE spawn offset above ground is not a foot contact position.
                rows[live,2] = self.specs[i]['collision_xyz'][2]
                self.walkers[i] = rows
        if self.mixed_pair:
            self._publish(env)
            self.pending[:,:,:2]+=env.dt*self.pending[:,:,4:6]
            if not hasattr(self,'ground_z'):
                self.ground_z=np.asarray([s.get('collision_xyz',(0,0,0))[2] for s in self.specs],np.float32)[:,None]
            self.pending[:,:,2]=np.where(self.pending[:,:,8]==2,self.ground_z,0.)

    def after(self,env,mask):
        if mask is not None:
            return
        if self.mixed_pair:
            env.tmp[:,1:4].copy_(torch.from_numpy(self.pending))
            return
        for i,rows in enumerate(self.walkers):
            if rows is None:
                continue
            # Keep longitudinal/lateral coordinates for neighbor queries, even on a turn.
            dst = env.tmp[i,self.first:self.first+3]
            route = self.routes[i]
            packed = np.zeros((3,21),np.float32)
            packed[:,:10] = rows
            for j in np.flatnonzero(rows[:,8]):
                b = rows[j]
                k = int(np.argmin(np.square(route[:,:3]-b[:3]).sum(1)))
                dx,dy = b[:2]-route[k,:2]
                c,s = math.cos(route[k,3]),math.sin(route[k,3])
                packed[j,10:14] = (k+c*dx+s*dy,c*dy-s*dx,c*b[4]+s*b[5],c*b[5]-s*b[4])
            dst.copy_(torch.from_numpy(packed))
