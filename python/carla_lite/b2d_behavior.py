"""Replay 0.0.4 scenario trees in an isolated ScenarioRunner namespace per episode."""
import ast
import csv
import gzip
import hashlib
import json
import math
import operator
from functools import lru_cache
from types import SimpleNamespace as NS
import numpy as np

from .b2d_native import SOURCE_ROOT, SOURCES, _bind, _Vec, _location, _pose, _Walker, _Road
from .b2d_behavior_host import Agent, Host, Vehicle, Pedestrian, Waypoint, control, transform

ROOT = SOURCE_ROOT.parents[3]
DOC = ROOT / 'docs/b2d_semantics'
CACHE = DOC / 'behavior_cache'


def code(path, digest, names, owner=None):
    source = path.read_text(encoding='utf8')
    if hashlib.sha256(source.encode()).hexdigest() != digest:
        raise RuntimeError(f'Unreviewed source: {path}')
    tree = ast.parse(source,str(path))
    body = tree.body if not owner else next(n.body for n in tree.body if getattr(n,'name',None)==owner)
    tree.body = [n for n in body if getattr(n,'name',None) in names]
    if {n.name for n in tree.body} != names: raise RuntimeError(f'Missing definitions: {path}')
    return compile(tree,str(path),'exec')


@lru_cache(1)
def compiled():
    with (DOC/'behavior_bindings.csv').open(encoding='utf-8-sig') as f:
        rows = {r['scenario']:r for r in csv.DictReader(f)}
    atoms = []
    for rel, (digest,old) in SOURCES.items():
        key = rel.split('/')[-1]
        if key not in ('atomic_behaviors','atomic_trigger_conditions','background_manager'): continue
        names = {s.split(':')[0] for row in rows.values() for s in row[key].split(' | ') if s}
        atoms.append(code(SOURCE_ROOT/(rel+'.py'),digest,names-set(old.split())))
    atoms.append(code(SOURCE_ROOT/'tools/scenario_helper.py',
                      'fc0ff93be9bc5743ee697d4bfdac91a5abef9cbed8346538603e5ea3d5019d7b',
                      {'get_distance_between_actors','get_troad_from_transform'}))
    lane = code(ROOT/'.sources/carla/PythonAPI/carla/agents/navigation/basic_agent.py',
                '7eb47c0ac30f36e2e71266e918c27fc02c8ff7b74d8f75259c313022e50be2ff',
                {'lane_change','_generate_lane_change_path'},'BasicAgent')
    return rows, atoms, lane


def native(world):
    ns, board = _bind(world,'HardBreakRoute')
    carla = ns['carla']
    carla.Vehicle = Vehicle
    carla.Walker = Pedestrian
    carla.Transform = lambda: _pose(_Vec(),0.)
    carla.LaneType.Driving = 'Driving'
    carla.VehicleControl = control
    _, atoms, lane = compiled()
    functions = dict(carla=carla,RoadOption=NS(LANEFOLLOW=4,CHANGELANELEFT=5,CHANGELANERIGHT=6))
    exec(lane,functions)
    agent = type('LaneAgent',(Agent,),{k:functions[k] for k in ('lane_change','_generate_lane_change_path')})
    ns.update(random=world.numpy_random, np=np, BasicAgent=agent, ConstantVelocityAgent=agent,
              get_speed=lambda actor:actor.speed*3.6)
    for block in atoms: exec(block,ns)
    return ns, board


def unpack(world, value):
    if isinstance(value,list): return [unpack(world,v) for v in value]
    if not isinstance(value,dict): return value
    (key,v), = value.items()
    if key == 'actor': return world.actors[v]
    if key == 'lamp': return world.lamps[v]
    if key == 'wp': return Waypoint(v,world)
    if key == 'junction': return NS(id=v)
    if key == 'tf': return transform(v)
    if key == 'xyz': return _location(v)
    if key == 'operator' and v=='gt': return operator.gt
    if key == 'pairs': return {unpack(world,k):unpack(world,val) for k,val in v}
    raise ValueError(f'Unknown tree token {key}')


def build(world, ns, node):
    name, args, kw, children = node
    args = unpack(world,args)
    kw = {k:unpack(world,v) for k,v in kw.items()}
    if name in ('Sequence','Parallel'):
        trees = ns['py_trees']
        if name=='Parallel':
            # The serialized policy is an enum name. ControlLoss passes it as
            # the second positional argument, other pinned trees use a keyword.
            policy = trees.common.ParallelPolicy
            if len(args)>1:
                args[1]=policy[args[1]]
            elif 'policy' in kw:
                kw['policy']=policy[kw['policy']]
        result = getattr(trees.composites,name)(*args,**kw)
        for child in children:
            result.add_child(build(world,ns,child))
        return result
    if children: raise ValueError(name)
    return ns[name](*args,**kw)


class ScenarioRuntime:
    """route is the original [N,9] route. Actors have stable zero-based slots.
    road_actors is a separate {background_id: xyz or actor_row} registry.
    Commands correspond to the current tree tick, applied on the following tick.
    A tree SUCCESS does not imply benchmark success. Criteria belong to the host.
    """
    def __init__(self, route_id, route, seed=0, *, anchors=None,provider_rng=None,
                 walker_filter_order=None,vehicle_order=None):
        key = str(int(route_id))
        self.route_id = key
        cache=(CACHE/(key+'.json.gz')).read_bytes()
        data = json.loads(gzip.decompress(cache))
        if 'error' in data: raise RuntimeError(data['error'])
        self.name = data['scenario']
        if data['route_id'] != key or data['schema'] != 1 or data['digest'] != compiled()[0][self.name]['behavior_sha256_lf']:
            raise ValueError('Mismatched scenario cache')
        self.route = np.asarray(route)
        if self.name in ('CrossingBicycleFlow','PriorityAtJunction'):
            side=ROOT/'data/b2d-map-assets/junction_handoff'/(key+'.json.gz')
            if side.is_file():
                info=json.loads(gzip.decompress(side.read_bytes()))
                if 'signal_commands' in info:
                    if info['route_id']!=key or info['behavior_sha256']!=hashlib.sha256(cache).hexdigest():
                        raise ValueError('Signal commands refer to a different scenario')
                    def freezers(node):
                        if node[0]=='TrafficLightFreezer': yield node[1]
                        for child in node[3]: yield from freezers(child)
                    for args,pairs in zip(freezers(data['tree']),info['signal_commands'],strict=True):
                        args[0]=pairs
        from .decision_walkers import SCENARIOS as WALKERS
        walker_scene = self.name in WALKERS
        standalone_walkers = walker_scene and provider_rng is None
        if standalone_walkers:
            # Standalone runs have no world shuffle or shared background CDP.
            provider_rng = np.random.RandomState(seed)
        if provider_rng is not None:
            from .b2d_spawn_init import prepare
            prepare(data,provider_rng,walker_filter_order=walker_filter_order,vehicle_order=vehicle_order)
        from .decision_flow import attach
        attach(data,cache,provider_rng)
        self.source_entry=data.get("source_entry")
        self.world = Host(data,seed)
        if provider_rng is not None:
            # Flow nodes sample their first spawn interval in __init__, before
            # BackgroundBehavior requests its first batch from the same CDP.
            self.world.rng=provider_rng
        self.ego = self.world.actors[0]
        self.start_pose = None
        if self.name == 'ParkingExit':
            p = data['actors'][0][1]
            self.start_pose = (*p[:3],math.radians(p[3]))
        ns, self.board = native(self.world)
        self.road = _Road(ns)
        self.tree = build(self.world,ns,data['tree'])
        from .decision_junction import bind_wait_end
        self.junction_bindings=bind_wait_end(self.tree,key)
        self.board.set('route_active',False)
        trigger = _location(data['trigger'][:3])
        self.gate = ns['ScenarioTriggerer'](self.ego,[(w.transform,None) for w in self.world.paths[0][1]],
                                            [('route_active',trigger)],2.)
        self.active, self.initial = False, True
        self._prepared_dt=None
        self.gaps = ['offline_spawn_seed_0','route_criteria_external']
        if walker_scene:
            self.gaps.remove('offline_spawn_seed_0')
            if standalone_walkers: self.gaps.append('walker_rng_without_world_shuffle')
            if data['walker_filter_order_unverified']: self.gaps.append('walker_filter_order_unverified')
            self.gaps.extend(('walker_fixed_height_without_floor_sweep',
                              'walker_planar_character_movement_without_sweep_or_root_motion',
                              'walker_collision_proxy_without_animated_physics_asset'))
            if self.name == 'ParkingCrossingPedestrian':
                self.gaps.append('walker_spawn_offset_uses_cached_blocker_extent')
        if any(k and not isinstance(a,Pedestrian) for k,a in self.world.actors.items()):
            self.gaps.append('nominal_actor_extents')
        types = {type(n).__name__ for n in self.tree.iterate()}
        if types & {'ActorFlow','InvadingActorFlow'} and not self.world.cdp_routes:
            self.gaps.append('cdp_flow_plan_unavailable')
        if types & {'ActorFlow','BicycleFlow','InvadingActorFlow','OppositeActorFlow','CutIn','BasicAgentBehavior',
                    'ChangeAutoPilot','AdaptiveConstantVelocityAgentBehavior','ConstantVelocityAgentBehavior',
                    'SyncArrivalWithAgent','KeepVelocity'}:
            self.gaps.append('kinematic_npcs_without_tm_or_contact_solver')
        if 'TrafficLightFreezer' in types: self.gaps.append('offline_signal_anchors_and_initial_phase')
        if 'OpenVehicleDoor' in types: self.gaps.append('door_hinge_geometry_external')

    def defer_ego_control(self, *, replay_applied=False):
        """Accept a command after the decision policy has seen this frame.

        Of the pinned atoms only AddNoiseToRouteEgo reads AV_control. Its
        update always returns RUNNING. Keep the active tree and original
        method, then invoke it once when this frame's command is available.
        """
        import py_trees
        self._pending_ego=[]
        self._replay_applied=replay_applied
        self.noise_updates=0
        for node in self.tree.iterate():
            if type(node).__name__!='AddNoiseToRouteEgo':continue
            def schedule(update=node.update):
                self._pending_ego.append(update)
                return py_trees.common.Status.RUNNING
            node.update=schedule

    def apply_ego_control(self,values):
        steer,throttle,brake=values
        action=control(throttle,steer,brake)
        self.board.set('AV_control',action)
        for update in self._pending_ego:
            if update().name!='RUNNING':
                raise RuntimeError("Unexpected upstream ego command status")
            self.noise_updates+=1
        if self._pending_ego and self._replay_applied:
            # The recorded VehicleControl already passed through the atom.
            # Keep its RNG advance and tree status, but send the input once.
            action.steer,action.throttle,action.brake=steer,throttle,brake
            self.ego.apply_control(action)
        self._pending_ego.clear()
        return action.steer,action.throttle,action.brake

    def prepare_snapshot(self,dt):
        """Advance non-Drive4W actors once, before both TM and the behavior tree read them."""
        if self._prepared_dt is not None:
            if self._prepared_dt!=dt:raise ValueError("Conflicting snapshot step sizes")
            return
        if not math.isfinite(dt) or dt<=0:raise ValueError("Invalid snapshot step size")
        if not self.initial:
            self.world.t += dt
            for key,actor in self.world.actors.items():
                if key and actor.id not in self.world.drives:
                    actor.advance(dt)
        self.initial=False
        self._prepared_dt=dt

    def step(self, dt, ego_xyz, ego_speed, *, road_actors=None, route_xyz=None, route_yaw=None,
             ego_control=None, contacts=(), limit_kmh=None):
        if not (math.isfinite(dt) and dt>0 and math.isfinite(ego_speed) and ego_speed>=0):
            raise ValueError('Invalid dt or speed')
        world, board = self.world, self.board
        p = _location(ego_xyz)
        pos = p if route_xyz is None else _location(route_xyz)
        offset = self.route[:,:3] - (pos.x,pos.y,pos.z)
        i = np.einsum('ij,ij->i',offset,offset).argmin()
        yaw = self.route[i,3] if route_yaw is None else route_yaw
        # Scenario atoms call vehicle.get_speed_limit() on this world snapshot.
        # A route planning target can differ from the current traffic sign.
        if limit_kmh is not None and (not math.isfinite(limit_kmh) or limit_kmh<0):
            raise ValueError('Invalid live speed limit')
        world.limit = float(self.route[i,5])*3.6 if limit_kmh is None else float(limit_kmh)
        self.ego.transform = _pose(p,yaw)
        self.ego.speed = float(ego_speed)
        steer, throttle, brake = (0.,0.,0.) if ego_control is None else ego_control
        action = control(throttle,steer,brake)
        board.set('AV_control',action)
        self.prepare_snapshot(dt)
        self._prepared_dt=None
        capture = getattr(self, "_decision_observer", None)
        if capture is not None:
            self._decision_observer = None
            capture.before_tree(world)
        for slot in contacts:
            actor = world.actors[int(slot)+1]
            if actor.sensor and actor.sensor.callback:
                actor.sensor.callback(None)
        if not self.active:
            self.gate.tick_once()
            self.active = bool(board.get('route_active'))
        road = self.road
        if self.name == 'HardBreakRoute':
            road.consume(_pose(pos,yaw),{k:v[:3] for k,v in (road_actors or {}).items()})
        for k in list(vars(board)):
            if k.startswith('BA_'): board.set(k,None)
        if self.active and self.tree.status.name not in ('SUCCESS','FAILURE'):
            self.tree.tick_once()
        commands = {k:v for k,v in vars(board).items() if k.startswith('BA_') and v is not None}
        actors = np.zeros((len(world.actors)-1,10),np.float32)
        doors = {}
        walker_capsules, walker_previous_xyz = {}, {}
        for key,actor in world.actors.items():
            if key:
                actor.write(actors[key-1])
                if isinstance(actor,Pedestrian) and actors[key-1,8]:
                    walker_capsules[key-1] = actor.capsule
                    if actor.previous_xyz is not None:
                        walker_previous_xyz[key-1] = actor.previous_xyz
                if actor.is_alive and actor.door is not None: doors[key-1] = actor.door
        if any(l.controlled for l in world.lamps) and not any(
                type(n).__name__ == 'TrafficLightFreezer' and n.status.name == 'RUNNING'
                for n in self.tree.iterate()):
            for light in world.lamps: light.controlled = False
        signals = np.asarray([l.row() for l in world.lamps if l.controlled],np.float32).reshape(-1,10)
        return dict(active=self.active, status=self.tree.status.name, actors=actors, signals=signals,
                    walker_capsules=walker_capsules, walker_previous_xyz=walker_previous_xyz,
                    commands=commands, gaps=tuple(self.gaps), doors=doors, elapsed=world.t,
                    ego_control=(action.steer,action.throttle,action.brake),
                    scenario_timeout=any(v for k,v in vars(board).items() if k.startswith('ScenarioTimeout_')),
                    stopped_ids=tuple(a.id for a in road._scenario_stopped_actors),
                    brake_ids=tuple(a.id for a in road._actors_speed_perc if a.lights & 8))
