"""Offline hook for b2d_map_assets. Materialize source-created tree arguments, never executable pickle."""
import ast
import csv
import gzip
import hashlib
import json
import math
import operator
import os
import traceback
from functools import lru_cache, partial
from pathlib import Path
from types import SimpleNamespace as NS

import carla
import numpy as np
from agents.navigation.local_planner import RoadOption
from agents.tools.misc import vector

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / '.sources/Bench2Drive/scenario_runner/srunner'
DOC = ROOT / 'docs/b2d_semantics'
OUT = DOC / 'behavior_cache'
with (DOC/'behavior_bindings.csv').open(encoding='utf-8-sig') as f:
    INDEX = {r['scenario']: r for r in csv.DictReader(f)}
ATOMS = {v.split(':')[0] for row in INDEX.values()
         for key in ('atomic_behaviors','atomic_trigger_conditions','background_manager')
         for v in row[key].split(' | ') if v}


@lru_cache(None)
def definitions(path, digest):
    path = SRC / path
    source = path.read_text(encoding='utf-8')
    if hashlib.sha256(source.encode()).hexdigest() != digest:
        raise RuntimeError(f'Source mismatch: {path}')
    tree = ast.parse(source, str(path))
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    return compile(tree, str(path), 'exec')


class BasicScenario:
    def __init__(self, name, ego_vehicles, config, world, *args, **kwargs):
        self.name, self.config, self.world = name, config, world
        self.ego_vehicles, self.other_actors, self.parking_slots = ego_vehicles, [], []
        self.route_mode = True
        self._initialize_actors(config)

    def _initialize_actors(self, config): pass
    def remove_all_actors(self): pass


class Node:
    def __init__(self, kind, *args, **kwargs):
        self.kind, self.args, self.kw, self.children = kind, args, kwargs, []

    def add_child(self, node):
        self.children.append(node)

    def add_children(self, nodes):
        self.children.extend(nodes)


def clone(t):
    return carla.Transform(t.location, t.rotation)


class Actor:
    def __init__(self, world, number, model, tf):
        self.world, self.id, self.type_id = world, number, model
        self.tf, self.spawn = clone(tf), clone(tf)
        self.light = carla.VehicleLightState(0)
        self.is_alive = True
        self.bounding_box = NS(extent=carla.Vector3D(2.3, .95, .8))

    def get_transform(self): return clone(self.tf)
    def get_location(self): return self.tf.location
    def set_location(self, loc): self.tf.location = loc
    def set_transform(self, tf): self.tf = clone(tf)
    def get_world(self): return self.world
    def get_light_state(self): return self.light
    def set_light_state(self, light): self.light = light
    def set_simulate_physics(self, enabled): pass
    def apply_control(self, control): pass
    def destroy(self): self.is_alive = False


class Lamp:
    def __init__(self, m, info):
        self.id, self.info = info['id'], info
        self.wp = m.get_waypoint(carla.Location(*info['stop_xyz']))

    def get_stop_waypoints(self): return [self.wp]
    def get_location(self): return carla.Location(*self.info['xyz'])


def xyz(v):
    return [v.x, v.y, v.z]


def tf(t):
    return xyz(t.location) + [t.rotation.yaw, t.rotation.pitch, t.rotation.roll]


def wp(w):
    return tf(w.transform) + [w.road_id, w.lane_id, w.s, w.lane_width,
                              w.junction_id if w.is_junction else -1]


class World:
    def __init__(self, m, rec):
        self.m, self.rec, self.actors = m, rec, []
        self.rng = np.random.RandomState(0)
        self.lights = [Lamp(m, l) for l in rec['anchors']['lights']]
        self.paths = []
        self.sync_paths = {}

    def get_random_seed(self): return self.rng
    def get_map(self): return self.m
    def get_world(self): return self
    def get_client(self): return self
    def get_trafficmanager(self, port=0): return self
    def get_traffic_manager_port(self): return 0
    def get_global_route_planner(self): return self.rec['grp']
    def update_vehicle_lights(self, *args): pass

    def request_new_actor(self, model, transform, *args, **kw):
        actor = Actor(self, len(self.actors), model, transform)
        self.actors.append(actor)
        return actor

    def ground_projection(self, location, *args, **kw):
        return NS(location=self.m.get_waypoint(location).transform.location)

    def get_traffic_lights_in_junction(self, jid):
        return [l for l in self.lights if l.info['junction_id'] == jid]

    def get_traffic_light(self, landmark):
        # World::GetTrafficLight matches OpenDRIVE sign IDs. A stop waypoint
        # can be nearer a different signal at the same intersection.
        return next((l for l in self.lights if str(l.info['id'])==str(landmark.id)),None)

    def pack(self, v):
        p = self.pack
        if v is operator.gt: return {'operator':'gt'}
        if isinstance(v, Node):
            if v.kind in ('ActorFlow','InvadingActorFlow'):
                a, b = v.args[:2]
                self.paths.append([wp(w) for w,_ in self.rec['grp'].trace_route(
                    a.transform.location, b.transform.location)])
            elif v.kind == 'OppositeActorFlow':
                a = v.args[0]
                path = [a]
                for d in (0, -1):
                    for _ in range(300):
                        n = path[d].previous(1.) if d == 0 else path[d].next(1.)
                        if not n: break
                        path.insert(0 if d == 0 else len(path), n[0])
                        if n[0].is_junction: break
                self.paths.append([wp(w) for w in path])
            elif v.kind in ('BasicAgentBehavior','ConstantVelocityAgentBehavior',
                            'AdaptiveConstantVelocityAgentBehavior','SyncArrivalWithAgent','CutIn','ChangeAutoPilot'):
                a = v.args[0]
                pos = a.spawn.location
                if v.kind == 'SyncArrivalWithAgent':
                    target = v.args[2].location
                    self.sync_paths[a.id] = [w for w,_ in self.rec['grp'].trace_route(pos,target)]
                dest = next((x for x in (*v.args,*v.kw.values()) if isinstance(x,carla.Location)), None)
                if dest is not None:
                    self.paths.append([wp(w) for w,_ in self.rec['grp'].trace_route(pos, dest)])
                start = self.m.get_waypoint(pos)
                path = list(self.sync_paths.get(a.id) or [start])
                for _ in range(140):
                    n = path[-1].next(1.)
                    if not n: break
                    path.append(n[0])
                self.paths.append([wp(w) for w in path])
                if v.kind == 'CutIn':
                    for side in ('get_left_lane','get_right_lane'):
                        neighbors = [getattr(w,side)() for w in path]
                        self.paths.append([wp(w) for w in neighbors if w and w.lane_type==carla.LaneType.Driving])
            return [v.kind, p(v.args), {k:p(i) for k,i in v.kw.items()}, p(v.children)]
        if isinstance(v, Actor): return {'actor':v.id}
        if isinstance(v, Lamp): return {'lamp':self.lights.index(v)}
        if isinstance(v, carla.Waypoint): return {'wp':wp(v)}
        if isinstance(v, carla.Junction): return {'junction':v.id}
        if isinstance(v, carla.Transform): return {'tf':tf(v)}
        if isinstance(v, carla.Vector3D): return {'xyz':xyz(v)}
        if isinstance(v, (carla.VehicleDoor, carla.TrafficLightState, RoadOption)): return int(v)
        if isinstance(v, dict): return {'pairs':[[p(k),p(i)] for k,i in v.items()]}
        if isinstance(v, (tuple,list)): return [p(i) for i in v]
        if isinstance(v, np.generic): return v.item()
        return v

    def build(self):
        xml = self.rec['scenario']
        name = xml.get('type')
        row = INDEX[name]
        t = xml.find('trigger_point')
        trigger = carla.Transform(carla.Location(*(float(t.get(k)) for k in 'xyz')),
                                  carla.Rotation(yaw=float(t.get('yaw',0))))
        route = [(w.transform,o) for w,o in self.rec['nodes']]
        ego = self.request_new_actor('vehicle.lincoln.mkz_2020',route[0][0])
        cfg = NS(trigger_points=[trigger], route=route, name=xml.get('name'),
                 other_parameters={c.tag:dict(c.attrib) for c in xml}, other_actors=[])
        policy = NS(SUCCESS_ON_ONE='SUCCESS_ON_ONE', SUCCESS_ON_ALL='SUCCESS_ON_ALL')
        ns = dict(carla=carla, np=np, random=self.rng, math=math, floor=math.floor, RoadOption=RoadOption,
                  CarlaDataProvider=self, BasicScenario=BasicScenario, vector=vector, operator=operator,
                  py_trees=NS(composites=NS(Sequence=partial(Node,'Sequence'), Parallel=partial(Node,'Parallel')),
                              common=NS(ParallelPolicy=policy)))
        ns.update({k:partial(Node,k) for k in ATOMS})
        exec(definitions('tools/scenario_helper.py','fc0ff93be9bc5743ee697d4bfdac91a5abef9cbed8346538603e5ea3d5019d7b'),ns)
        exec(definitions(row['behavior_file'],row['behavior_sha256_lf']),ns)
        scenario = ns[name](self,[ego],cfg)
        tree = self.pack(scenario._create_behavior())
        return dict(schema=1, scenario=name, route_id=self.rec['id'], trigger=tf(trigger),
                    digest=row['behavior_sha256_lf'], actors=[[a.type_id,tf(a.tf),a.is_alive] for a in self.actors],
                    tree=tree, lights=[l.info for l in self.lights], route=[wp(w) for w,_ in self.rec['nodes']],
                    paths=self.paths)


def export_town(town, world_map, records):
    OUT.mkdir(exist_ok=True)
    log = ROOT/'logs/b2d-behavior'
    log.mkdir(exist_ok=True)
    if os.getenv('B2D_CHECK_CUTIN') == '1':
        audit_cutin(town,world_map,records,log)
        return
    errors = {}
    for rec in records:
        try:
            info = World(world_map, rec).build()
            payload = json.dumps(info,allow_nan=False,separators=(',',':')).encode()
        except Exception:
            errors[rec['id']] = traceback.format_exc()
            payload = json.dumps(dict(error=errors[rec['id']].splitlines()[-1])).encode()
        file = OUT/(rec['id']+'.json.gz')
        tmp = file.with_suffix('.tmp')
        tmp.write_bytes(gzip.compress(payload,compresslevel=2,mtime=0))
        tmp.replace(file)
    (log/(town+'.json')).write_text(json.dumps(errors,indent=2),encoding='utf8')
    print(town,'source trees',len(records)-len(errors),'/',len(records),flush=True)


def audit_cutin(town,m,records,log):
    """Run the upstream lane-change path on exact CARLA waypoints, including adjacent lane type."""
    import random
    from collections import deque
    from agents.navigation.local_planner import LocalPlanner
    path = ROOT/'.sources/carla/PythonAPI/carla/agents/navigation/basic_agent.py'
    ns = dict(carla=carla,RoadOption=RoadOption)
    exec(definitions(path,'7eb47c0ac30f36e2e71266e918c27fc02c8ff7b74d8f75259c313022e50be2ff'),ns)
    agent = ns['BasicAgent'].__new__(ns['BasicAgent'])
    results = {}
    for rec in records:
        if rec['scenario'].get('type')!='HighwayCutIn': continue
        key = rec['id']
        probe = log/('cutin-'+key+'.json')
        if not probe.exists(): continue
        args = json.loads(probe.read_text(encoding='utf8'))
        w = m.get_waypoint(carla.Location(*args['position']))
        speed = args['speed']
        plan = agent._generate_lane_change_path(w,args['direction'],speed*args['same'],
                   speed*args['other'],speed*args['change'],False,1,2.)
        d = 0.
        x = w
        while d < max(.1,speed*args['same']):
            y = x.next(2.)[0]
            d += x.transform.location.distance(y.transform.location)
            x = y
        x = x.next(max(.1,speed*args['change']))[0]
        neighbor = x.get_left_lane()
        scenario = json.loads(gzip.decompress((OUT/(key+'.json.gz')).read_bytes()))
        spawn = m.get_waypoint(carla.Location(*scenario['actors'][1][1][:3]))
        planner = NS(_sampling_radius=2.,_waypoints_queue=deque([(spawn,RoadOption.LANEFOLLOW)],maxlen=10000))
        state = random.getstate()
        random.seed(0)
        try:
            LocalPlanner._compute_next_waypoints(planner,100)
        finally:
            random.setstate(state)
        local = min((pt for pt,_ in planner._waypoints_queue),key=lambda pt:pt.transform.location.distance(w.transform.location))
        results[key] = dict(**args,carla_nodes=len(plan),start=[w.road_id,w.lane_id],
                            change_lane=[x.road_id,x.lane_id],left=[neighbor.road_id,neighbor.lane_id,str(neighbor.lane_type)] if neighbor else None,
                            nearest_local_planner=[local.road_id,local.lane_id,local.transform.location.distance(w.transform.location)])
    (DOC/('behavior_cutin_'+town+'.json')).write_text(json.dumps(results,indent=2),encoding='utf8')
