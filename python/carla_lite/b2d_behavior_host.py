"""Host services for Bench2Drive atoms, including optional native traffic drives."""
from copy import deepcopy
import math
from types import SimpleNamespace as NS
import numpy as np
from .b2d_native import _Walker, _Vec, _pose, _World, _location, _Transform
from .scenarios import SIZES


def transform(row):
    return _pose(_location(row[:3]), *map(math.radians, row[3:6]))


def coords(v):
    return v.x, v.y, v.z


class Waypoint:
    lane_type = 'Driving'

    def __init__(self, row, world, path=None, index=0):
        self.transform = transform(row)
        self.road_id, self.lane_id, self.s, self.lane_width, self.junction_id = row[6:]
        self.is_junction = self.junction_id >= 0
        self.world, self.path, self.index = world, path, index

    def get_junction(self): return NS(id=self.junction_id) if self.is_junction else None

    def next(self, distance):
        if self.path is None:
            return self.world.get_waypoint(self.transform.location).next(distance)
        arc = self.world.arc[id(self.path)]
        if distance == 0: return [self]
        target = arc[self.index] + distance
        if target < -1e-3 or target > arc[-1]+1e-3:
            # A final next(1 m) through a junction boundary can be shorter
            # than 1 m in Euclidean length on a tight bend.
            end = 0 if distance < 0 else len(arc)-1
            if abs(distance)==1 and self.index != end and self.path[end].is_junction:
                return [self.path[end]]
            return []
        j = min(len(arc)-1,int(arc.searchsorted(target)))
        if j and target-arc[j-1] < arc[j]-target: j -= 1
        j = max(self.index+1,j) if distance>0 else min(j,self.index-1)
        return [self.path[j]] if 0 <= j < len(self.path) else []

    def previous(self, distance): return self.next(-distance)

    def side(self, sign):
        p, d = self.transform.location, self.transform.get_right_vector()
        w = self.world.get_waypoint(_Vec(*(a+sign*self.lane_width*b for a,b in zip(coords(p),coords(d)))))
        if w.road_id != self.road_id or w.lane_id != self.lane_id:
            return w

    def get_left_lane(self): return self.side(-1)
    def get_right_lane(self): return self.side(1)


class Signal:
    def __init__(self, info):
        self.info = info
        self.state = {'Green':2,'Yellow':1,'Red':0}.get(str(info.get('phase')),0)
        self.green, self.red, self.yellow = 10.,10.,3.
        self.controlled = False

    def get_elapsed_time(self): return 0.
    def get_state(self): return self.state
    def set_state(self, state): self.state, self.controlled = state, True
    def get_green_time(self): return self.green
    def get_red_time(self): return self.red
    def get_yellow_time(self): return self.yellow
    def set_green_time(self, value): self.green = value
    def set_red_time(self, value): self.red = value
    def set_yellow_time(self, value): self.yellow = value

    def row(self):
        p = self.info
        return (*p['stop_xyz'],p['stop_yaw'],0.,0.,.2,p['half_width'],6,self.state)


def control(throttle=0.,steer=0.,brake=0.,hand_brake=False,**kw):
    return NS(throttle=throttle,steer=steer,brake=brake,hand_brake=hand_brake,**kw)


def category(model):
    if model.startswith('walker'): return 2
    if any(k in model for k in ('crossbike','century','omafiets','bike','bicycle')): return 3
    if model.startswith('static.'): return 4
    return 1


class Vehicle(_Walker):
    def __init__(self, world, number, model, pose):
        super().__init__(number, pose)
        self.world, self.type_id, self.kind = world, model, category(model)
        self.enabled, self.is_alive = True, True
        self.path, self.target, self.door, self.sensor = [], 0., None, None
        self.cursor, self.v = 0, _Vec()
        self.size = SIZES[self.kind]
        if any(k in model for k in ('truck','ambulance','bus')):
            self.size = SIZES[5]
        if self.kind == 4:
            self.size = (.23,.23) if 'cone' in model else (.55,.55)
        self.bounding_box = NS(extent=_Vec(*self.size,.8))
        if self.kind != 2:
            self.control = control()

    def get_velocity(self):
        # LibCarla Vector3D.Length is a three-dimensional float32 norm.
        # CDP.get_velocity separately uses planar speed.
        if not getattr(self,"_has_body_velocity",False):
            # Snapshot-only callers may provide speed without a rigid body.
            return NS(**vars(self.v),length=lambda:self.speed)
        x,y,z=map(np.float32,coords(self.v))
        return NS(**vars(self.v),length=lambda:float(np.sqrt(x*x+y*y+z*z)))

    def get_speed_limit(self): return self.world.limit
    def get_world(self): return self.world
    def open_door(self, door): self.door = door
    def set_target_angular_velocity(self, v): pass
    def set_target_velocity(self, v):
        if getattr(self,"bicycle",False):
            self.velocity_request = v
        else:
            self.target = math.hypot(v.x,v.y)
    def enable_constant_velocity(self, v): self.set_target_velocity(v)
    def disable_constant_velocity(self): self.target = 0.

    def set_autopilot(self, enabled, *args):
        self.autopilot=bool(enabled)
        self.target = self.get_speed_limit()/3.6 if enabled else 0.

    def plan(self, nodes, offset=0.):
        self.path = []
        self.cursor = 0
        for w,_ in nodes:
            t = w.transform
            p = t.location
            if offset:
                p = _Vec(*(a+offset*b for a,b in zip(coords(p),coords(t.get_right_vector()))))
            self.path.append(p)
        self.following = bool(self.path)

    def apply_control(self, value):
        super().apply_control(value)
        if self.kind != 2:
            if hasattr(value,'target'):
                self.target = value.target
            elif value.hand_brake or value.brake > 0:
                self.target = 0.
            elif value.throttle > 0 and self.target == 0:
                self.target = min(self.speed + .2, self.get_speed_limit()/3.6)
            elif value.throttle == 0:
                self.target = 0.

    def advance(self, dt):
        if not self.enabled or not self.is_alive: return
        start = p = self.get_location()
        if self.kind == 2:
            super().advance(dt)
            p = self.get_location()
        else:
            remaining = self.target * dt
            while remaining > 0 and self.cursor < len(self.path):
                q = self.path[self.cursor]
                dist = q.distance(p)
                if dist <= remaining:
                    p = q
                    self.cursor += 1
                    remaining -= dist
                else:
                    p = _Vec(*(a+(b-a)*remaining/dist for a,b in zip(coords(p),coords(q))))
                    remaining = 0
            if remaining > 0 and not self.path:
                f = self.transform.get_forward_vector()
                p = _Vec(*(a+remaining*b for a,b in zip(coords(p),coords(f))))
            self.set_location(p)
        self.v = _Vec(*((b-a)/dt for a,b in zip(coords(start),coords(p))))
        self.speed = math.hypot(self.v.x,self.v.y)
        if self.speed > .001 and self.kind != 2:
            self.transform.rotation.yaw = math.degrees(math.atan2(self.v.y,self.v.x))

    def write(self, row):
        p = self.get_location()
        if not self.is_alive or p.z < self.world.floor-30: return
        a = math.radians(self.transform.rotation.yaw)
        row[:] = (*coords(p),math.atan2(math.sin(a),math.cos(a)),self.v.x,self.v.y,*self.size,self.kind,0)


class ConstructionProp(Vehicle):
    """A PropFactory component. ActorTransformSetter reads the previous snapshot."""
    def __init__(self,world,number,model,pose):
        super().__init__(world,number,model,pose)
        self.pending_pose=None
        self.enabled=False

    def set_transform(self,value):
        self.pending_pose=deepcopy(value)

    def advance(self,dt):
        # The native solver publishes pose and velocity before the tree.
        # The non-physical tree harness only needs the staged teleport.
        if self.pending_pose is not None:
            self.transform,self.pending_pose=self.pending_pose,None


class _WalkerPose(_Transform):
    """KeepVelocity reads the published actor transform through the data provider."""
    def get_forward_vector(self):
        from .road_sdk import directions
        r = self.rotation
        return _Vec(*directions(math.degrees(r.pitch), r.yaw, math.degrees(r.roll))[:3])


class Pedestrian(Vehicle):
    """Snapshot boundary for the four original walker scenarios.

    Pose is at the capsule center. Serialized collision geometry supplies
    dimensions, not physical hit events. A setter becomes visible to getters
    at the next snapshot, as in CARLA's EpisodeState.
    """
    def __init__(self, world, number, model, pose):
        super().__init__(world, number, model, pose)
        from .decision_walkers import capsule
        self.capsule = capsule(model)
        radius, height = self.capsule
        self.size = radius, radius
        self.bounding_box = NS(extent=_Vec(radius, radius, height), location=_Vec())
        self.pending_pose = None
        self.previous_xyz = None
        self.ground = None

    def set_transform(self, value):
        # ActorTransformSetter.update checks actor.get_location() immediately.
        # Returning the new pose here fires all three setters in a single tick.
        self.pending_pose = deepcopy(value)

    def advance(self, dt):
        if not self.is_alive:
            return
        if self.pending_pose is not None:
            old = coords(self.get_location())
            self.transform, self.pending_pose = self.pending_pose, None
            self.previous_xyz = None
            self.speed, self.v = 0., _Vec()
            if self.ground is not None:
                r = self.transform.rotation
                xyz, angles = self.ground.place(coords(self.get_location()),
                                               (math.degrees(r.pitch),r.yaw,math.degrees(r.roll)),old)
                r.pitch,r.yaw,r.roll = math.radians(angles[0]),angles[1],math.radians(angles[2])
                self.transform = _WalkerPose(_Vec(*xyz),r)
            return
        if not self.enabled:
            return
        from .decision_walkers import walking_step
        p = self.get_location()
        self.previous_xyz = coords(p)
        d = self.control.direction
        # WalkerControl supplies planar input. A physical host resolves the
        # displacement in the same PxScene as the vehicles before publishing.
        if self.ground is not None:
            pos, velocity = self.ground.advance(self.previous_xyz, coords(d), self.control.speed,
                                                dt, self.transform.rotation.yaw)
            self.v = _Vec(*velocity)
            self._has_body_velocity = True
            self.speed = math.hypot(self.v.x, self.v.y)
            self.set_location(_Vec(*pos))
            if len(self.ground.state)>11:
                self.transform.rotation.yaw = float(self.ground.state[11])
            return
        v, delta = walking_step(self.type_id, (self.v.x, self.v.y), (d.x, d.y),
                                self.control.speed, dt)
        self.speed = math.hypot(*v)
        self.v = _Vec(*v, 0.)
        self.set_location(p + _Vec(*delta, 0.))


class Agent:
    """Only the lane-change plan is upstream. Lateral PID and TM are not available here."""
    def __init__(self, vehicle, target_speed=20., opt_dict=None, map_inst=None, grp_inst=None):
        self._vehicle, self._map = vehicle, map_inst
        self._sampling_resolution = 2.
        self.offset = (opt_dict or {}).get('offset',0.)
        self.set_target_speed(target_speed)
        self.set_global_plan(map_inst.forward(vehicle.get_location()))

    def trace_route(self, a, b):
        return self._map.trace_route(a.transform.location,b.transform.location)

    def set_global_plan(self, nodes): self._vehicle.plan(nodes,self.offset)
    def set_target_speed(self, kmh): self.target = max(kmh / 3.6,0.)
    def run_step(self): return control(target=self.target)
    def done(self): return self._vehicle.cursor >= len(self._vehicle.path)
    def destroy_sensor(self): pass


class Sensor:
    def listen(self, fn): self.callback = fn
    def stop(self): self.callback = None
    destroy = stop


class Host(_World):
    def freezer_signals(self, rows):
        """Preserve the identity of controlled lights lost by the [N,10] tensor.

        The offline exporter creates one Lamp per stop waypoint. In
        OppositeVehicleRunningRedLight._initialize_actors the unique green
        actor is get_closest_traffic_light's selection over ALL stop waypoints.
        Its other stop references belong to that same actor. Only apply this
        correction to the exact cached single-freezer command, never to sensor
        rows or independent controllers.
        """
        live = [(i, l) for i, l in enumerate(self.lamps) if l.controlled]
        if len(live) != len(rows):
            raise ValueError("Freezer rows and controlled lamp registry disagree")
        commands = {i: l.state for i, l in live}
        ego_signal = None
        if self._ego_freezer and commands == self._ego_freezer:
            ego_signal = next(str(l.info["id"]) for i, l in live if commands[i] == 2)
        phases = {}
        for row, (i, lamp) in zip(rows, live):
            sid = str(lamp.info["id"])
            if row[8] != 6 or row[9] != commands[i]:
                raise ValueError("Freezer row does not match source command")
            if sid == ego_signal:
                row[9] = 2
            if sid in phases and phases[sid] != row[9]:
                raise ValueError(f"Conflicting phases for signal {sid}")
            phases[sid] = int(row[9])
        return phases

    def __init__(self, data, seed):
        super().__init__(seed,None)
        # ScenarioRunner imports numpy.random separately from CDP._rng.
        # Retain the local seed when the provider is rebound to fleet selection.
        self.numpy_random = self.rng
        self.map = self
        self.paths = []
        self.cdp_routes=data.get("cdp_routes",{})
        self.arc = {}
        self.floor = min(w[2] for w in data['route'])
        self.limit = 30.
        self.lamps = [Signal(l) for l in data['lights']]
        self.spawn_check = None
        self.flow_factory = None
        self.bike_factory = None
        self._bicycle_creator = None
        self.drives = {}
        self.invading_cones = data.get("scenario") == "InvadingTurn"
        self.has_props = self.invading_cones or any(
            name.startswith("static.prop.") for name, _, _ in data["actors"][1:])
        self.spawn_blocks = []
        self._ego_freezer = None
        if data.get("scenario") == "OppositeVehicleRunningRedLight":
            def freezers(node):
                if node[0] == "TrafficLightFreezer":
                    yield node[1][0]["pairs"]
                for child in node[3]:
                    yield from freezers(child)
            groups = list(freezers(data["tree"]))
            if len(groups) == 1:
                phases = {ref["lamp"]: phase for ref, phase in groups[0]}
                if (len(phases) == len(groups[0]) and set(phases.values()) == {0, 2}
                        and list(phases.values()).count(2) == 1):
                    self._ego_freezer = phases
        for values in [data['route'], *data['paths']]:
            if not values: continue
            path = []
            path.extend(Waypoint(w,self,path,i) for i,w in enumerate(values))
            self.paths.append((np.asarray(values)[:,:3].copy(),path))
            ds = np.linalg.norm(np.diff(self.paths[-1][0],axis=0),axis=1)
            self.arc[id(path)] = np.r_[0.,np.cumsum(ds)]
        self.xyz = np.concatenate([a for a,p in self.paths])
        self.flat = [w for a,p in self.paths for w in p]
        from .decision_lights import initial_lights
        for slot,(model, tf, alive) in enumerate(data['actors']):
            # Legacy cached requests omit CDP keyword arguments. Preserve
            # the upstream special_type even without the blueprint library.
            request={}
            if slot==1 and data.get("scenario")=="YieldToEmergencyVehicle":
                from .b2d_spawn_init import _init
                request=_init(data["scenario"]).request
            actor = self.request_new_actor(model, transform(tf), **request)
            if slot and actor.kind==1:
                actor.set_light_state(initial_lights(data.get("route_id"),slot,actor.type_id,
                                      scenario=data.get("scenario"),previous=actor.get_light_state()))
            actor.is_alive = alive
            if isinstance(actor, Pedestrian):
                # _replace_walker disables the underground replacement until
                # ActorTransformSetter sees the requested transform.
                actor.set_simulate_physics(False)

    def get_waypoint(self, pos, *args, **kw):
        d = self.xyz - coords(pos)
        sq = np.einsum('ij,ij->i',d,d)
        # Overlapping GRP traces can share nodes but the shorter one ends in
        # the middle of a lane. Prefer the longest continuation on a tie.
        near = np.flatnonzero(sq <= sq.min()+1.e-6)
        return max((self.flat[i] for i in near),key=lambda w:len(w.path)-w.index)

    def forward(self, pos):
        w = self.get_waypoint(pos)
        return [(v,None) for v in w.path[w.index:]]

    def trace_route(self, a, b):
        # ScenarioRunner CDP owns a separate 2 m GlobalRoutePlanner. Only
        # exact original source/sink calls use it. Preserve its endpoints,
        # including waypoints just past the requested location.
        cached=self.cdp_routes.get((coords(a),coords(b)))
        if cached is not None:
            return [(Waypoint(row,self),option) for row,option in cached]
        best, nodes = math.inf, []
        for xyz,path in self.paths:
            d, e = xyz - coords(a), xyz - coords(b)
            s, t = np.einsum('ij,ij->i',d,d), np.einsum('ij,ij->i',e,e)
            i, j = s.argmin(), t.argmin()
            cost = s[i]+t[j]
            if cost < best and i < j:
                best, nodes = cost, [(w,None) for w in path[i:j+1]]
        return nodes

    def get_client(self): return self
    def remove_actor_by_id(self,key):
        if key in self.drives: self.drives[key].destroy()
        else: super().remove_actor_by_id(key)
    def get_map(self, *args): return self
    def get_trafficmanager(self,*args): return self
    def get_traffic_manager_port(self): return 0
    def get_global_route_planner(self): return self
    def get_blueprint_library(self): return self
    def find(self, key): return key

    def request_new_actor(self, model, pose, *args, **kw):
        key = len(self.actors)
        if model == "*constructioncone*" and self.invading_cones:
            # CDP's filter has exactly one matching PropFactory definition.
            # The cache already contains the subsequent underground transform.
            from .decision_props import CONE
            model = CONE
        # BicycleFlow._spawn_actor is a single CDP request, not a TM batch.
        # Static HazardAtSideLane bikes already have their exact model/paint
        # draws consumed by b2d_spawn_init.prepare before Host construction.
        bicycle = (model == "vehicle.*" and kw.get("rolename") == "scenario no lights"
                   and kw.get("attribute_filter") == {"base_type": "bicycle"}
                   and kw.get("tick") is False)
        if bicycle:
            from .b2d_blueprints import scenario_creator
            from .fleet_models import catalog
            # ScenarioRuntime binds the shared CDP RNG *after* Host.__init__.
            # Preserve library order and all bicycle models, even without a
            # native drive. CDP chooses paint before the occupancy query.
            if self._bicycle_creator is None:
                self._bicycle_creator = scenario_creator(catalog()["catalog"]["catalog"], self.rng)
            bp = self._bicycle_creator(model, rolename=kw["rolename"],
                                       attribute_filter=kw["attribute_filter"])
            model = bp.id
            actor = Vehicle(self, key, model, pose)
            actor.color = bp.color
            if self.bike_factory is not None:
                self.bike_factory(actor,key,True)
        else:
            actor = self.flow_factory(key,model,pose,kw) if self.flow_factory else None
        if actor is None:
            cls=(Pedestrian if model.startswith('walker') else
                 ConstructionProp if self.has_props and model.startswith('static.prop.') else Vehicle)
            actor = cls(self,key,model,pose)
        if self.spawn_check is not None and actor.kind in (1,3):
            # Only live requests pass here. The cached scenario actors are
            # constructed before the single-car physics scene has been reset.
            obstacle = self.spawn_check(actor)
            if obstacle:
                self.spawn_blocks.append(dict(time=self.t,model=model,blocker=obstacle,
                                              xyz=coords(actor.get_location())))
                return None
        if bicycle and self.bike_factory is None:
            # BenchWorld.occupied and SpawnChecks._row already add CDP's Z
            # offset for the query. Only now lift the successful proxy's copy.
            from .bench_world import vehicle_spawn_offset
            p = actor.get_location()
            p.z = float(np.float32(p.z + vehicle_spawn_offset()))
        actor.special_type=(kw.get("attribute_filter") or {}).get("special_type")
        self.actors[key] = actor
        if hasattr(actor,'scenario_id'):
            self.drives[actor.id]=actor
        return actor

    def spawn_actor(self, name, pose, attach_to):
        if name != 'sensor.other.collision': raise NotImplementedError(name)
        attach_to.sensor = Sensor()
        return attach_to.sensor

    def set_path(self, actor, goals):
        route=self.trace_route(actor.get_location(),goals[-1])
        if actor.id in self.drives:
            actor.track(NS(path=[wp for wp,_ in route],index=-1))
            actor.tm_import_path=[coords(p) for p in goals]
        else: actor.plan(route)
    def set_desired_speed(self, actor, kmh):
        actor.target = kmh/3.6
        actor.desired_kmh = kmh
    def vehicle_percentage_speed_difference(self, actor, pct): actor.target = self.limit*(1-pct/100.)/3.6
    def update_vehicle_lights(self,actor,automatic):
        actor.auto_lights=bool(automatic)
        if not automatic:actor.tm_lights_unknown=False
    def ignore_lights_percentage(self,a,v): a.ignore_lights=v
    def ignore_signs_percentage(self,a,v): a.ignore_signs=v
    def ignore_vehicles_percentage(self,a,v): a.ignore_vehicles=v
    def distance_to_leading_vehicle(self,a,v): a.lead_distance=v
    def auto_lane_change(self,*args):pass
    force_lane_change = auto_lane_change
