"""Per-route, serverless Bench2Drive actor, traffic and criterion clock.

The native-coordinate stream can be driven by an external state provider.
Physical stepping additionally requires the matching cooked world. Never
substitute the Town01 test fixture for a different route.
"""
import math
import ast
import hashlib
from contextlib import contextmanager
from functools import lru_cache
import numpy as np

from .b2d_behavior import ScenarioRuntime
from .b2d_background import BackgroundTraffic
from .b2d_map_assets import load_route_assets
from .b2d_criteria_map import build_criteria, update_signals
from .mini_episode import ActorRegistry, COLLISIONS
from .b2d_native import SOURCE_ROOT
from .fleet_spawn import spawn_z


@lru_cache(maxsize=1)
def vehicle_spawn_offset():
    raw=(SOURCE_ROOT/'scenariomanager/carla_data_provider.py').read_bytes()
    if hashlib.sha256(raw).hexdigest()!='672f7ca4d3e919b2432e4ac54093306043f80c04be2a04d1936770d89465f46b':
        raise ValueError('Unexpected CARLA data provider')
    fn=next(n for n in ast.walk(ast.parse(raw)) if isinstance(n,ast.FunctionDef) and n.name=='request_new_actor')
    expr=next(n.value for n in ast.walk(fn) if isinstance(n,ast.Assign) and
              getattr(n.targets[0],'id',None)=='z_offset')
    # The vehicle branch of the original non-prop spawn adjustment.
    return float(ast.literal_eval(expr.body))


class BenchWorld:
    """Use observe() for supplied snapshots or reset()/step() for a matching PhysX scene."""
    dt=.05
    background_slots=128

    @classmethod
    @contextmanager
    def physical_route(cls,route_id,*,previous_origin_cm=(0,0,0),**options):
        """Own the shared Drive4W scene, original traffic stages and light clock."""
        from .mini import MKZWorld
        with MKZWorld(route_id=route_id,fleet=True,previous_origin_cm=previous_origin_cm) as world:
            host=cls(route_id,world=world,**options)
            try:
                yield host
            finally:
                host.closed=True
                host.traffic._carla_road=None
                host.clock.close()
                host.traffic.tm.close()

    def __init__(self,route_id,*,world=None,seed=0,background=True,stop_on_collision=True,
                 collision_snapshot='before_tick',minimum_speed=None,use_component_boxes=False,
                 route_timing=True,light_registry=None,setup_ticks=0,multi_model=None,hybrid=None,
                 initial_models=None,scenario_drives=None,decision_timing=False,parked_radius=56.,
                 replay_applied=False,native_lane_criteria=False,vehicle_order=None):
        self.assets=load_route_assets(route_id)
        self.vehicle_order=tuple(vehicle_order) if vehicle_order is not None else None
        self.decision_timing=bool(decision_timing)
        if replay_applied and not self.decision_timing:
            raise ValueError("Applied-control replay requires immediate decision timing")
        self.replay_applied=bool(replay_applied)
        self.parked_radius=float(parked_radius)
        if not 0<self.parked_radius<=512.:raise ValueError("Invalid parked vehicle observation radius")
        self.parked=None
        if self.decision_timing and world is None:
            raise ValueError("Decision timing requires a physical world")
        if world is not None and (getattr(world,'route_id',None)!=self.assets.id or
                                  not world.collision_sensor or world.dt!=self.dt or
                                  not np.array_equal(world.route,self.assets.route)):
            raise ValueError('Need collision-enabled world with this exact road, spawn and geometry')
        if collision_snapshot not in ('before_tick','after_tick'):
            raise ValueError('Unsupported collision callback ordering')
        self.world=world
        self.fleet=None
        self.clock=None
        if getattr(world,'fleet',False):
            from .fleet import Fleet
            self.fleet=Fleet(world)
        self.seed=seed
        self.route_timing=bool(route_timing and self.fleet is not None)
        if multi_model is None:
            multi_model=self.route_timing and background and hasattr(world.physics.lib,'px_fleet_register')
        self.multi_model=bool(multi_model and background)
        if scenario_drives is None:
            scenario_drives=self.multi_model and hasattr(world.physics.lib,'px_fleet_constant')
        if scenario_drives and not self.multi_model:
            raise ValueError('Scenario drives require the measured vehicle library')
        self.scenario_drives=scenario_drives
        self.initial_models=dict(initial_models or {})
        if self.initial_models and not self.multi_model:
            raise ValueError('Explicit initial blueprint IDs require a multi-model fleet')
        self.hybrid=bool(self.multi_model if hybrid is None else hybrid and background)
        if (self.multi_model or self.hybrid) and not self.route_timing:
            raise ValueError('Fleet model selection and hybrid physics require a timed native scene')
        if type(setup_ticks) is not int or not 0<=setup_ticks<=100:
            raise ValueError('Invalid number of neutral setup ticks')
        self.settle_ticks=max(13,setup_ticks) if self.route_timing else 13
        self.light_registry=light_registry
        if self.route_timing and light_registry is None:
            from .b2d_map_assets import ROOT
            path=ROOT/'stock_signals.json'
            if path.is_file():self.light_registry=path
        self.background=background
        self.stop_on_collision=stop_on_collision
        self.collision_snapshot=collision_snapshot
        self.options=dict(minimum_speed=background if minimum_speed is None else minimum_speed,
                          use_component_boxes=use_component_boxes or self.fleet is not None,
                          native_lane_criteria=native_lane_criteria)
        self._new()

    def _new(self):
        a=self.assets
        road=None
        if self.parked is not None:
            self.parked.clear()
            self.parked=None
        if self.clock is not None:
            self.clock.close()
        if hasattr(self,'traffic'):
            # The previous BA has cyclic references to its host. Detach the
            # full town now and reuse it only for this same route's reset.
            road,self.traffic._carla_road=self.traffic._carla_road,None
            self.traffic.tm.close()
        selection=None
        selection_gaps=set()
        if self.multi_model:
            from .fleet_models import selector
            selection=selector(a.town,selection_gaps,vehicle_order=self.vehicle_order)
        self.runtime=ScenarioRuntime(a.id,a.route,self.seed,anchors=a.anchors,
                                     provider_rng=selection.rng if selection else None,
                                     vehicle_order=self.vehicle_order)
        self.walkers={}
        if self.decision_timing and self.fleet is not None:
            from .fleet_walker import bind as bind_ground
            self.walkers=bind_ground(self.runtime,self.world.physics)
        self.bike_drives=False
        if self.decision_timing and self.scenario_drives:
            from .decision_bicycles import SCENARIOS as bike_scenarios
            if self.runtime.name in bike_scenarios:
                self.fleet.enable_bikes()
                self.bike_drives=True
        self.spawn_checks=None
        if self.multi_model and hasattr(self.world.physics.lib,'px_fleet_spawn_overlap'):
            from .fleet_spawn import SpawnChecks
            self.spawn_checks=SpawnChecks(self.fleet,vehicle_spawn_offset())
        if self.decision_timing:
            self.runtime.defer_ego_control(replay_applied=self.replay_applied)
            # Synchronous CDP.request_new_actor ticks once per actor (hero
            # included). RouteScenario._spawn_ego_vehicle ticks once more.
            # RouteScenario and its child each tick in BasicScenario.__init__.
            self.settle_ticks=max(self.settle_ticks,len(self.runtime.world.actors)+3)
        self.traffic=BackgroundTraffic(self.runtime,spawn=self.background,fleet=self.fleet is not None,
                                       blueprints=selection,hybrid=self.hybrid,initial_models=self.initial_models,
                                       spawn_blocker=self.spawn_checks,defer_initial=self.spawn_checks is not None,
                                       route_timing=self.route_timing,
                                       supported=self.fleet.supported if self.fleet else None)
        self.traffic._carla_road=road
        self.traffic.gaps.update(selection_gaps)
        self.traffic.tm.collect_diagnostics=not self.decision_timing
        if self.traffic.tm.light_stage:
            from .decision_weather import weather_for
            weather=weather_for(a.id)
            if weather is not None:
                keys=("sun_altitude_angle","precipitation","fog_density")
                values=[weather[k] for k in keys]
                # The benchmark uses -1 for all three entries on some routes.
                # Do not substitute a hand-picked value or assume daylight.
                if values!=[-1.]*3:self.traffic.tm.light_weather[:]=values
        sim=self.runtime.world
        sim.town=a.town
        sim.tm_graph=self.traffic.road_graph
        if self.decision_timing and self.scenario_drives:
            from .decision_native_agent import AgentMap
            sim.agent_map=AgentMap(sim,self.traffic)
        self.drive_agent=None
        self.oncoming=()
        if self.bike_drives:
            from .decision_bicycles import bind
            bind(self.runtime)
        if self.scenario_drives:
            from .b2d_drive_agent import SCENARIOS, bind
            parking_cut=self.runtime.name=='ParkingCutIn'
            if self.runtime.name in SCENARIOS or parking_cut:
                from .fleet_models import catalog
                if parking_cut:
                    from .b2d_parking_agent import bind
                # Only assign a physical slot if the actual selected blueprint
                # has a measured Drive4W definition and this route has a plan.
                candidates=[(k,v) for k,v in sim.actors.items()
                            if k and v.is_alive and v.kind==1]
                if (len(candidates)==1+parking_cut and
                        all(v.type_id in catalog()['models'] for _,v in candidates)):
                    self.drive_agent=bind(self.runtime)
                    if self.drive_agent is not None:
                        if self.drive_agent is not candidates[-1][1]:
                            raise ValueError('Agent owns the wrong scenario actor')
                        for key,actor in candidates:
                            self.traffic._model_box(actor)
                            actor.scenario_id=key
                            actor.id=(1<<20)+key
                            actor.parked=actor is not self.drive_agent
                            actor.observed=False
                            sim.drives[actor.id]=actor
                        if len(sim.actors)==1+len(candidates):
                            self.runtime.gaps=[g for g in self.runtime.gaps if g not in (
                                'nominal_actor_extents','kinematic_npcs_without_tm_or_contact_solver')]
                if self.drive_agent is None:
                    self.traffic.gaps.add('scenario_agent_missing_model_or_plan')
            # The CDP filter is equal for all three atoms. Identity selects the
            # controller without changing the shared model/colour RNG sequence.
            tm_filters=[n._attribute_filter for n in self.runtime.tree.iterate()
                        if type(n).__name__=='ActorFlow']
            if self.decision_timing:
                from .decision_oncoming import bind
                self.oncoming=bind(self.runtime)
            def create_flow(key,model,pose,kwargs):
                if any(kwargs.get('attribute_filter') is f for f in tm_filters):
                    return self.traffic.create_flow(key,model,pose,kwargs)
                if any(kwargs.get('attribute_filter') is f for f in self.oncoming):
                    actor=self.traffic.create_flow(key,model,pose,kwargs)
                    if actor is None:raise ValueError('Unrecognised BasicAgent flow request')
                    actor.oncoming=actor.drive_agent=True
                    actor.auto_lights=False
                    return actor
            sim.flow_factory=create_flow
            if (tm_filters or self.oncoming) and not any(type(n).__name__ in (
                    'BicycleFlow','BasicAgentBehavior','CutIn','ChangeAutoPilot','KeepVelocity',
                    'ConstantVelocityAgentBehavior','AdaptiveConstantVelocityAgentBehavior',
                    'SyncArrivalWithAgent') for n in self.runtime.tree.iterate()):
                self.runtime.gaps=[g for g in self.runtime.gaps if g!='kinematic_npcs_without_tm_or_contact_solver']
            if (self.runtime.name in ('Accident','AccidentTwoWays','ParkedObstacle','ParkingExit',
                                     'ParkedObstacleTwoWays','VehicleOpensDoorTwoWays',
                                     'BlockedIntersection','StaticCutIn') or
                    self.decision_timing and self.runtime.name in ('HighwayCutIn','ParkingCrossingPedestrian')):
                from .fleet_models import catalog
                name=self.runtime.name
                if name=='StaticCutIn':
                    from .b2d_spawn_init import _init
                    moving=_init(name)._back_vehicles+1
                for key,actor in sim.actors.items():
                    if not key or not actor.is_alive or actor.kind!=1: continue
                    is_cut_in=name=='HighwayCutIn' or (name=='StaticCutIn' and key==moving)
                    if is_cut_in and not self.decision_timing: continue
                    if actor.type_id not in catalog()['models']:
                        self.traffic.gaps.add('unmeasured_parked_vehicle')
                        continue
                    self.traffic._model_box(actor)
                    if name=="ParkingCrossingPedestrian":
                        from .decision_walker_spawn import bind as bind_walker
                        bind_walker(self.runtime)
                    if self.runtime.name=='VehicleOpensDoorTwoWays':
                        from .b2d_spawn_init import place_door_car
                        row=getattr(self.traffic.sources,'data',{}).get('parked_wp')
                        if row:
                            self.runtime.door_spawn={key:tuple(row[:6])}
                            place_door_car(self.runtime,actor,row)
                        else: self.traffic.gaps.add('parked_waypoint_not_exported')
                    actor.scenario_id=key
                    actor.id=(1<<20)+key
                    actor.parking_traffic=name=='ParkingExit' and key==3
                    actor.parked=not (actor.parking_traffic or is_cut_in)
                    if actor.parking_traffic:
                        from .b2d_spawn_init import _init
                        sim.update_vehicle_lights(actor,_init(name).side_lights)
                        actor.network=True
                        actor.lane_offset=0.
                        actor.lead_distance=2.
                        actor.constant_velocity=None
                    actor.observed=False
                    actor.control.hand_brake=actor.parked and name!='BlockedIntersection'
                    sim.drives[actor.id]=actor
                if name=='ParkingExit':
                    from .b2d_spawn_init import place_parking_cars
                    parking=getattr(self.traffic.sources,'data',{}).get('parking')
                    if parking: place_parking_cars(self.runtime,parking)
                    else: self.traffic.gaps.add('parking_lanes_not_exported')
        if self.fleet is not None:
            from .b2d_lights import LightClock
            options={} if self.light_registry is None else dict(registry=self.light_registry)
            if self.route_timing:
                from .decision_signals import painted_stop_ids
                options["painted_stops"]=painted_stop_ids(a.town)
            if self.decision_timing and hasattr(self.world.physics.lib,"px_signal_overlaps"):
                options["physics"]=self.world.physics
            self.clock=LightClock(a,use_snapshot=False,**options)
            self.clock.bind(self.runtime)
            if self.decision_timing and self.scenario_drives and self.runtime.name in ("StaticCutIn","HighwayCutIn"):
                from .decision_native_agent import bind_cut_in
                self.drive_agent=bind_cut_in(self.runtime,self.clock)
        geometry=self.clock.trigger_bounds if self.clock else None
        stops=dict(placed_stops=self.clock.placed_stops,painted_stops=self.clock.painted_stops) if self.clock else {}
        if self.route_timing:stops['ego_half_length']=self.runtime.ego.bounding_box.extent.x
        self.criteria=build_criteria(a,dt=self.dt,light_bounds=geometry,**stops,**self.options)
        self.slots=ActorRegistry(self.world.bundle if self.world else None)
        self.slots.overlays=getattr(self.world,'overlay_labels',{})
        self.bg_indices={}
        self.frame=-1
        self.state=None
        self.output=None
        self.closed=False
        self.reason=None
        self.physical=False
        self.tm_stats=dict(hazard_actor_frames=0,emergency_actor_frames=0,ego_hazard_frames=0)
        self.scenario_contacts=[]
        self.gaps=set(self.runtime.gaps)-{'route_criteria_external'}
        self.door_scene=None
        if self.decision_timing and self.scenario_drives and self.runtime.name=="VehicleOpensDoorTwoWays":
            from .decision_doors import bind
            self.door_scene=bind(self)
            if self.door_scene is not None:
                self.gaps.discard("door_hinge_geometry_external")
                self.gaps.add("door_joint_runtime_unverified")
        self.props=None
        if sim.has_props and self.fleet is not None:
            from .decision_props import bind
            self.props=bind(self)
            if self.props is not None:
                self.gaps.discard("nominal_actor_extents")
                self.gaps.add("prop_box_from_cooked_mesh")
            else:
                self.gaps.add("scene_prop_proxies")
        if self.decision_timing and self.runtime.name=="DynamicObjectCrossing":
            from .decision_walker_spawn import bind as bind_walker, GAP
            if self.props is None or not bind_walker(self.runtime):
                self.gaps.add(GAP)
        if self.clock:
            self.gaps.discard('offline_signal_anchors_and_initial_phase')
            if self.clock.evidence['stop_effects_available']:
                if not self.clock.evidence['conflict_check_boxes']:
                    self.gaps.add('stop_cross_traffic_check_boxes_missing')
                if not self.clock.evidence['stop_callback_count']:
                    self.gaps.add('stop_callback_library_missing')
            if self.clock.evidence.get('unverified_order_ids'):
                self.gaps.add('unverified_light_controller_order')
            if not self.slots.overlays or len(self.slots.overlays)==self.world.extra_roads:
                from .decision_overlay_coverage import verified_empty,PUBLISHED,neighbor_distance
                file=PUBLISHED.parent/"overlays"/(str(a.id)+".json")
                proof=None if file.exists() else verified_empty(
                    a.id,a.town,getattr(self.world.physics,"base_manifest_sha256",None))
                if proof is None:self.gaps.add('no_environment_overlay')
                elif proof.unmatched_surfaces and (neighbor_distance(proof) or 0.)<=15.:
                    self.gaps.add('unmatched_neighbor_road_surfaces')
        if self.background and self.fleet is None:
            self.gaps.add('road_background_without_full_traffic_manager')
        self.start_pose=self.runtime.start_pose
        self.staged_parking=(hasattr(self.runtime,"parking_spawn") and self.route_timing and
                             hasattr(self.world.physics.lib,"px_fleet_setup_event"))
        # Each synchronous CDP.request_new_actor advances the world once.
        # A sign, even with simulation disabled, consumes a setup tick too.
        self.staged_roadside=(self.decision_timing and self.route_timing and
            hasattr(self.world.physics.lib,"px_fleet_setup_event") and (
                self.runtime.name in ('Accident','AccidentTwoWays','ParkedObstacle','ParkedObstacleTwoWays',
                                      'HazardAtSideLane','HazardAtSideLaneTwoWays','VehicleTurningRoute',
                                      'ParkingCrossingPedestrian')
                or hasattr(self.runtime,'door_spawn')))
        self.setup_positions=(self.runtime.parking_spawn if self.staged_parking
                              else getattr(self.runtime,'door_spawn',{}))
        if self.staged_parking:
            # The hero is originally requested at the GRP point. Only after
            # two more actors are created does ParkingExit move it sideways.
            self.start_pose=None
        self.speed_limits=None
        if self.route_timing:
            from .b2d_speed_limits import SpeedLimits
            self.speed_limits=SpeedLimits(a)
            if self.multi_model: self.traffic.speed_limits=self.speed_limits
            if self.speed_limits.evidence['missing_geometry']:
                self.gaps.add('missing_speed_trigger_geometry')

    def _sync_background(self,bg):
        # A recycled kinematic body would sweep across the whole map. Keep
        # departed slots empty for a solver frame so the native proxy is freed.
        reserved=set(self.bg_indices.values())
        live={k:v for k,v in self.bg_indices.items() if k in bg}
        for actor_id in bg:
            if actor_id in live:
                continue
            j=actor_id-1
            if j>=self.background_slots or j in reserved:
                j=next((s for s in range(self.background_slots) if s not in reserved),None)
            if j is None:
                raise RuntimeError('Too many simultaneous traffic bodies and retiring slots')
            live[actor_id]=j
            reserved.add(j)
        self.bg_indices=live

    def _publish(self,initial=False,*,walker_step=False):
        targets=self.output['actors']
        capsules=self.output.get("walker_capsules")
        if self.props is not None:
            if not walker_step:self.props.publish()
            # Reserve the scenario IDs for collision notifications, without
            # duplicating the component as a kinematic proxy in this scene.
            targets=targets.copy()
            targets[self.props.start:self.props.stop]=0
        if self.fleet is not None:
            if self.decision_timing:
                # Drive4W actors already live in this PxScene. Only scenario
                # props and walkers without physical vehicles need proxies.
                if not walker_step:self._stage_drives()
                if self.walkers and not initial:
                    if not walker_step:return
                    # ACharacter sweeps in TG_PrePhysics. Stage the new
                    # capsule targets without modifying the last observation.
                    targets=targets.copy()
                    capsules={}
                    for k,actor in self.walkers.items():
                        row=targets[self.background_slots+k]
                        row.fill(0.)
                        actor.write(row)
                        if row[8]:capsules[k]=actor.capsule
                last=0
                physical={a.scenario_id for a in self.runtime.world.drives.values()}
                for j in range(len(targets)-1,self.background_slots-1,-1):
                    k=j-self.background_slots+1
                    if targets[j,8] and k not in physical:
                        last=j+1
                        break
                if not initial and not last and not self._has_proxies:return
                self._has_proxies=bool(last)
                targets=targets[:max(1,last)]
            # Preserve scenario slot numbering while leaving all the background
            # proxy slots empty. A background actor has exactly one body.
            targets=targets.copy()
            targets[:self.background_slots]=0
            for a in self.runtime.world.drives.values():
                # Retain the criterion slot and blueprint, remove the duplicate
                # traffic box. The drive's convex shape reports the same slot.
                j=self.background_slots+a.scenario_id-1
                if j<len(targets):
                    targets[j]=0
            if not self.decision_timing:self._stage_drives()
        options={}
        if capsules:
            if self.fleet is None:targets=targets.copy()
            if hasattr(self.world.physics.lib,"px_traffic_capsules"):
                heights=np.zeros((1,len(targets)),np.float32)
                for k,(radius,half) in capsules.items():
                    j=self.background_slots+k
                    if targets[j,8]!=2 or targets[j,6]!=np.float32(radius):
                        raise ValueError("Walker capsule slot mismatch")
                    heights[0,j]=half
                options["walker_heights"]=heights
            else:
                self.gaps.add('legacy_walker_box')
                for k in capsules:
                    targets[self.background_slots+k,2]-=.9
        self.world.physics.set_traffic_targets(targets[None],[True] if initial else None,**options)

    def _stage_drives(self,initial=False):
        from .decision_accel import pack
        # ScenarioRunner stores disabled actors hundreds of metres below the
        # map until ActorTransformSetter or BatchActorTransformSetter fires.
        drives=[a for a in self.runtime.world.drives.values()
                if a.is_alive and (a.enabled or a is self.drive_agent)
                and a.get_location().z>=self.runtime.world.floor-30.]
        count=self.background_slots+max((a.scenario_id for a in drives),default=0)
        if self.decision_timing and not drives:
            # Trim trailing vacancies only. Do not renumber even one active
            # or retiring slot, as contact callbacks use its absolute index.
            count=max(self.bg_indices.values(),default=-1)+1
        batch=np.zeros((count,8),np.float32)
        slots=[None]*len(batch)
        requests=[]
        shift=self.traffic.ba._spawn_vertical_shift if self.route_timing else 0.
        packed=(pack is not None and not initial and self.decision_timing
                and all(self.traffic.actors[k].observed for k in self.bg_indices))
        if packed:
            requests=pack.stage_background(self.bg_indices,self.traffic.actors,self.traffic.tm.controls,slots,batch)
        for ident,j in (() if packed else self.bg_indices.items()):
            a=self.traffic.actors[ident]
            slots[j]=a
            p=a.get_location()
            u=(0.,0.,0.) if initial else self.traffic.tm.controls[ident]
            # _spawn_actors uses RequestNewBatchActors. Only the single-actor
            # path passes through CDP.request_new_actor's second adjustment.
            z=p.z
            if self.route_timing and not a.observed:
                z=spawn_z(z,shift,0. if a.batch_spawn else vehicle_spawn_offset())
            batch[j]=(ident,p.x,p.y,z,math.radians(a.transform.rotation.yaw),*u)
            if a.teleport is not None or a.velocity_request is not None:
                requests.append((j,a))
        # Each timed row already holds the complete request. Leave the
        # generic Fleet API's untimed spawn defaults unchanged.
        lift=0. if self.route_timing else None
        for a in drives:
            j=self.background_slots+a.scenario_id-1
            slots[j]=a
            p=a.get_location()
            # CDP adds its offset once. ActorFlow doesn't use BA's lift.
            # Door actors have already been repositioned via set_location.
            moved=a is self.drive_agent or self.runtime.name in (
                'VehicleOpensDoorTwoWays','BlockedIntersection','StaticCutIn','ParkingCutIn') or (
                self.runtime.name=='ParkingExit' and a.parked)
            dz=0. if moved else vehicle_spawn_offset()
            u=((a.control.steer,a.control.throttle,a.control.brake)
               if getattr(a,'drive_agent',False) else self.traffic.tm.controls.get(a.id,(0.,0.,0.)))
            z=spawn_z(p.z,0.,dz) if not a.observed else p.z
            batch[j]=(a.id,p.x,p.y,z,math.radians(a.transform.rotation.yaw),*u)
            if getattr(a,'velocity_request',None) is not None:requests.append((j,a))
            if initial and (self.staged_parking or self.staged_roadside) and a.scenario_id in self.setup_positions:
                x,y,z,yaw,_,_=self.setup_positions[a.scenario_id]
                batch[j,1:5]=x,y,spawn_z(z,0.,vehicle_spawn_offset()),math.radians(yaw)
        models=[a.type_id if a else None for a in slots] if self.multi_model else None
        rotations={}
        if self.multi_model and hasattr(self.world.physics.lib,'px_fleet_set_poses'):
            exact=hasattr(self.world.physics.lib,'px_fleet_set_rotators')
            angles=np.zeros((len(slots),3 if exact else 2),np.float32)
            for j,a in enumerate(slots):
                if a and not a.observed:
                    r=a.transform.rotation
                    pitch,yaw,roll=math.degrees(r.pitch),r.yaw,math.degrees(r.roll)
                    if initial and getattr(a,'scenario_id',None) in self.setup_positions:
                        yaw,pitch,roll=self.setup_positions[a.scenario_id][3:6]
                    angles[j]=(pitch,yaw,roll) if exact else (pitch,roll)
            rotations['rotators' if exact else 'tilt']=angles
        self.fleet.control(batch,initial=initial,lift=lift,models=models,**rotations)
        self.fleet.listen(((self.background_slots+a.scenario_id-1,a.id) for a in drives
                           if a.sensor and a.sensor.callback),initial=initial)
        # ActorTransformSetter leaves the visible chassis kinematic until
        # the next world snapshot confirms its location, independently of TM.
        if self.hybrid or self.drive_agent is not None:
            from .fleet_hybrid import apply
            apply(self.fleet,slots)
        for j,a in requests:
            self.fleet.request(j,a)
            a.teleport=a.velocity_request=None
        for a in drives:
            j=self.background_slots+a.scenario_id-1
            if getattr(a,'bicycle',False):
                self.fleet.handbrake(j,a,a.control.hand_brake)
                if getattr(a.control,'manual_gear_shift',False):
                    self.fleet.manual_gear(j,a,a.control.gear)
            elif getattr(a,'parked',False):
                self.fleet.handbrake(j,a,a.control.hand_brake)
            elif a.constant_velocity is not None:
                self.fleet.constant(j,a)
        if self.door_scene is not None and not initial:
            self.door_scene.publish()
        if initial and (self.staged_parking or self.staged_roadside):
            # RouteScenario: CDP spawn, _spawn_ego_vehicle, BasicScenario.
            # Then CDP ticks once for each requested actor. The front/rear
            # handbrakes and teleports are issued *after* their spawn tick.
            prefix=3
            if self.staged_parking:
                self.fleet.setup_event(-1,0,0,move_after=prefix+2,location=self.runtime.start_pose[:3])
            for a in drives:
                j=self.background_slots+a.scenario_id-1
                joined=prefix+a.scenario_id-1
                if a.scenario_id in self.setup_positions:
                    p=a.get_location()
                    self.fleet.setup_event(j,a.id,joined,move_after=joined+1,
                                           brake_after=joined+1,location=(p.x,p.y,p.z))
                else:
                    self.fleet.setup_event(j,a.id,joined,brake_after=joined+1 if a.control.hand_brake else -1)

    @property
    def observed_signals(self):
        """Immutable frame from before the scenario issues commands to the lights."""
        if self.route_timing:
            return self.clock.snapshot_readout()
        return getattr(self,"_observed_signals",None)

    def _tick(self,state,control,contacts,phases,raw):
        if self.closed or self.reason:
            raise RuntimeError('Episode ended. Reset before stepping again')
        q=np.asarray(state,dtype=float)
        u=np.asarray(control,dtype=float)
        if (q.shape!=(7,) or u.shape!=(3,) or not np.isfinite(q).all() or not np.isfinite(u).all()):
            raise ValueError('Need state [x,y,z,yaw,vx,vy,yaw_rate] and [steer,throttle,brake]')
        old=self.state
        first=old is None
        self.frame+=1
        a=self.assets
        speed=math.hypot(*q[4:6])
        delta=a.route[:,:3]-q[:3]
        i=int(np.argmin(np.einsum('ij,ij->i',delta,delta)))
        road=a.route[i]
        native={}
        scenario_native={}
        physics_off=frozenset()
        if self.fleet is not None:
            if not self.physical or phases is not None:
                raise ValueError('Physical fleet owns the pose and signal clocks')
            # Include all ticks issued by original scenario actor creation.
            for _ in range(self.settle_ticks+int(self.route_timing) if first else 1):
                self.clock.tick(self.dt)
            if self.route_timing:
                self.clock.snapshot_actors()
            else:
                self._observed_signals=self.clock.readout()
            live=self.fleet.read(rotator=True)
            live=live[live[:,0]>0]
            # Snapshot the commands that produced this state. advance() below
            # computes hybrid switches for the following control interval.
            if (self.hybrid or self.drive_agent is not None) and not first:
                physics_off=frozenset(k for group in (self.traffic.actors,self.runtime.world.drives)
                    for k,a in group.items() if a.is_alive and
                    (getattr(a,"detached_off",False) or
                     (mode:=getattr(a,'hybrid_decision',None)) is not None and not mode.enabled))
            self.traffic.synchronize(live)
            live=live[:,:25]  # Keep the public vehicle-state layout unchanged.
            for row in live:
                k=int(row[0])
                if k in self.runtime.world.drives: scenario_native[k]=row
                else: native[k]=row
        self.limit_kmh=self.speed_limits.update(q) if self.speed_limits else float(road[5])*3.6
        # Vehicle.cpp: GetControl uses the pre-TM ActorSnapshot, whereas
        # GetLightState makes a synchronous RPC after TrafficManager::Tick.
        # Freeze only the masks at that boundary. BA may override them later.
        vehicle_lights,scenario_lights={},{}
        def read_lamps():
            for k,m in self.traffic.actors.items():
                if m.is_alive:
                    vehicle_lights[k]=-1 if getattr(m,"tm_lights_unknown",False) else int(m.lights)
            for k,m in self.runtime.world.actors.items():
                if k and m.is_alive:
                    scenario_lights[m.id]=-1 if getattr(m,"tm_lights_unknown",False) else int(m.lights)
        rpc_lamps=self.decision_timing and self.route_timing
        if self.physical and not rpc_lamps:
            read_lamps()
        observed=None
        if self.decision_timing and self.fleet is not None:
            from .decision_snapshot import Observation
            observed=Observation(self,native,scenario_native,physics_off,vehicle_lights,scenario_lights)
            self.runtime._decision_observer=observed
        motion=self.world.physics.body_motion()[0] if self.physical else None
        velocity=(q[4],q[5],float(motion[5]) if self.physical else 0.)
        # The current WorldSnapshot precedes TM, BackgroundBehavior and
        # ScenarioRunner. Only their new commands apply to the next step.
        sim_dt=float(np.float32(self.dt)) if self.route_timing else self.dt
        if first and self.route_timing:
            self.runtime.world.t=sim_dt
        if self.decision_timing and self.fleet is not None:
            self.runtime.prepare_snapshot(sim_dt)
            if motion is not None:
                r=self.runtime.ego.transform.rotation
                r.yaw,r.pitch,r.roll=math.degrees(q[3]),float(motion[1]),float(motion[0])
        bg=self.traffic.advance(0. if first else self.dt,q[:3],speed,self.limit_kmh/3.6,
                                ego_yaw=q[3],ego_velocity=velocity,signals=self.clock,
                                landmarks=a.anchors,elapsed=self.frame*self.dt,
                                after_tm=read_lamps if rpc_lamps else None)
        if observed is not None:
            # WorldObserver's per-vehicle AI state predates all behaviour-tree
            # writes. Do not infer it from a nearby pole or a later readout.
            observed.frame["vehicle_signals"]=self.clock.vehicle_states(at_dispatch=True)
        decisions=self.traffic.tm.last
        self.tm_stats['hazard_actor_frames']+=sum(d[2]>=0 for d in decisions.values())
        self.tm_stats['emergency_actor_frames']+=sum(d[1] for d in decisions.values())
        self.tm_stats['ego_hazard_frames']+=int(any(d[2]==1 for d in decisions.values()))
        # Only notify an attached sensor once per scenario slot here.
        # Contacts not involving the ego never terminate the ego episode.
        slots={int(hit['index'])-self.background_slots for hit in contacts
               if hit.get('kind') in ('vehicle','walker','bicycle','construction','obstacle')
               and hit.get('index',-1)>=self.background_slots}
        if not first and self.fleet is not None:
            for hit in self.fleet.listener_hits():
                slot=hit["index"]-self.background_slots
                if slot<0:raise RuntimeError("Non-scenario contact listener")
                slots.add(slot)
                self.scenario_contacts.append(dict(frame=self.frame,**hit))
        if self.oncoming or self.bike_drives or (self.drive_agent is not None and self.runtime.name in (
                'YieldToEmergencyVehicle','ParkingCutIn','StaticCutIn','HighwayCutIn')):
            from .b2d_drive_agent import observe
            observe(self.runtime,self.traffic,q,motion)
            if self.oncoming or self.bike_drives or self.runtime.name in ("StaticCutIn","HighwayCutIn"):
                from .decision_oncoming import observe_lights
                observe_lights(self.runtime.world,self.observed_signals)
        tree=self.runtime.step(sim_dt,q[:3],speed,road_actors=bg,route_xyz=road[:3],
                               route_yaw=q[3],ego_control=tuple(u),contacts=sorted(slots),
                               limit_kmh=self.limit_kmh if self.physical else None)
        self.traffic.queue(tree['commands'])
        if self.clock is not None:
            tree['signals']=self.clock.rows()
            phases=self.clock.phases()
            if any(row[8] and actor.id not in self.runtime.world.drives and
                   not (self.props is not None and actor.id in self.props.actors)
                   for row,actor in zip(tree['actors'],list(self.runtime.world.actors.values())[1:])):
                self.gaps.add('scenario_actor_proxies')
        self.gaps.update(self.traffic.gaps)
        actors=np.zeros((self.background_slots+len(tree['actors']),10),np.float32)
        identities={}
        self._sync_background(bg)
        for actor_id,row in bg.items():
            j=self.bg_indices[actor_id]
            actors[j]=row
            # Scenario actor IDs occupy background_slots + 1 through 1024.
            uid=actor_id if actor_id<=self.background_slots else 1024+actor_id
            identities[j]=(uid,self.traffic.actors[actor_id].type_id)
        actors[self.background_slots:]=tree['actors']
        emergency=None
        for j,row in enumerate(tree['actors']):
            if not row[8]:
                continue
            actor=self.runtime.world.actors[j+1]
            identities[self.background_slots+j]=(self.background_slots+j+1,actor.type_id)
            if self.runtime.name=='YieldToEmergencyVehicle' and row[8]==1 and emergency is None:
                emergency=tuple(row[:4])
        self.slots.update(actors,identities)
        if phases is None and self.options['use_component_boxes'] and len(tree['signals']):
            phases=self.runtime.world.freezer_signals(tree['signals'])
        matched=update_signals(self.criteria,tree['signals'] if phases is None else phases)
        cache=old if old is not None and self.collision_snapshot=='before_tick' else q
        b=self.runtime.board
        vz=float(motion[5]) if self.physical else 0.
        events=self.criteria.step(q[:3],speed,q[3],contacts=contacts,frame=self.frame,
            route_limit_kmh=self.limit_kmh if self.decision_timing else None,
            velocity_xyz=(q[4],q[5],vz),background_speeds=[math.hypot(*r[4:6]) for r in bg.values()],
            blocked_active=b.get('AC_SwitchActorBlockedTest'),
            wrong_direction_active=b.get('AC_SwitchWrongDirectionTest'),
            collision_speed=math.hypot(*cache[4:6]),collision_xyz=cache[:3],
            emergency_pose=emergency,scenario_timeout=tree['scenario_timeout'] if tree['scenario_timeout'] else None)
        if self.stop_on_collision:
            self.reason=next((e for e in events if e in COLLISIONS),None)
        self.reason=self.reason or self.criteria.terminal_reason
        if self.physical and q[2]<road[2]-3. and self.reason not in COLLISIONS:
            self.reason='LOST_SUPPORT'
        self.state=q.copy()
        if not self.physical:
            # observe() has no simulator tick. Its contract includes the
            # blackboard commands consumed in this invocation.
            vehicle_lights={k:int(m.lights) for k,m in self.traffic.actors.items() if m.is_alive}
            scenario_lights={m.id:int(m.lights) for k,m in self.runtime.world.actors.items() if k and m.is_alive}
        self.output=dict(frame=self.frame,route_index=i,state=q.copy(),actors=actors,signals=tree['signals'],
            walker_capsules=tree.get("walker_capsules",{}),
            walker_previous_xyz=tree.get("walker_previous_xyz",{}),
            matched_lights=matched,applied_next=tree['ego_control'],hits=contacts,contacts=raw,
            infractions=tuple(events),reason=self.reason,active=tree['active'],tree_status=tree['status'],
            commands=tuple(tree['commands']),vehicle_lights=vehicle_lights,scenario_lights=scenario_lights,
            brake_lights=tuple(i for i,mask in vehicle_lights.items() if mask>=0 and mask&8),
            doors=tree['doors'],tm_decisions=dict(decisions),background_slots=dict(self.bg_indices),
            drives=native,scenario_drives=scenario_native,physics_off=physics_off,
            tm_controls=dict(self.traffic.tm.controls),
            tm_diagnostics=dict(self.traffic.tm.diagnostics),
            gaps=tuple(sorted(self.gaps)))
        if observed is not None:
            self.output["observed"]=observed.frame
        return self.output

    def observe(self,state,control=(0,0,0),*,hits=(),phases=None):
        """Observe one external frame; hits are CARLA notifications, not raw contact points."""
        if self.physical:
            raise RuntimeError('Cannot inject states during physical stepping')
        return self._tick(state,control,tuple(hits),phases,())

    def reset(self,control=(0,0,0),*,phases=None):
        if self.decision_timing and any(control):
            raise ValueError("Issue the first action via step() in decision timing")
        if self.frame>=0:
            self._new()
        if self.world is None:
            return None
        self.physical=True
        pose=self.start_pose
        if self.fleet is not None:
            if self.route_timing:
                # The server receives the already lifted float, first from
                # RouteScenario and then CDP. Don't lift it again in PhysX.
                height=.5
                if pose is None:
                    pose=self.world.route[0,:4].copy()
                    pose[2]=spawn_z(pose[2],height,vehicle_spawn_offset())
                    height=0.
                px=self.world.physics
                if px.lib.px_spawn_frames(px.handle,height,self.settle_ticks,self.dt):
                    raise RuntimeError('Failed to set neutral scenario setup frames')
                if self.multi_model and hasattr(self.world.physics.lib,'px_fleet_ego_rotation'):
                    # The interpolated training array has yaw only. Read the
                    # original GRP pose, before _tick writes the observed ego.
                    self.fleet.ego_rotation(self.runtime.world.paths[0][1][0].transform.rotation)
            else:
                self._sync_background({k:a for k,a in self.traffic.actors.items() if a.is_alive})
            self._stage_drives(initial=True)
        state=self.world.reset(pose=pose)
        if self.spawn_checks is not None and hasattr(self.world.physics.lib,"px_fleet_destroy_actor"):
            self.traffic.destroy_actor=self.fleet.destroy_actor
        self.traffic.start_after_reset()
        physics=self.world.physics
        dz=vehicle_spawn_offset()
        def occupied(actor):
            if self.spawn_checks is not None:
                pending=tuple(a for a in self.runtime.world.drives.values()
                              if a.is_alive and not a.observed and getattr(a,'flow_spawn',False))
                code=self.spawn_checks(actor,pending,0.)
                if code is not None:return code
            p=actor.get_location()
            pose=(p.x,p.y,p.z+dz,math.radians(actor.transform.rotation.yaw))
            return physics.vehicle_spawn_blocker(pose,actor.size,actor.kind)
        self.runtime.world.spawn_check=occupied
        output=self._tick(state,control,(),phases,())
        if self.traffic.initial_models:
            raise ValueError('Assigned vehicle did not spawn in the initial batch')
        self._publish(initial=True)
        if self.decision_timing and self.assets.town in ("Town12","Town13") and not self.reason:
            from .decision_parked import ParkedScene
            self.parked=ParkedScene(self,state)
            output["gaps"]=tuple(sorted(self.gaps))
        return output

    def step(self,next_control,*,phases=None):
        """Use the buffered command or consume this action in decision timing."""
        if not self.physical or self.reason or self.closed:
            raise RuntimeError('Reset a matching cooked world before the next tick')
        if self.fleet is None:
            self._publish()
        if self.decision_timing:
            u=np.asarray(next_control,dtype=float)
            if u.shape!=(3,) or not np.isfinite(u).all(): raise ValueError("Invalid decision action")
            applied=self.runtime.apply_ego_control(next_control)
            next_control=(0.,0.,0.)
        else:
            applied=self.output['applied_next']
        if self.walkers:
            # MovementComponent.cpp:28. Never sweep against the *next*
            # ego pose. prepare_snapshot is idempotent through tree dispatch.
            self.runtime.prepare_snapshot(float(np.float32(self.dt)))
            self._publish(walker_step=True)
        state=self.world.step(applied)
        if self.door_scene is not None:self.door_scene.observe()
        if self.props is not None:self.props.observe()
        hits=tuple(self.slots.resolve(h,self.frame+1) for h in self.world.physics.carla_hits()[0])
        raw=tuple(self.world.physics.contact_events()[0])
        output=self._tick(state,next_control,hits,phases,raw)
        if self.fleet is not None and not self.reason:
            self._publish()
        return output

    def result(self,*,route_timeout=False):
        report=self.criteria.result(route_timeout=route_timeout)
        evidence=report['map_evidence']
        if evidence['unknown_light_frames'] or evidence['unmatched_phase_rows']:
            self.gaps.add('incomplete_light_phases')
        if evidence['reference_only_lights']:
            self.gaps.add('missing_light_trigger_geometry')
        if evidence['stop_landmarks'] and not (evidence['stop_actors'] or evidence['derived_stop_ids']):
            self.gaps.add('missing_stop_trigger_geometry')
        if evidence['derived_light_ids'] or evidence['derived_stop_ids']:
            self.gaps.add('component_trigger_geometry_unverified')
        if self.physical:
            self.gaps.add('partial_cooked_scene')
        self.closed=True
        return dict(report,route_id=self.assets.id,town=self.assets.town,scenario=self.runtime.name,
                    official_benchmark=False,tree_status=self.output['tree_status'],
                    frames=self.frame,physical=self.physical,stop_reason=self.reason,
                    collision_snapshot=self.collision_snapshot,stop_on_collision=self.stop_on_collision,
                    sources=dict(self.traffic.sources.stats) if self.traffic.sources else {},traffic_manager=dict(self.tm_stats),
                    rejected_spawns=self.runtime.world.spawn_blocks,
                    spawn_checks=self.spawn_checks.checks if self.spawn_checks else 0,
                    scenario_contacts=self.scenario_contacts,
                    component_blocks=self.spawn_checks.rejections if self.spawn_checks else [],
                    native_background=self.fleet is not None,
                    overlay_shapes=len(self.slots.overlays)-getattr(self.world,'extra_roads',0),
                    extra_roads=getattr(self.world,'extra_roads',0),
                    parked_meshes=len(self.slots.parked),
                    lost_support_ids=list(self.traffic.lost_support),
                    light_clock=self.clock.evidence if self.clock else None,
                    background_requests=sorted(self.traffic.consumed),gaps=sorted(self.gaps))
