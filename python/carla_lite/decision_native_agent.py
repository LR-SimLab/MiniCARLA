"""Original CARLA BasicAgent on a live Drive4W and the matching LibCarla OpenDRIVE map."""
from functools import lru_cache
import math
from types import SimpleNamespace as NS

from .b2d_behavior_host import coords
from .b2d_drive_agent import _Map,_Vehicle,_classes,_Vector,_Staged
from .decision_oncoming import _Scene
from .fleet_models import catalog
from .road_sdk import LaneType,box_vertices,road_map


class AgentMap(_Map):
    """Expose a CARLA Map to the unmodified planner. Retain one immutable map per active town."""
    def __init__(self,host,traffic):
        self.host=host
        self.traffic=traffic

    @property
    def native(self):
        # BackgroundBehavior and navigation share a read-only town. Delayed
        # activation avoids loading its road tree for scenes without queries.
        if self.traffic._carla_road is None:
            self.traffic._carla_road=road_map(self.host.town)
        return self.traffic._carla_road

    def get_waypoint(self,location,project_to_road=True,lane_type=LaneType.Driving):
        if isinstance(lane_type,str):
            lane_type=LaneType[lane_type]
        return self.native.get_waypoint(location,project_to_road,lane_type)


class AgentBox:
    def __init__(self,b):
        self.values=tuple(tuple(b[k]) for k in ("location","extent","rotation"))
        self.extent=_Vector(*self.values[1])

    def get_world_vertices(self,tf):
        r=tf.rotation
        pose=(*coords(tf.location),math.degrees(r.pitch),r.yaw,math.degrees(r.roll))
        return [_Vector(*xyz) for xyz in box_vertices(*self.values,pose)]


@lru_cache(1)
def boxes():
    return {name:AgentBox(m["bounding_box"]) for name,m in catalog()["models"].items()}


def bind_cut_in(runtime,clock):
    """Both atoms share a single Drive4W, each constructs its own upstream PID and plan."""
    from .b2d_spawn_init import _init
    host=runtime.world
    cut,=(n for n in runtime.tree.iterate() if type(n).__name__=="CutIn")
    setup=_init(runtime.name)
    highway=runtime.name=="HighwayCutIn"
    idx=1 if highway else setup._back_vehicles+1
    moving=host.actors[idx]
    ns=cut.initialise.__globals__
    second="SyncArrivalWithAgent" if highway else "BasicAgentBehavior"
    follow,=(n for n in runtime.tree.iterate() if type(n).__name__==second)
    if (cut._actor is not moving or follow._actor is not moving or cut._reference_actor is not runtime.ego
            or follow.initialise.__globals__ is not ns or ns["CarlaDataProvider"] is not host
            or (not highway and (not follow._plan or follow._target_location is not None))
            or moving.id not in host.drives):
        raise ValueError("Unexpected CutIn behavior or actor")
    if highway:
        setter,=(n for n in runtime.tree.iterate() if type(n).__name__=="ActorTransformSetter")
        if setter._actor is not moving or follow._reference_actor is not runtime.ego:
            raise ValueError("Unexpected HighwayCutIn setter or reference")
        moving.set_simulate_physics(False)
        setter._actor=_Staged(moving)
    return install(runtime,clock,moving,ns,prime=None if highway else setup.prime)


def install(runtime,clock,moving,ns,prime=None):
    host=runtime.world
    if any(a.kind==1 and a.type_id not in boxes() for a in host.actors.values()):
        raise ValueError("Missing scenario vehicle geometry")
    host._agent_boxes,host._agent_background=boxes(),()
    env=_classes(host)
    env["carla"].LaneType=LaneType
    world=_Scene(host)
    # Only use actual CARLA trigger centres. BasicAgent projects each one to
    # a lane once. A stop line or light pole has no equivalent meaning.
    signal_ids=[sid for sid in clock.ids if sid in clock.trigger_bounds]
    host._flow_lights=[NS(id=sid,state=None) for sid in signal_ids]
    if set(clock._route).difference(signal_ids):
        runtime.gaps.append("cut_in_light_trigger_unavailable")
    road=None
    lights={}

    def create(agent_type,vehicle,target_speed=20.,opt_dict=None,map_inst=None,grp_inst=None):
        nonlocal road
        if vehicle is not moving or map_inst is not host or grp_inst is not host:
            raise ValueError("Unexpected navigation agent request")
        if road is None:
            road=host.agent_map
            for sid in signal_ids:
                lights[sid]=road.get_waypoint(clock.trigger_bounds[sid]["xyz"])
        # CutIn omits opt_dict. The upstream constructor mutates this dict.
        agent=env[agent_type](_Vehicle(vehicle,world),target_speed,
                                opt_dict={} if opt_dict is None else opt_dict,
                                map_inst=road,grp_inst=host)
        agent._lights_map=lights.copy()
        return agent

    from functools import partial
    ns["BasicAgent"]=partial(create,"BasicAgent")
    ns["ConstantVelocityAgent"]=partial(create,"ConstantVelocityAgent")
    moving.drive_agent=True
    moving.constant_velocity=None
    if prime is not None:
        exec(prime,dict(self=NS(_adversary_actor=moving),carla=env["carla"]))
    if all(not i or a.id in host.drives for i,a in host.actors.items()):
        runtime.gaps=[g for g in runtime.gaps if g not in
                      ("nominal_actor_extents","kinematic_npcs_without_tm_or_contact_solver")]
    return moving
