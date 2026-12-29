"""Keep each active pedestrian's local UE centimetre pose between snapshots."""
import ctypes as ct
import math
import numpy as np


class WalkerGround:
    def __init__(self, physics, type_id):
        from .decision_walkers import catalog
        data = catalog()
        row = data["walkers"][type_id]
        self.physics = physics
        self.call = physics.lib.px_fleet_character_step
        self.call.argtypes = [ct.c_void_p]+[ct.c_void_p,ct.c_int]*3
        self.call.restype = ct.c_int
        self.inputs = np.zeros(14, np.float32)
        self.inputs[3:5] = row["radius_cm"], row["half_height_cm"]
        self.inputs[9:12] = (data["controller_max_walk_speed_cm_s"],row["acceleration_cm_s2"],
                             row["braking_cm_s2"])
        fields = getattr(physics.lib, "px_fleet_character_state_size", lambda: 11)()
        if fields not in (11, 12):
            raise RuntimeError(f"Unknown character state layout ({fields})")
        self.state = np.zeros(fields, np.float32)
        width = getattr(physics.lib, "px_fleet_character_result_size", lambda: 22)()
        if width not in (22, 56):
            raise RuntimeError(f"Unknown character result layout ({width})")
        self.output = np.zeros(width, np.float32)
        self.place_call = getattr(physics.lib, "px_fleet_character_place", None)
        if self.place_call is not None:
            self.place_call.argtypes = self.call.argtypes
            self.place_call.restype = ct.c_int

    def clear(self):
        self.state.fill(0)
        self.output.fill(0)

    def place(self, xyz, rotation_deg, previous_xyz):
        self.clear()
        if not self.physics._free.alive:
            raise ValueError("Closed walker scene")
        if self.place_call is None:
            return xyz, rotation_deg
        p = np.array((*xyz, *rotation_deg, *previous_xyz), np.float32)
        out = np.empty(6, np.float32)
        rc = self.place_call(self.physics.handle, p.ctypes.data, len(p),
                             self.state.ctypes.data, len(self.state), out.ctypes.data, len(out))
        if rc:
            raise RuntimeError(f"Walker placement failed ({rc})")
        return tuple(map(float,out[:3])), tuple(map(float,out[3:]))

    def advance(self, xyz, direction, speed, dt, yaw_deg=0.):
        if not self.physics._free.alive or not math.isfinite(dt) or not 0 < dt <= .1:
            raise ValueError("Invalid walker scene or step")
        p = self.inputs
        p[:3] = xyz
        p[5:8] = direction
        p[8], p[12], p[13] = np.float32(speed)*np.float32(100.), dt, yaw_deg
        rc = self.call(self.physics.handle, p.ctypes.data, len(p), self.state.ctypes.data, len(self.state),
                       self.output.ctypes.data,len(self.output))
        if rc:
            raise RuntimeError(f"Character movement failed ({rc})")
        return tuple(map(float, self.output[:3])), tuple(map(float, self.output[3:6]))

    def details(self):
        info = dict(initialized=self.state[8].item()>0, walking=bool(self.state[4]),
                    vz_mps=float(self.output[5]), blocked=bool(self.output[6]),
                    penetrating=bool(self.output[7]), floor_cm=float(self.output[8]))
        if self.output[6] or self.output[7]:
            info.update(kind=int(self.output[9]), shape=int(self.output[10]), face=int(self.output[11]),
                        time=float(self.output[12]), normal=self.output[13:16].tolist(),
                        impact_normal=self.output[16:19].tolist(), impact_cm=self.output[19:22].tolist())
        q = self.output
        if len(self.state)>11 and self.state[8]:
            info["yaw_deg"] = float(self.state[11])
        if len(q) >= 56 and q[22]:
            info["step_exit_line"] = int(q[22])
            if q[23]:
                info["down"] = dict(block=bool(q[24]), overlap=bool(q[25]), face=int(q[26]),
                                    time=float(q[27]), depth_cm=float(q[28]), base_z_cm=float(q[29]),
                                    edge_cm=float(q[30]), walkable=bool(q[31]))
                for offset, key in enumerate(("old_cm", "from_cm", "to_cm", "location_cm", "impact_cm",
                                              "normal", "impact_normal", "tick_start_cm")):
                    i = 32 + 3*offset
                    info["down"][key] = q[i:i+3].tolist()
        return info


def bind(runtime, physics):
    from .b2d_behavior_host import Pedestrian
    actors = {key-1:actor for key,actor in runtime.world.actors.items()
              if key and isinstance(actor, Pedestrian)}
    if not actors or not hasattr(physics.lib, "px_fleet_character_step"):
        return {}
    for actor in actors.values():
        actor.ground = WalkerGround(physics, actor.type_id)
    for name in ("walker_fixed_height_without_floor_sweep",
                 "walker_planar_character_movement_without_sweep_or_root_motion"):
        if name in runtime.gaps:
            runtime.gaps.remove(name)
    runtime.gaps.append("walker_default_floor_without_root_motion_or_moving_base")
    return actors
