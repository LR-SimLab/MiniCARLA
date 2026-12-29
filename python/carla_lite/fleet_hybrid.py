"""Native TM hybrid handoff after Fleet.control, before stepping the scene."""
import ctypes as ct
import math

import numpy as np


def apply(fleet, slots):
    """Apply a full slot batch. Unobserved cars keep their physical spawn state."""
    if len(slots) != fleet.n:
        raise ValueError("Hybrid slots and physical fleet size disagree")
    physics = fleet.world.physics
    if not physics._free.alive:
        raise RuntimeError("Closed scene")
    fn = getattr(physics.lib, "px_fleet_hybrid", None)
    if fn is None:
        raise RuntimeError("Rebuild native fleet with px_fleet_hybrid")
    fn.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p]
    fn.restype = ct.c_int
    rows = np.zeros((fleet.n, 12), np.float32)
    for j, actor in enumerate(slots):
        if actor is None:
            continue
        if not 0 < actor.id < 2**24 or int(actor.id) != actor.id:
            raise ValueError("Invalid background vehicle ID")
        row = rows[j]
        row[0] = actor.id
        decision = getattr(actor, "hybrid_decision", None)
        if decision is None:
            continue
        if decision.enabled:
            row[1] = 1
            if decision.restore is not None:
                if len(decision.restore) != 3:
                    raise ValueError("Invalid velocity restore vector")
                row[8] = 1
                row[9:] = decision.restore
        else:
            target = actor.hybrid_target
            if target is None or len(target) != 6:
                raise ValueError(f"Missing hybrid target for actor {actor.id}")
            row[1] = 2
            row[2:5] = target[:3]
            row[5:8] = [math.remainder(math.degrees(v), 360.) for v in target[3:]]
    if not np.isfinite(rows).all():
        raise ValueError("Nonfinite hybrid command")
    status = fn(physics.handle, fleet.n, rows.ctypes.data)
    if status:
        raise RuntimeError(f"Native fleet hybrid transition failed: {status}")
