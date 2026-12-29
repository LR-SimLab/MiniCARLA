"""Synchronous CARLA TM hybrid physics for one hero and a complete background batch.

Build once with python -B tools/hybrid_source.py. The controller, map origin,
vehicle lifetime, dormancy and actual PhysX transitions remain caller-owned.
"""
import ctypes as ct
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
from .decision_accel import pack as _pack

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "build-hybrid/Release/lite_hybrid.dll"


class Decision(NamedTuple):
    enabled: bool
    changed: bool
    velocity: tuple
    restore: tuple | None


@lru_cache(maxsize=2)
def _load(path):
    cfg = json.loads(path.with_name("runtime.json").read_bytes())
    if cfg["schema"] != 1 or hashlib.sha256(path.read_bytes()).hexdigest() != cfg["dll_sha256"]:
        raise RuntimeError("Hybrid DLL hash mismatch")
    if hashlib.sha256((ROOT/"core/physics/physx/mini_hybrid.hpp").read_bytes()).hexdigest() != cfg["adapter_sha256"]:
        raise RuntimeError("Rebuild hybrid adapter after source changes")
    lib = ct.CDLL(str(path))
    ptr = ct.c_void_p
    lib.hybrid_observe.argtypes = [ptr,ptr,ct.c_int,ptr]
    lib.hybrid_observe.restype = None
    lib.hybrid_move.argtypes = [ptr,ct.c_int,ptr]
    lib.hybrid_move.restype = None
    return lib, cfg


class Hybrid:
    """One instance per world. Positions are in world metres; velocities are m/s."""
    def __init__(self, library=LIBRARY):
        self.dll, cfg = _load(Path(library).resolve())
        self.radius_m = cfg["radius_m"]
        self.evidence = dict(radius_m=self.radius_m, dll_sha256=cfg["dll_sha256"],
                             synchronous=True, hero_count=1, dt=.05)
        self.reset()

    def reset(self):
        self._poses = {}
        self._ends = {}
        self._decisions = {}
        self._pending = set()

    def observe(self, ego_xyz, actors):
        """ALSM pass before TM. Input id -> (x,y,z,yaw,pitch,roll,vx,vy,vz).

        Angles in radians. A missing ID retires its cache. On first sight
        changed is true even if the vehicle was born with physics enabled.
        Only restore is sent to PhysX. Use velocity for the current TM stages.
        """
        if self._pending:
            raise RuntimeError("Hybrid.move required for all disabled actors before next observation")
        ids = tuple(actors)
        if not ids:
            self.reset()
            return {}
        hero = np.ascontiguousarray(ego_xyz,dtype=np.float32)
        if hero.shape != (3,) or not np.isfinite(hero).all():
            raise ValueError("Expected finite hero XYZ")
        rows = np.zeros((len(ids),16),np.float32)
        poses = _pack.hybrid_rows(self,ids,actors,rows) if _pack is not None else {}
        for i,key in enumerate(ids if _pack is None else ()):
            q = tuple(actors[key])
            if len(q) != 9 or not all(map(math.isfinite,q)):
                raise ValueError("Expected a finite pose and velocity")
            poses[key] = q[:6]
            rows[i,:3], rows[i,3:6] = q[:3], q[6:]
            previous = self._decisions.get(key)
            if previous is None:
                rows[i,6] = -1
            else:
                rows[i,6] = previous.enabled
                rows[i,7:10] = self._poses[key][:3]
                if not previous.enabled:
                    rows[i,10:13] = self._ends[key]
                rows[i,13:] = previous.velocity
        if not np.isfinite(rows).all():
            raise ValueError("Inputs out of float range")
        out = np.empty((len(ids),9),np.float32)
        self.dll.hybrid_observe(hero.ctypes.data,rows.ctypes.data,len(ids),out.ctypes.data)
        if not np.isfinite(out).all():
            raise ValueError("Invalid hybrid velocity")
        decisions = _pack.hybrid_output(ids,out,Decision) if _pack is not None else {
                                  key:Decision(bool(d[0]),bool(d[1]),tuple(map(float,d[2:5])),
                                  tuple(map(float,d[6:])) if d[5] else None)
                     for key,d in zip(ids,out)}
        self._poses, self._decisions, self._ends = poses, decisions, {}
        self._pending = {key for key,d in decisions.items() if not d.enabled}
        return decisions.copy()

    def move(self, commands):
        """MotionPlanStage pass after collision/traffic and target-speed calculations.

        Disabled IDs only, id -> (dynamic_target_mps, emergency, buffer_front).
        Front and result use (x,y,z,yaw,pitch,roll), angles in radians.
        Zero speed is distinct from emergency: only the latter keeps the old rotation.
        """
        if set(commands) != self._pending:
            raise ValueError("Expected one command per disabled vehicle")
        if not commands:
            return {}
        rows = np.empty((len(commands),14),np.float32)
        for i,(key,(speed,stop,front)) in enumerate(commands.items()):
            if stop and front is None:
                front = self._poses[key]
            if len(front) != 6 or speed < 0 or stop not in (True,False):
                raise ValueError("Invalid hybrid command")
            for start,pose in ((0,self._poses[key]),(6,front)):
                rows[i,start:start+3] = pose[:3]
                rows[i,start+3:start+6] = tuple(map(math.degrees,pose[3:]))
            rows[i,12:] = speed, stop
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite hybrid input")
        out = np.empty((len(commands),6),np.float32)
        self.dll.hybrid_move(rows.ctypes.data,len(commands),out.ctypes.data)
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite teleport command")
        result = {key:(*map(float,row[:3]), *map(math.radians,row[3:]))
                  for key,row in zip(commands,out)}
        self._ends = {key:pose[:3] for key,pose in result.items()}
        self._pending.clear()
        return result
