"""Use the scene's own PhysX vehicles to query CARLA signal trigger boxes."""
import ctypes as ct
from functools import lru_cache
import weakref

import numpy as np


def poses(lights, checks):
    """Component centres and half extents in metres, pitch/yaw/roll in UE degrees.

    Preserve trigger occurrence order (including repeated boxes). Field 0 of
    the incoming rows is the controller index used by the callback library.
    """
    a=np.asarray(lights,np.float64)
    b=np.asarray(checks,np.float64)
    if a.ndim!=2 or a.shape[1] not in (9,10) or b.ndim!=2 or b.shape[1]!=10:
        raise ValueError("Invalid controller box layout")
    rows=np.zeros((len(a)+len(b),10),np.float64)
    rows[:len(a),:a.shape[1]]=a
    rows[len(a):]=b
    if not np.isfinite(rows).all() or (rows[:,5:8]<=0).any():
        raise ValueError("Invalid controller box")
    out=np.empty((len(rows),9),np.float32)
    out[:,:3]=rows[:,1:4]
    out[:,3:6]=rows[:,5:8]
    out[:,6:]=np.rad2deg(rows[:,[8,4,9]])
    return out


@lru_cache(4)
def _bind(lib):
    ptr=ct.c_void_p
    lib.px_signal_create.argtypes=[ptr,ptr,ct.c_int]
    lib.px_signal_create.restype=ptr
    lib.px_signal_release.argtypes=[ptr]
    lib.px_signal_release.restype=None
    lib.px_signal_overlaps.argtypes=[ptr,ptr,ptr,ct.c_int,ct.c_int,ptr]
    lib.px_signal_overlaps.restype=ct.c_int
    return lib


class TriggerQuery:
    """Own immutable component shapes only. No additional physics scene."""
    def __init__(self,physics,geometry,checks):
        self.physics=physics
        self.rows=poses(geometry,checks)
        self.groups=np.concatenate((geometry[:,0],checks[:,0])).astype(np.int32)
        self.n_effect=len(geometry)
        self.groups.setflags(write=False)
        self.rows.setflags(write=False)
        self.lib=_bind(physics.lib)
        self.handle=None
        self._release=None
        self._mask=np.empty((0,len(self.rows)),np.uint8)
        self.missing=0

    def __call__(self,keys):
        n=len(keys)
        width=len(self.rows)
        if not width:
            return None
        if not self.physics or not self.physics.handle or not self.physics._free.alive:
            raise RuntimeError("Closed trigger scene")
        # The world origin is installed at reset, not at clock construction.
        if not self.handle:
            self.handle=self.lib.px_signal_create(self.physics.handle,self.rows.ctypes.data,width)
            if not self.handle:
                raise RuntimeError("Cannot create PhysX signal geometry")
            self._release=weakref.finalize(self,self.lib.px_signal_release,self.handle)
        if n>2048 or any((type(k) is not int and not isinstance(k,np.integer)) or
                         int(k)<0 or int(k)>=2**32 for k in keys):
            raise ValueError("Unexpected native actor ID")
        ids=np.fromiter(keys,np.uint32,count=n)
        if len(self._mask)<n:
            self._mask=np.empty((n,width),np.uint8)
        mask=self._mask[:n]
        rc=self.lib.px_signal_overlaps(self.physics.handle,self.handle,ids.ctypes.data,n,width,mask.ctypes.data)
        if rc<0:
            raise RuntimeError(f"CARLA trigger overlap failed ({rc})")
        self.missing+=rc
        return mask

    def close(self):
        if self._release is not None:
            self._release()
        self.handle=None
        self.physics=None
