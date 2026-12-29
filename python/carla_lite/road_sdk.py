"""Original LibCarla 0.9.15 OpenDRIVE queries, without a UE process.

The array interface uses metres and CARLA degrees. Waypoint.transform is a
fresh ScenarioRunner host transform (yaw degrees, pitch and roll radians).
"""
import ctypes as ct
from enum import IntFlag
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct
from threading import RLock
from types import SimpleNamespace
from typing import NamedTuple
from weakref import WeakValueDictionary, finalize

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
LIB=ROOT/"build-road-sdk"/"Release"/("lite_road.dll" if os.name=="nt" else "liblite_road.so")
MANIFEST=LIB.with_name("runtime.json")
SOURCE_SHA="665cece0884e96eae66348d8ed72ae1fd9575d7f88be2001bdd7358ecac5910b"
WAYPOINT_FIELDS=tuple(("x y z pitch yaw roll road lane s width junction section lane_type change "
                       "right_type right_color right_change right_width "
                       "left_type left_color left_change left_width").split())
WIDTH=len(WAYPOINT_FIELDS)
_LOCK=RLock()
_TOWNS=WeakValueDictionary()


class LaneType(IntFlag):
    NONE=1
    Driving=2
    Stop=4
    Shoulder=8
    Biking=16
    Sidewalk=32
    Border=64
    Restricted=128
    Parking=256
    Bidirectional=512
    Median=1024
    Special1=2048
    Special2=4096
    Special3=8192
    RoadWorks=16384
    Tram=32768
    Rail=65536
    Entry=131072
    Exit=262144
    OffRamp=524288
    OnRamp=1048576
    Any=-2


class Marking(NamedTuple):
    type: int
    color: int
    lane_change: int
    width: float


def available():
    return MANIFEST.is_file() and LIB.is_file()


@lru_cache(1)
def _library():
    if not available():
        raise FileNotFoundError("Build the offline LibCarla map with tools/decision_road_sdk.py")
    meta=json.loads(MANIFEST.read_bytes())
    if (meta["abi"]!=1 or meta["schema"]!=1 or meta["carla_version"]!="0.9.15" or
        tuple(meta["columns"])!=WAYPOINT_FIELDS or meta["source_sha256"]!=SOURCE_SHA or
        sha256(LIB.read_bytes()).hexdigest()!=meta["dll_sha256"]):
        raise ValueError("Unexpected LibCarla road adapter")
    dll=ct.CDLL(str(LIB))
    p,i,u,d,s=ct.c_void_p,ct.c_int32,ct.c_uint32,ct.c_double,ct.c_char_p
    for name,result,args in (
        ("abi",i,()),("width",i,()),("error",s,()),("open",p,(s,i)),("close",None,(p,)),
        ("nearest",i,(p,p,i,i,i,p)),("xodr",i,(p,u,i,d,p)),("follow",i,(p,p,i,d,p,i))):
        fn=getattr(dll,"road_"+name)
        fn.argtypes=args
        fn.restype=result
    if dll.road_abi()!=1 or dll.road_width()!=WIDTH:
        raise RuntimeError("Incompatible LibCarla map ABI")
    # These are additive ABI 1 exports. Existing lane queries remain usable
    # with an older verified runtime until the next native build.
    if meta.get("topology_api")==1:
        dll.road_topology.argtypes=(p,p,i)
        dll.road_topology.restype=i
        dll.topology_api=1
    if meta.get("junction_api")==1:
        dll.road_junction_bounds.argtypes=(p,i,p)
        dll.road_junction_bounds.restype=i
        dll.road_junction_pairs.argtypes=(p,i,i,p,i)
        dll.road_junction_pairs.restype=i
        dll.junction_api=1
    if meta.get("directions_api")==1:
        dll.road_directions.argtypes=(ct.c_float,ct.c_float,ct.c_float,ct.POINTER(ct.c_float))
        dll.road_directions.restype=i
        dll.directions_api=1
    if meta.get("box_api")==1:
        dll.road_box_vertices.argtypes=(ct.POINTER(ct.c_float),)*3
        dll.road_box_vertices.restype=i
        dll.box_api=1
    return dll


def box_vertices(location,extent,rotation=(0.,0.,0.),pose=(0.,)*6):
    """LibCarla's eight ordered world vertices. Use metres and pitch/yaw/roll degrees."""
    dll=_library()
    if getattr(dll,"box_api",None)!=1:
        raise RuntimeError("Rebuild the LibCarla adapter to use BoundingBox")
    if any(len(p)!=3 for p in (location,extent,rotation)) or len(pose)!=6:
        raise ValueError("Expected a CARLA box and a 6D transform")
    box=(ct.c_float*9)(*location,*extent,*rotation)
    out=(ct.c_float*24)()
    if dll.road_box_vertices(box,(ct.c_float*6)(*pose),out):
        raise ValueError("Invalid CARLA bounding box or transform")
    return np.ctypeslib.as_array(out).reshape(8,3)


@lru_cache(1)
def _directions_export():
    if available():
        dll=_library()
        if getattr(dll,"directions_api",None)==1:
            return dll.road_directions
    return None


@lru_cache(4096)
def directions(pitch,yaw,roll):
    """Immutable forward and right XYZ, in CARLA degrees. No town is loaded."""
    if not all(map(math.isfinite,(pitch,yaw,roll))):
        raise ValueError("Nonfinite CARLA rotation")
    fn=_directions_export()
    if fn is not None:
        result=(ct.c_float*6)()
        if fn(pitch,yaw,roll,result):
            raise ValueError("Invalid CARLA rotation")
        return tuple(result)
    # Legacy ABI 1 or source-only installs. Keep float boundaries even when
    # the host libm differs from the CARLA C++ runtime by a last bit.
    def f(x):
        return ct.c_float(x).value
    def trig(deg):
        rad=f(f(deg)*f(f(math.pi)/180.))
        return f(math.cos(rad)),f(math.sin(rad))
    cp,sp=trig(pitch)
    cy,sy=trig(yaw)
    cr,sr=trig(roll)
    return (f(cy*cp),f(sy*cp),sp,
            f(f(f(cy*sp)*sr)-f(sy*cr)), f(f(f(sy*sp)*sr)+f(cy*cr)),f(-cp*sr))


def _integer(value,lo,hi):
    if isinstance(value,bool) or not isinstance(value,(int,np.integer)) or not lo<=int(value)<=hi:
        raise ValueError("Invalid road, lane or mask")
    return int(value)


def _lane_mask(value):
    mask=_integer(value,-2,2**31-1)
    if mask<=0 and mask!=-2:
        raise ValueError("Expected a CARLA lane mask")
    return mask


def road_map(town):
    """One immutable town per process while any scene or waypoint holds it."""
    if not isinstance(town,str) or not re.fullmatch(r"Town[0-9]{2}(?:HD)?",town):
        raise ValueError("Invalid CARLA town")
    with _LOCK:
        obj=_TOWNS.get(town)
        if obj is None:
            obj=_TOWNS[town]=RoadMap(town)
        return obj


def _single_queries(lib,handle):
    """Exact memoization of immutable map rows, local to this handle.

    The key keeps all float64 bits (including signed zero), projection and
    the lane-type mask. No actor, waypoint object or transform is cached.
    """
    @lru_cache(4096)
    def query(xyz,mask,project):
        src=(ct.c_double*3).from_buffer_copy(xyz)
        result=(ct.c_double*WIDTH)()
        status=lib.road_nearest(handle,ct.addressof(src),1,mask,project,ct.addressof(result))
        if status<0:
            raise ValueError(lib.road_error().decode("utf8","replace"))
        if math.isnan(result[0]):
            return None
        if not all(map(math.isfinite,result)):
            raise ValueError("Invalid LibCarla waypoint")
        # An immutable byte owner prevents even setflags(write=True).
        return np.frombuffer(bytes(result),dtype=np.float64)
    return query


class RoadMap:
    """Full town geometry. No interaction with simulation clocks or actors."""
    def __init__(self,town):
        if not isinstance(town,str) or not re.fullmatch(r"Town[0-9]{2}(?:HD)?",town):
            raise ValueError("Invalid CARLA town")
        self._lib=_library()
        self.town=town
        meta=json.loads((ROOT/"data"/"b2d-map-assets"/"towns"/town/"meta.json").read_bytes())
        xml=(ROOT/"data"/"xodr"/(town+".xodr")).read_bytes()
        if (meta["town"]!=town or len(xml)>=2**31 or
            sha256(xml).hexdigest()!=meta["xodr_sha256"]):
            raise ValueError("OpenDRIVE source does not match "+town)
        self.xodr_sha256=meta["xodr_sha256"]
        self._handle=self._lib.road_open(xml,len(xml))
        if not self._handle:
            self._check(-1)
        self._release=finalize(self,self._lib.road_close,self._handle)
        self._release.atexit=False
        self._single_query=_single_queries(self._lib,self._handle)

    def __copy__(self):
        return self

    def __deepcopy__(self,memo):
        memo[id(self)] = self
        return self

    def __reduce__(self):
        # Windows workers reopen their own handle and verify the XODR. A
        # library address or pointer may never cross a process boundary.
        return (road_map,(self.town,))

    def _check(self,rc):
        if rc<0:
            raise ValueError(self._lib.road_error().decode("utf8","replace"))
        return rc

    def nearest(self,xyz,project_to_road=True,lane_type=LaneType.Driving):
        """Return float64 [N,22] in WAYPOINT_FIELDS order. A miss is all NaN."""
        # The native query releases the GIL. Do not keep a borrowed view of
        # a reusable observation buffer after checking its contents.
        points=np.array(xyz,dtype=np.float64,order="C",copy=True)
        if (points.ndim!=2 or points.shape[1]!=3 or len(points)>=2**31 or
            not np.isfinite(points).all()):
            raise ValueError("Expected finite [N,3] coordinates in world metres")
        mask=_lane_mask(lane_type)
        out=np.empty((len(points),WIDTH),np.float64)
        self._check(self._lib.road_nearest(self._handle,points.ctypes.data,len(points),
                                           mask,int(bool(project_to_road)),out.ctypes.data))
        return out

    def iter_nearest(self,xyz,project_to_road=True,lane_type=LaneType.Driving,*,chunk=8192):
        """Stream results for a large indexable [N,3] array in input order."""
        step = _integer(chunk,1,2**31-1)
        for i in range(0,len(xyz),step):
            yield self.nearest(xyz[i:i+step],project_to_road,lane_type)

    def get_topology_array(self):
        """Owned float64 [N,2,22] entry/exit rows in CARLA get_topology order.

        Endpoints use WAYPOINT_FIELDS, metres and CARLA degrees. Every call
        returns an independent contiguous array, including for an empty town.
        """
        if vars(self._lib).get("topology_api")!=1:
            raise RuntimeError("Rebuild tools/decision_road_sdk.py for topology queries")
        read=self._lib.road_topology
        count=self._check(read(self._handle,None,0))
        out=np.empty((count,2,WIDTH),np.float64)
        if count and self._check(read(self._handle,out.ctypes.data,count))!=count:
            raise RuntimeError("LibCarla topology changed during query")
        return out

    def get_topology(self):
        """Return ordered directed Waypoint pairs as in carla.Map.get_topology()."""
        # Native rows are already canonical under LibCarla Waypoint equality.
        # Share endpoints only for this call, without caching a map-owner cycle.
        nodes={}
        def endpoint(row):
            key=(row[6],row[11],row[7],row[8])
            if key not in nodes:
                nodes[key]=Waypoint(self,row)
            return nodes[key]
        return [(endpoint(a),endpoint(b)) for a,b in self.get_topology_array()]

    def get_waypoint(self,pos,project_to_road=True,lane_type=LaneType.Driving):
        if hasattr(pos,"x"):
            pos=(pos.x,pos.y,pos.z)
            if hasattr(self,"_single_query"):
                if not all(map(math.isfinite,pos)):
                    raise ValueError("Expected finite XYZ coordinates in world metres")
                row=self._single_query(struct.pack("=ddd",*pos),_lane_mask(lane_type),
                                       int(bool(project_to_road)))
                if row is None: return None
                wp=Waypoint.__new__(Waypoint)
                wp._map=self
                wp._row=row.view()
                return wp
        row=self.nearest([pos],project_to_road,lane_type)[0]
        return None if np.isnan(row[0]) else Waypoint(self,row)

    def get_waypoint_xodr(self,road_id,lane_id,s):
        road_id=_integer(road_id,0,2**32-1)
        lane_id=_integer(lane_id,-2**31,2**31-1)
        if not math.isfinite(s) or not lane_id:
            raise ValueError("Expected a nonzero lane and finite OpenDRIVE s")
        row=np.empty(WIDTH,np.float64)
        count=self._check(self._lib.road_xodr(self._handle,road_id,lane_id,s,row.ctypes.data))
        return Waypoint(self,row) if count else None


class Junction:
    """Snapshot of a LibCarla junction, retaining its owning road map."""
    __slots__=("_map","_id","_bounds")

    def __init__(self,road,junction_id):
        if not isinstance(road,RoadMap):
            raise TypeError("Expected a RoadMap")
        self._map=road
        self._id=_integer(junction_id,0,2**31-1)
        if vars(road._lib).get("junction_api")!=1:
            raise RuntimeError("Rebuild tools/decision_road_sdk.py for junction queries")
        bounds=np.empty(9,np.float64)
        road._check(road._lib.road_junction_bounds(road._handle,self._id,bounds.ctypes.data))
        if not np.isfinite(bounds).all():
            raise ValueError("Invalid junction bounds")
        self._bounds=tuple(bounds.tolist())

    @property
    def id(self):return self._id

    @property
    def bounding_box(self):
        """Fresh CARLA world-space center, half-extents (m) and rotation (degrees)."""
        from .b2d_native import _location
        b=self._bounds
        return SimpleNamespace(location=_location(b[:3]),extent=_location(b[3:6]),
                               rotation=SimpleNamespace(pitch=b[6],yaw=b[7],roll=b[8]))

    def get_waypoints(self,lane_type=LaneType.Driving):
        """Return ordered (entry, exit) tuples, preserving all lane sections."""
        m=self._map
        mask=_lane_mask(lane_type)
        out=np.empty((32,2,WIDTH),np.float64)
        def read(buf):
            return m._check(m._lib.road_junction_pairs(m._handle,self._id,mask,
                                                      buf.ctypes.data,len(buf)))
        n=read(out)
        if n>len(out):
            out=np.empty((n,2,WIDTH),np.float64)
            if read(out)!=n:
                raise RuntimeError("LibCarla junction changed during query")
        return [(Waypoint(m,a),Waypoint(m,b)) for a,b in out[:n]]


class Waypoint:
    __slots__=("_map","_row")

    def __init__(self,road,row):
        if not isinstance(road,RoadMap) or row.shape!=(WIDTH,) or not np.isfinite(row).all():
            raise ValueError("Invalid LibCarla waypoint")
        self._map=road
        self._row=np.array(row,np.float64,copy=True)
        self._row.setflags(write=False)

    @property
    def road_id(self):return int(self._row[6])
    @property
    def lane_id(self):return int(self._row[7])
    @property
    def s(self):return float(self._row[8])
    @property
    def lane_width(self):return float(self._row[9])
    @property
    def junction_id(self):return int(self._row[10])
    @property
    def section_id(self):return int(self._row[11])
    @property
    def lane_type(self):return LaneType(int(self._row[12]))
    @property
    def lane_change(self):return int(self._row[13])
    @property
    def is_junction(self):return self.junction_id>=0
    def get_junction(self):
        return Junction(self._map,self.junction_id) if self.is_junction else None

    @property
    def transform(self):
        from .b2d_native import _location,_pose
        x,y,z,pitch,yaw,roll=self._row[:6]
        return _pose(_location((x,y,z)),math.radians(yaw),math.radians(pitch),math.radians(roll))

    def _mark(self,i):
        kind,color,change,width=self._row[i:i+4]
        return None if kind<0 else Marking(int(kind),int(color),int(change),float(width))

    @property
    def right_lane_marking(self):return self._mark(14)
    @property
    def left_lane_marking(self):return self._mark(18)

    def _follow(self,mode,distance=0.):
        if mode in (-1,1) and (not math.isfinite(distance) or distance<=0):
            raise ValueError("Expected positive finite waypoint distance")
        m=self._map
        cap=4
        while True:
            out=np.empty((cap,WIDTH),np.float64)
            n=m._check(m._lib.road_follow(m._handle,self._row.ctypes.data,mode,distance,
                                          out.ctypes.data,cap))
            if n<=cap:
                return [Waypoint(m,r) for r in out[:n]]
            cap=n

    def next(self,distance):return self._follow(1,distance)
    def previous(self,distance):return self._follow(-1,distance)
    def get_left_lane(self):return next(iter(self._follow(2)),None)
    def get_right_lane(self):return next(iter(self._follow(3)),None)
