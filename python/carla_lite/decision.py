"""Batch observations for decision policies, produced directly from Mini CARLA.

Only original control/state and authoritative offline geometry enter the encoder.
No CARLA client, rendered sensor, learned policy, or metric feeds the map.
CPU and cuda-host return NumPy. CUDA returns PyTorch tensors on the current stream.
"""
from __future__ import annotations

import ctypes as ct
from functools import lru_cache, cached_property
import math
from pathlib import Path
import struct
from time import perf_counter_ns
from threading import RLock

import numpy as np

_road_lock=RLock()

CHANNELS = (
    "drivable","route","marking","ego","vehicle","pedestrian","bicycle","obstacle",
    "construction","red","yellow","green","speed_limit","velocity_right","velocity_forward",
    "ego_history","actor_history","brake_lights","open_door","emergency","sidewalk","crosswalk",
    "bike_lane","shoulder","parking","median","junction","change_left","change_right",
    "solid","broken","yellow_marking","curb","stop","yield","speed_sign","signal_off",
    "signal_unknown","vegetation","pole","fence","building","wall","elevation","heading_cos",
    "heading_sin","pitch","speed_valid",
    "left_blinker","right_blinker","reverse","vehicle_lights_unknown","parked_mesh","door_panel",
    "actor_heading_cos","actor_heading_sin","vehicle_at_light","vehicle_red","vehicle_yellow","vehicle_green",
    *(f"{who}_{age}ms" for age in (200,500,1000) for who in ("ego","vehicle","pedestrian","bicycle")),
    "nav_left","nav_right","nav_straight","nav_follow","nav_change_left","nav_change_right",
    "nav_heading_cos","nav_heading_sin","nav_ahead","nav_limit",
    "route_stop","route_yield","route_red","route_yellow","route_green","route_signal_unknown")
EGO_FIELDS=("speed_forward","speed_right","yaw_rate","lateral","yaw_error","limit_mps",
            "steer","throttle","brake","progress_m","remaining_m","acceleration","speed",
            "command","width","pitch")
ROUTE_FIELDS=("forward","right","yaw","width","dz","limit_mps","pitch","command",
              "road","section","lane","junction","ahead_m","change","speed_valid","sample")
ACTOR_FIELDS=("forward","right","dz","yaw","velocity_forward","velocity_right",
              "half_length","half_width","kind","phase")
VEHICLE_SIGNAL_FIELDS=("valid","at_light","phase")
WEATHER_FIELDS=("cloudiness","precipitation","precipitation_deposits","wind_intensity",
                "sun_azimuth_angle","sun_altitude_angle","fog_density","fog_distance",
                "fog_falloff","wetness","scattering_intensity","mie_scattering_scale",
                "rayleigh_scattering_scale","dust_storm")
_NAMES=("EgoHistory","ActorStore","ActorFeatures","DecisionBEV16","DecisionBEV48","DecisionBEV88","DecisionBEVSelected")
_LIMIT=2**31-1
DEFAULT_CACHE=Path(__file__).resolve().parents[2]/"data/decision-maps"


def resolve_channels(channels):
    """Ordered global BEV IDs. Integers denote the three legacy presets only."""
    if type(channels) is int and channels in (16,48,88):
        return tuple(range(channels))
    if not isinstance(channels,(list,tuple)) or not 1<=len(channels)<=len(CHANNELS):
        raise ValueError("channels must be 16, 48, 88 or a nonempty list/tuple of names or IDs")
    ids=[]
    for key in channels:
        if isinstance(key,str) and key in CHANNELS:
            i=CHANNELS.index(key)
        elif isinstance(key,(int,np.integer)) and not isinstance(key,bool) and 0<=key<len(CHANNELS):
            i=int(key)
        else:
            raise ValueError(f"Unknown BEV channel {key!r}. Use an exact name or ID 0..87")
        if i in ids:raise ValueError(f"Duplicate BEV channel {i} ({CHANNELS[i]})")
        ids.append(i)
    return tuple(ids)


def _job_descriptor(addresses,sizes,scales,selection):
    # Same immutable selection for every launch, including CUDA graph replay.
    mask=sum(1<<i for i in selection)
    return struct.pack("=30Q8i8f88s2Q",*addresses,*sizes,*scales,selection,
                       mask&((1<<64)-1),mask>>64)


@lru_cache(None)
def _cuda_module(device):
    from .runtime import Module, compile_kernel
    def compiler(major,minor):
        source=Path(__file__).resolve().parents[2]/"core/decision/kernels.cuh"
        return compile_kernel(source.read_text(encoding="utf8"),b"decision.cu",major,minor)
    return Module(device,compiler=compiler,names=_NAMES)


def _maps(ids,margin,cell,cache_dir):
    maps={}
    for rid in dict.fromkeys(ids):
        if cache_dir is not None:
            from .decision_cache import load
            v=load(rid,margin=margin,cell=cell,cache_dir=cache_dir)
        else:
            from .decision_map import bake
            v=bake(rid,margin=margin,cell=cell)
        maps[rid]=v
    # All references are integers: no large global index stored as a float.
    layout={}
    cell_count=lane_count=points=entries=0
    offsets=[]
    for rid,v in maps.items():
        layout[rid]=(*v.origin,*v.size,cell_count,lane_count,points,len(v.path))
        offsets.append(v.starts+entries)
        cell_count+=len(v.starts)
        lane_count+=len(v.lanes)
        points+=len(v.path)
        entries+=len(v.spans)
        if max(cell_count,entries,24*lane_count,16*points)>_LIMIT:
            raise ValueError("Decision map index overflow; split this batch by town")
    return (np.array([layout[rid] for rid in ids],np.int32),
            np.concatenate(offsets),np.concatenate([v.spans for v in maps.values()]),
            np.concatenate([v.lanes for v in maps.values()]),
            np.concatenate([v.path for v in maps.values()])),{k:v.evidence for k,v in maps.items()}


def _validate_provider_atlas(inputs,n):
    """Validate custom atlas indices once before passing raw buffers to native code."""
    layout,offsets,spans,lanes,path=inputs
    for data,dtype,width in ((layout,np.int32,8),(offsets,np.int32,None),
                             (spans,np.int32,4),(lanes,np.float32,24),(path,np.float32,16)):
        if (not isinstance(data,np.ndarray) or data.dtype!=dtype or not data.flags.c_contiguous
                or not data.flags.aligned or data.size>_LIMIT
                or data.shape[1:]!=(() if width is None else (width,)) or data.ndim==0):
            raise ValueError("Invalid atlas buffer layout")
    if (len(layout)!=n or not len(offsets) or offsets[0]!=0 or offsets[-1]!=len(spans)
            or np.any(offsets[1:]<offsets[:-1])):
        raise ValueError("Invalid atlas offsets")
    for x,y,w,h,base,lane,start,count in set(map(tuple,layout.tolist())):
        if (min(w,h,count)<1 or min(base,lane,start)<0 or base+w*h>=len(offsets)
                or start+count>len(path) or max(abs(x),abs(y),w,h)>_LIMIT//2):
            raise ValueError("Invalid atlas map bounds")
        refs=spans[offsets[base]:offsets[base+w*h],3]
        if len(refs) and (int(refs.max())+lane>=len(lanes) or int(refs.min()) < -count-1):
            raise ValueError("Invalid atlas lane or route reference")


def _input_views(raw,n,a):
    """One copy per frame across PCIe. Keep solver state separate from policy outputs."""
    shapes=((np.float32,(n,20)),(np.float32,(n,a,10)),(np.int64,(n,a)),(np.int32,(n,a)),
            (np.int32,(n,a+1)))
    buf=[]
    pos=0
    for dtype,shape in shapes:
        length=np.dtype(dtype).itemsize*math.prod(shape)
        if isinstance(raw,np.ndarray):
            x=raw[pos:pos+length].view(dtype)
        else:
            import torch
            x=raw[pos:pos+length].view({np.float32:torch.float32,np.int64:torch.int64,np.int32:torch.int32}[dtype])
        buf.append(x.reshape(shape))
        pos+=length
    assert pos==len(raw)
    return tuple(buf)


def _validate_config(n,a,h,c,p,t,threads,mpp,cell,gate):
    if (any(type(d)!=int for d in (a,h,c,p,t,threads)) or not 0<n<=65536 or not 0<a<=4096 or
            h not in (0,64,128,192,256) or not 1<=c<=len(CHANNELS) or not 0<p<=4096 or
            not 0<t<=128 or not 0<threads<=64 or max(n*h*h*c,n*a*t*4,n*a*10,n*p*16)>_LIMIT):
        raise ValueError("Invalid dimensions for batch, capacity, grid, channels, horizon or history")
    if not(.05<=mpp<=2. and .05<=cell<=1. and .1<=gate<=10.):
        raise ValueError("Expected finite positive metres per pixel, atlas cell and vertical gate")


class DecisionEncoder:
    """Separate physics and semantic observations. One update per live physics frame.

    The first update resets every row. Disabled rows retain their last result.
    Inputs to encode() follow DecisionPool.view. Outputs are borrowed until
    the next call. CUDA consumers should stay on one stream or add dependencies.
    channels=88 enables per-segment navigation, traffic lights, turn signals
    and 200/500/1000 ms history at 20 Hz. A list/tuple selects an ordered
    subset of this layout, by ID or name. Both use at least 21 poses.
    """
    def __init__(self,route_ids,*,device="cpu",capacity=192,size=128,channels=48,
                 mpp=.5,history=4,horizon=32,cell=.25,margin=None,gate=2.25,
                 threads=1,graph=True,cache_dir=None,ego_box=None,map_provider=None,_atlas=None):
        if isinstance(route_ids,(str,bytes)):raise ValueError("Expected a route ID sequence")
        self.route_ids=tuple(map(str,route_ids))
        n=self.num_envs=len(self.route_ids)
        a=self.capacity=capacity
        h=self.size=size
        self.channel_ids=resolve_channels(channels)
        self.channels=tuple(CHANNELS[i] for i in self.channel_ids)
        c,p,t=len(self.channels),horizon,history
        # An explicit sequence always has 88-plane semantics, including
        # the history horizon, even when its length happens to be 16 or 48.
        selected=not isinstance(channels,int) and self.channel_ids!=tuple(range(88))
        selection=bytes(self.channel_ids) if selected else b""
        if (selected or c==88) and type(t) is int and t>0:t=max(t,21)
        _validate_config(n,a,h,c,p,t,threads,mpp,cell,gate)
        self.sizes=(n,a,h,c,p,t,threads,int(selected))
        raster="DecisionBEVSelected" if selected else "DecisionBEV"+str(c)
        if margin is None:margin=max(56.,math.ceil(h*mpp/math.sqrt(2)+10.))
        if not (h*mpp/math.sqrt(2)<=margin<=512.):raise ValueError("Map margin must cover the BEV diagonal")
        box=ego_box
        if box is None:
            from .fleet_models import catalog
            box=catalog()["models"]["vehicle.lincoln.mkz_2020"]["bounding_box"]
        if (len(box["location"])!=3 or len(box["extent"])!=3 or
                not all(math.isfinite(v) for v in (*box["location"],*box["extent"])) or
                min(box["extent"])<=0):
            raise ValueError("Expected finite ego box location and positive half-extents")
        self.scales=tuple(map(float,(mpp,cell,gate,*box["location"][:2],*box["extent"][:2],
                                    box["location"][2]+box["extent"][2])))
        if map_provider is None and cache_dir is None and margin==56. and cell==.25 and (DEFAULT_CACHE/"catalog").is_dir():
            cache_dir=DEFAULT_CACHE
        # Async shards can share the immutable map, including the offsets in
        # layout. All dynamic inputs, history rings and outputs remain private.
        self._shard_config=dict(device=device,capacity=a,size=h,channels=channels if
            isinstance(channels,int) else self.channel_ids,mpp=mpp,history=t,horizon=p,
            cell=cell,margin=margin,gate=gate,threads=threads,graph=graph,
            ego_box=box,map_provider=map_provider)
        if _atlas is None:
            provider=_maps if map_provider is None else map_provider
            inputs,self.evidence=provider(self.route_ids,margin,cell,cache_dir)
            if map_provider is not None:
                _validate_provider_atlas(inputs,n)
            self._host_lanes=inputs[3]
        else:
            parent,rows=_atlas
            self.evidence={rid:parent.evidence[rid] for rid in dict.fromkeys(self.route_ids)}
            self._host_lanes=parent._host_lanes
            inputs=(parent._host_layout[list(rows)],*parent._buffers[1:5])
        self._host_layout=inputs[0]
        self.map_bytes=sum(v.nbytes for v in inputs)
        self.input_bytes=n*(84+a*56)
        self._seen=np.full(n,-1,np.int32)
        self._lengths=inputs[0][:,7].copy()
        self._graphs=None
        self._cuda=str(device) not in ("cpu","cuda-host")
        if self._cuda:
            import torch
            self.device=torch.device(device)
            if self.device.type!="cuda":raise ValueError("Expected cpu or cuda[:ordinal]")
            if self.device.index is None:self.device=torch.device("cuda",torch.cuda.current_device())
            self._shard_config["device"]=self.device
            self._module=_cuda_module(self.device)
            self._banks=[torch.empty(self.input_bytes,dtype=torch.uint8,pin_memory=True) for _ in range(2)]
            self._staging=[_input_views(b.numpy(),n,a) for b in self._banks]
            self._ready=[None,None]
            self._slot=0
            self._transfer=torch.empty(self.input_bytes,dtype=torch.uint8,device=self.device)
            inputs=tuple(torch.as_tensor(x,device=self.device) for x in inputs)
            def zeros(shape,dtype):
                return torch.zeros(shape,dtype=torch.from_numpy(np.empty(0,dtype=dtype)).dtype,device=self.device)
        else:
            from . import _decision
            if _decision.abi!=4:raise RuntimeError("Rebuild the _decision extension")
            if c>getattr(_decision,"max_channels",48):raise RuntimeError("Rebuild _decision for 88 channels")
            self._run=_decision._run
            if selected and str(device)=="cpu":
                if not getattr(_decision,"select_channels",False):
                    raise RuntimeError("Rebuild _decision with tools/decision_build_encoder.py for CPU channel selection")
                from functools import partial
                self._run=partial(_decision._run,selection)
            self.device="cpu"
            self._transfer=np.zeros(self.input_bytes,np.uint8)
            self._staging=[_input_views(self._transfer,n,a)]
            self._slot=0
            zeros=np.zeros
        self._device_input=_input_views(self._transfer,n,a)
        self._tiles=zeros((n,h//8,h//8,(a+31)//32),np.int32)
        out=dict(ego=zeros((n,16),np.float32),history=zeros((n,t,7),np.float32),
                 route=zeros((n,p,16),np.float32),route_mask=zeros((n,p),np.bool_),
                 actors=zeros((n,a,10),np.float32),mask=zeros((n,a),np.bool_),
                 actor_history=zeros((n,a,t,4),np.float32),actor_history_mask=zeros((n,a,t),np.bool_),
                 bev=zeros((n,c,h,h),np.uint8),lane_sample=zeros((n,h,h),np.int32),
                 map_mask=zeros((n,h,h),np.bool_),lane_row=zeros((n,h,h),np.int32),
                 map_bits=zeros((n,h,h),np.int32),ids=zeros((n,a),np.int64),
                 flags=zeros((n,a),np.int32),vehicle_lights=zeros((n,a),np.int32),
                 ego_history=zeros((n,t,7),np.float32))
        ring=zeros((n,t,a,3),np.int64)
        vehicle_signals=zeros((n,a+1,4),np.int32)
        self._buffers=(*inputs,*self._device_input[:4],*(out[k] for k in tuple(out)[:8]),
                       ring,self._tiles,out["bev"],out["lane_sample"],out["map_mask"],
                       out["lane_row"],out["map_bits"],out["ids"],out["flags"],out["vehicle_lights"],
                       out["ego_history"],self._device_input[4],vehicle_signals)
        f,raw,ids,flags,_=self._device_input
        out.update(state=f[:,:7],ego_signal=vehicle_signals[:,0,:3],
                   vehicle_signals=vehicle_signals[:,1:,:3],signal_uids=vehicle_signals[:,:,3])
        # Each official route has identical weather at both endpoints (or
        # one default). Upload once. The -1 sentinel is distinct from night.
        if map_provider is None:
            from .decision_weather import weather_for
            profiles={rid:weather_for(rid) or {} for rid in set(self.route_ids)}
        else:
            profiles={rid:{} for rid in set(self.route_ids)}
        weather=np.asarray([[profiles[rid].get(k,-1.) for k in WEATHER_FIELDS]
                             for rid in self.route_ids],np.float32)
        out["weather"]=torch.as_tensor(weather,device=self.device) if self._cuda else weather
        out["weather_mask"]=out["weather"]!=-1.
        self.output=out
        # Omit simulator identities, global pose and internal provenance from
        # the policy-facing view. All tensors alias the same fixed buffers.
        self.policy={k:v for k,v in out.items() if k not in ("state","ids","history","signal_uids")}
        self.diagnostics=dict(frame=f[:,12],count=f[:,15],world_rows=raw,
                              world_ids=ids,world_flags=flags,
                              active=f[:,16],done=f[:,17],collision=f[:,18],
                              changed=f[:,13],reset=f[:,14],route_index=f[:,10])
        self.lanes=inputs[3]
        self.layout=inputs[0]
        if str(device)=="cuda-host":
            from .decision_cuda_host import HostEncoder
            self._run=HostEncoder(self._buffers,self._transfer,self.sizes,self.scales,_NAMES,raster,selection)
        if self._cuda:
            self._desc=_job_descriptor((v.data_ptr() for v in self._buffers),self.sizes,self.scales,selection)
            self._arg=ct.c_char_p(self._desc)
            self._params=(ct.c_void_p*1)(ct.cast(self._arg,ct.c_void_p).value)
            self._jobs=list(zip(_NAMES[:3],(n,n*a,n*a)))
            if h:self._jobs.append((raster,n*h*h))
            if graph:
                with torch.cuda.device(self.device):
                    active=torch.cuda.current_stream()
                    side=torch.cuda.Stream()
                    side.wait_stream(active)
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.stream(side):
                        g.capture_begin(capture_error_mode="thread_local")
                        self._launch(side)
                        g.capture_end()
                    active.wait_stream(side)
                    self._graphs=g

    def shard(self,rows):
        """Reuse the route atlas with a new history ring in worker-local row order."""
        rows=tuple(rows)
        if str(self._shard_config["device"])=="cuda-host":
            raise ValueError("Async observations require CPU or native CUDA")
        return DecisionEncoder([self.route_ids[i] for i in rows],
                               _atlas=(self,rows),**self._shard_config)

    @cached_property
    def topology(self):
        """Original lane sections, neighbours and longitudinal edges, packed once per batch."""
        from .decision_topology import topology
        return topology(self.route_ids,self.evidence,self._host_layout,self._host_lanes,self.device)

    def _launch(self,stream):
        if self.size:self._tiles.zero_()
        for key,num in self._jobs:
            self._module.launch(key,num,self._params,stream.cuda_stream)

    def _commit(self):
        if not self._cuda:
            self._run(self._buffers,self.sizes,self.scales)
        else:
            import torch
            with torch.cuda.device(self.device):
                i=self._slot
                stream=torch.cuda.current_stream()
                self._transfer.copy_(self._banks[i],non_blocking=True)
                if self._ready[i] is None:self._ready[i]=torch.cuda.Event()
                self._ready[i].record(stream)
                self._slot=1-i
                if self._graphs is None:self._launch(stream)
                else:self._graphs.replay()
        return self.output

    def encode(self,view,*,validate=True):
        """Convert CPU snapshots to ego-relative semantic tensors. No scene step."""
        n,a=self.num_envs,self.capacity
        i=self._slot
        if self._cuda and self._ready[i] is not None and not self._ready[i].query():
            # Wait for this slot's DMA only, never a full-device barrier.
            self._ready[i].synchronize()
        fields,actors,ids,flags,signals=self._staging[i]
        changed,reset=view["changed"],view["reset"]
        if validate:
            for name,shape in (("state",(n,7)),("actors",(n,a,10)),("control",(n,3)),
                               ("ids",(n,a)),("flags",(n,a))):
                if view[name].shape!=shape:raise ValueError("Wrong snapshot dimensions for "+name)
            for key in ("count","index","limit","frame","reset","changed","active","done","collision"):
                if view[key].shape!=(n,):raise ValueError("Wrong vector size for "+key)
            if (reset.dtype!=np.bool_ or changed.dtype!=np.bool_ or
                view["ids"].dtype!=np.int64 or view["index"].dtype!=np.int32 or
                view["frame"].dtype!=np.int32 or view["count"].dtype!=np.int32 or
                not all(np.isfinite(view[key]).all() for key in ("state","actors","control","limit")) or
                (view["count"]<0).any() or (view["count"]>a).any() or
                (view["index"]<0).any() or (view["index"]>=self._lengths).any() or
                (view["frame"]<0).any() or (view["frame"]>=2**24).any()):
                raise ValueError("Invalid snapshot contents")
            expected=np.where(reset,0,self._seen+changed)
            if ((self._seen<0)&~reset).any() or (reset&~changed).any() or not np.array_equal(expected,view["frame"]):
                raise ValueError("Expected reset at frame 0 or the next contiguous frame")
        if validate and "signal_codes" in view:
            v=view["signal_codes"]
            if (v.shape!=signals.shape or v.dtype!=np.int32 or (v<0).any()
                    or ((v>>4)>a).any() or ((v&7)>5).any()
                    or (((v&7)==0)&(v!=0)).any() or (((v>>4)!=0)&((v&8)==0)).any()):
                raise ValueError("Invalid packed vehicle signals")
        self._seen[:]=view["frame"]
        fields[:,:7]=view["state"]
        fields[:,7:10]=view["control"]
        for k,name in enumerate(("index","limit","frame","changed","reset","count",
                                  "active","done","collision"),start=10):
            fields[:,k]=view[name]
        fields[:,19]=0
        actors[:]=view["actors"]
        ids[:]=view["ids"]
        flags[:]=view["flags"]
        if "signal_codes" in view:
            signals[:]=view["signal_codes"]
        else:
            signals.fill(0)  # External frames without controller data.
        return self._commit()


class MiniCarla:
    """Closed interaction with the original fleet and CPU/CUDA truth observations.

    Like a simulator, this interface owns no policy, training reward, or agent.
    reset() -> observation; step(actions) -> (observation, done, info). Actions
    are [steer,throttle,brake] in CARLA units. The input belongs to this step.
    Stop immediately on the first CARLA collision notification in each world.
    Optional route_costs maps every route ID to a positive CPU step cost.
    The pool uses it only for initial worker placement, preserving row order.
    native_lane_criteria uses CARLA's full-town road queries for the
    OutsideRouteLanesTest. The map is held once per town per process.
    in_process=True hosts a single environment directly in the caller.
    startup_parallelism bounds simultaneous worker loading, not live steps.
    """
    dt=.05
    backend="mini"

    def __init__(self,route_ids,*,workers=1,device="cpu",capacity=192,seeds=None,
                 setup_ticks=None,previous_origins_cm=None,timeout=90.,reserve_gib=6.,
                 replay_applied=False,route_costs=None,native_lane_criteria=False,
                 in_process=False,startup_parallelism=1,vehicle_order=None,**observation):
        from .decision_pool import DecisionPool
        if type(native_lane_criteria) is not bool:raise TypeError("native_lane_criteria must be a bool")
        if isinstance(route_ids,(str,bytes)):raise ValueError("Pass a list of Bench2Drive route IDs")
        self.route_ids=tuple(map(str,route_ids))
        self.num_envs=len(self.route_ids)
        if in_process and self.num_envs!=1:raise ValueError("in_process requires a single route")
        self.closed=False
        self._session=None
        self._needs_reset=False
        self.encoder=DecisionEncoder(self.route_ids,device=device,capacity=capacity,**observation)
        try:
            self.pool=DecisionPool(self.route_ids,workers=workers,capacity=capacity,seeds=seeds,
                                   startup_parallelism=startup_parallelism,
                                   setup_ticks=setup_ticks,previous_origins_cm=previous_origins_cm,
                                   timeout=timeout,reserve_gib=reserve_gib,route_costs=route_costs,in_process=in_process,
                                   host_options=dict(decision_timing=True,multi_model=True,hybrid=True,
                                                     vehicle_order=vehicle_order,
                                                     replay_applied=replay_applied,
                                                     native_lane_criteria=native_lane_criteria,
                                                     parked_radius=max(56.,self.encoder.size*self.encoder.scales[0]/math.sqrt(2)),
                                                     scenario_drives=True))
        except BaseException:
            if str(device)=="cuda-host":self.encoder._run.close()
            raise
        self._bind_observations()

    def _bind_observations(self):
        self.channels=self.encoder.channels
        self.channel_ids=self.encoder.channel_ids
        self.maps=self.encoder.evidence
        self._info={k:self.pool.view[k] for k in
                    ("active","collision","frame","changed","reset","count","index","control","limit")}

    def _cpu(self,x):
        # Only the action array or a reset mask crosses back to the CPU.
        if hasattr(x,"detach"):
            return x.detach().cpu().numpy()
        return x

    def asynchronous(self):
        """Create an exclusive, reset-first stream of worker-sized observations."""
        from .decision_async import AsyncDecisionSession
        return AsyncDecisionSession(self)

    def _require_sync(self,reset=False):
        if self.closed:raise RuntimeError("Closed MiniCarla")
        if self._session is not None:raise RuntimeError("Async session owns this simulator")
        if self._needs_reset and not reset:raise RuntimeError("Reset after asynchronous use")

    def reset(self,mask=None):
        self._require_sync(reset=True)
        mask=self._cpu(mask)
        if self._needs_reset and mask is not None and not np.asarray(mask).all():
            raise RuntimeError("Full reset required after asynchronous use")
        obs=self.encoder.encode(self.pool.reset(mask),validate=False)
        self._needs_reset=False
        return obs

    def step(self,actions,mask=None,*,timestamps=None):
        """Optional two-element timestamps receive host step and encode end (ns).

        With CUDA tensors the second timestamp records submission. For CPU
        and cuda-host arrays the observation has already completed.
        """
        self._require_sync()
        view=self.pool.step(self._cpu(actions),self._cpu(mask))
        if timestamps is not None:timestamps[0]=perf_counter_ns()
        obs=self.encoder.encode(view,validate=False)
        if timestamps is not None:timestamps[1]=perf_counter_ns()
        return obs,view["done"],self._info

    def details(self):
        """Fetch event records, gaps, actor types and signal clocks on demand.

        Each world's light_timing maps the same negative stop-line UIDs as
        actors to phase, red_s, yellow_s, green_s, elapsed_s, frozen and valid
        at frame. Unbound references have valid=False and no measured times.
        Scenario commands can override the lamp independently of its timer,
        so these readings do not predict the next transition.

        vehicle_signals joins the ego (UID 0) and each measured vehicle to
        its actual AI controller state and all corresponding stop lines.
        speed_control reports the active limit and last entered speed sign.
        actors adds observed motion and sourced local bounding volumes.
        """
        self._require_sync()
        return self.pool.info()

    @property
    def policy_observation(self):
        """Current borrowed decision tensors without actor IDs or the absolute pose vector."""
        self._require_sync()
        return self.encoder.policy

    @property
    def signals(self):
        """Per-route immutable signal metadata, indexed by negative light UID or OpenDRIVE ID."""
        if self.closed:raise RuntimeError("Closed MiniCarla")
        if not hasattr(self,"_signals"):
            from .decision_signals import signal_index
            self._signals=tuple(signal_index(rid) for rid in self.route_ids)
        return self._signals

    @property
    def light_areas(self):
        """Generated town signal components keyed by OpenDRIVE ID, or None if unknown."""
        if self.closed:raise RuntimeError("Closed MiniCarla")
        if not hasattr(self,"_light_areas"):
            from .b2d_map_assets import load_route_assets
            from .decision_light_areas import areas
            unique={rid:areas(load_route_assets(rid)) for rid in dict.fromkeys(self.route_ids)}
            self._light_areas=tuple(unique[rid] for rid in self.route_ids)
        return self._light_areas

    @property
    def stop_areas(self):
        """Ordered per-world sign OBBs. None denotes unverified actor binding."""
        if self.closed:raise RuntimeError("Closed MiniCarla")
        if not hasattr(self,"_stop_areas"):
            from .b2d_map_assets import load_route_assets
            from .decision_stop_areas import areas
            unique={rid:areas(load_route_assets(rid)) for rid in dict.fromkeys(self.route_ids)}
            self._stop_areas=tuple(unique[rid] for rid in self.route_ids)
        return self._stop_areas

    @property
    def topology(self):
        """Sections and connectivity. Pixel lane_row indexes encoder.lanes."""
        if self.closed:raise RuntimeError("Closed MiniCarla")
        return self.encoder.topology

    def road_map(self,env=0):
        """Load this environment's full LibCarla town lazily on the CPU.

        Keep the map for repeated queries. The regular GPU observation still
        uses the packed route-local layers without loading an entire town.
        """
        if self.closed:raise RuntimeError("Closed MiniCarla")
        if (isinstance(env,bool) or not isinstance(env,(int,np.integer)) or
                not 0<=env<self.num_envs):
            raise IndexError("Invalid Mini CARLA environment")
        from .b2d_map_assets import load_route_assets
        from .road_sdk import road_map
        with _road_lock:
            if self.closed:raise RuntimeError("Closed MiniCarla")
            if not hasattr(self,"_roads"):self._roads={}
            rid=self.route_ids[env]
            if rid not in self._roads:
                self._roads[rid]=road_map(load_route_assets(rid).town)
            return self._roads[rid]

    def close(self):
        if not self.closed:
            if self._session is not None:
                self._session.close()
            with _road_lock:
                if self.closed:return
                self.closed=True
                if hasattr(self,"_roads"):self._roads.clear()
            self.pool.close()
            if self.encoder is not None and hasattr(getattr(self.encoder,"_run",None),"close"):
                self.encoder._run.close()
            self._info=None
            self.encoder=None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()
