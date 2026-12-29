"""Stock PhysX Drive4W instances sharing the MKZ owner's PxScene."""
import ctypes as C
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import numpy as np

_OVERLAYS=('overlays','road_extensions','border_roads','gutters','terrain')


def set_origin(world,origin_cm,previous_cm=None):
    """Install a verified CARLA tile origin once, after all static geometry."""
    if not world.physics._free.alive:
        raise RuntimeError('Closed scene')
    if len(origin_cm)!=3 or any(int(x)!=x or abs(x)>2**24 for x in origin_cm) or origin_cm[2]:
        raise ValueError('Invalid XY world origin in centimetres')
    if previous_cm is not None and (len(previous_cm)!=3 or
            any(int(x)!=x or abs(x)>2**24 for x in previous_cm) or previous_cm[2]):
        raise ValueError('Invalid previous origin in centimetres')
    fn=world.physics.lib.px_fleet_origin
    fn.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int]
    fn.restype=C.c_int
    if fn(world.physics.handle,*map(int,origin_cm)):
        raise RuntimeError('Cannot change the origin of a live scene')
    if previous_cm is not None and hasattr(world.physics.lib,"px_fleet_spawn_origin"):
        before=world.physics.lib.px_fleet_spawn_origin
        before.argtypes=fn.argtypes
        before.restype=C.c_int
        if before(world.physics.handle,*map(int,previous_cm)):
            raise RuntimeError('Cannot install a previous origin after vehicle construction')
    world.origin_cm=tuple(map(int,origin_cm))


def install_static(world):
    """Validate the overlay against this exact cooked scene before instancing SDK shapes."""
    labels={}
    world.extra_roads=0
    world.shared_static_instances=0
    if world.route_id:
        root=Path(__file__).resolve().parents[2]/'data/b2d-map-assets'
        base=getattr(world.physics,"base_manifest_sha256",None)
        if not base:
            base=hashlib.sha256((world.bundle/'manifest.json').read_bytes()).hexdigest()
        _attach(world,root/_OVERLAYS[0],labels,base)
        before=len(labels)
        stop=len(_OVERLAYS) if hasattr(world.physics.lib,'px_fleet_static_material') else 2
        for name in _OVERLAYS[1:stop]:
            _attach(world,root/name,labels,base)
        world.extra_roads=len(labels)-before
        if hasattr(world.physics.lib,"px_fleet_static_reuse"):
            shared=world.physics.lib.px_fleet_static_reuse
            shared.argtypes=[C.c_void_p]
            shared.restype=C.c_int
            world.shared_static_instances=shared(world.physics.handle)
            if world.shared_static_instances<0:raise RuntimeError("Missing overlay scene")
    return labels


def _stamp(path):
    st=path.stat()
    return st.st_ino,st.st_size,st.st_mtime_ns


@lru_cache(8)
def _overlay_manifest(file,stamp):
    manifest=json.loads(file.read_text(encoding='utf8'))
    hashes=tuple(dict.fromkeys(s['sha256'] for s in manifest['shapes'] if s['sha256']))
    if any(len(sha)!=64 or len(bytes.fromhex(sha))!=32 for sha in hashes):
        raise ValueError("Bad PhysX stream name")
    return manifest,tuple(file.parent/'streams'/(sha+'.bin') for sha in hashes)


@lru_cache(len(_OVERLAYS))
def _overlay_pack(file,stamp,versions):
    # Retain immutable input bytes and packed transforms only. Every instance
    # owns its SDK shapes and filter tags. Validate every distinct stream again
    # after a manifest, size, file identity or modification-time change.
    manifest,paths=_overlay_manifest(file,stamp)
    cache={}
    for path,version in zip(paths,versions,strict=True):
        stream=path.read_bytes()
        if _stamp(path)!=version or hashlib.sha256(stream).hexdigest()!=path.stem:
            raise ValueError('Unexpected cooked mesh stream')
        cache[path.stem]=(stream,bytes.fromhex(path.stem))
    packed=[]
    for i,s in enumerate(manifest['shapes']):
        k=('MESH','CVXM','BOX','CAPSULE').index(s['kind'])
        sha=s['sha256']
        if i!=s['index'] or (k<2)!=bool(sha):
            raise ValueError('Unexpected overlay index or mesh')
        stream,key=cache.get(sha,(b'',None))
        p=np.asarray([*s['pose_cm'],*s['scale'],*(s['extent_cm'] or (0.,0.,0.))],np.float32)
        if p.shape!=(12,) or not np.isfinite(p).all():
            raise ValueError('Expected finite transform, scale and dimensions')
        p.setflags(write=False)
        label='static.'+s['label'].lower().removesuffix('s')
        packed.append((p,(k,stream,len(stream),p.ctypes.data,s['simulation'],s['query'],key),label))
    return tuple(packed)


def _attach(world,folder,labels,base):
    offset=len(labels)
    file=folder/(world.route_id+'.json')
    if not file.exists():return
    stamp=_stamp(file)
    manifest,paths=_overlay_manifest(file,stamp)
    if (manifest['schema']!=1 or manifest['id']!=world.route_id or manifest['town']!=world.town or
        manifest['base_manifest_sha256']!=base):
        raise ValueError('Collision overlay and road bundle do not match')
    packed=_overlay_pack(file,stamp,tuple(map(_stamp,paths)))
    lib=world.physics.lib
    shared=hasattr(lib,"px_fleet_static_shared")
    attach=lib.px_fleet_static_shared if shared else lib.px_fleet_static
    signature=[C.c_void_p,C.c_int,C.c_int,C.c_char_p,C.c_int,C.c_void_p,C.c_int,C.c_int]
    attach.argtypes=signature+[C.c_char_p] if shared else signature
    attach.restype=C.c_int
    material=getattr(lib,"px_fleet_static_material",None)
    if material is not None:
        material.argtypes=signature+[C.c_char_p,C.c_int]
        material.restype=C.c_int
    for i,(_,args,label) in enumerate(packed):
        s=manifest["shapes"][i]
        default=s.get("material")=="DefaultPhysicalMaterial"
        if material is not None and default:
            status=material(world.physics.handle,offset+i,*args,1)
        else:
            status=attach(world.physics.handle,offset+i,*(args if shared else args[:-1]))
        if status:
            raise RuntimeError(f'PhysX overlay {file.stem} shape {i} {manifest["shapes"][i]["asset"]} status {status}')
        labels[offset+i]=label


class Fleet:
    """One persistent native drive per nonzero actor ID and slot, including its wheel state."""
    def __init__(self,world):
        if not world.fleet:
            raise ValueError('Create MKZWorld(fleet=True) first')
        self.world=world
        self._set=world.physics.lib.px_fleet_set
        self._set.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_int,C.c_float]
        self._set.restype=C.c_int
        self._read=world.physics.lib.px_fleet_read
        self._read.argtypes=[C.c_void_p,C.c_int,C.c_void_p]
        self._read.restype=C.c_int
        self._rotator=getattr(world.physics.lib,"px_fleet_read_rotator",None)
        if self._rotator is not None:
            self._rotator.argtypes=self._read.argtypes
            self._rotator.restype=C.c_int
        if not hasattr(world.physics.lib,'px_fleet_width') or world.physics.lib.px_fleet_width()!=25:
            raise RuntimeError('Rebuild tools/build_stock_core.py --target fleet')
        if hasattr(world.physics.lib,'px_fleet_drive_wheels'):
            from .fleet_spawn import attach_wheels
            attach_wheels(world.physics)
        self.n=0
        self.model_ids=None
        self._bikes=False
        self._listeners=()
        self._listener_rows=np.empty((0,11),np.float32)
        self._listen=getattr(world.physics.lib,"px_fleet_listen",None)
        if self._listen is not None:
            self._receive=world.physics.lib.px_fleet_listener_hits
            for fn in (self._listen,self._receive):
                fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int]
                fn.restype=C.c_int

    def listen(self,bindings,initial=False):
        """Bind attached scenario collision sensors to their live SDK bodies."""
        if self._listen is None:return
        if not self.world.physics._free.alive:raise RuntimeError("Closed scene")
        pairs=tuple(sorted(bindings))
        if pairs==self._listeners and not initial:return
        keys=np.array(pairs,dtype=np.int32)
        if self._listen(self.world.physics.handle,keys.ctypes.data,len(keys)):
            raise RuntimeError("Unbound collision sensor or stale fleet slot")
        self._listeners=pairs
        if len(pairs)>len(self._listener_rows):
            self._listener_rows=np.empty((len(pairs),11),np.float32)

    def listener_hits(self):
        if not self._listeners:return ()
        if not self.world.physics._free.alive:raise RuntimeError("Closed scene")
        rows=self._listener_rows
        n=self._receive(self.world.physics.handle,rows.ctypes.data,len(rows))
        if n<0:raise RuntimeError(f"Cannot read scenario vehicle contacts ({n})")
        if not n:return ()
        return tuple(dict(index=int(v[0]),substep=int(v[1]),other_kind=int(v[2]),other_index=int(v[3]),
                          impulse_Ns=float(v[8]),points=int(v[9])) for v in rows[:n])

    def _ensure_models(self):
        if self.model_ids is None:
            from .fleet_models import install
            self.model_ids=install(self)
        return self.model_ids

    def enable_bikes(self):
        """Append scenario bicycles once, before SpawnChecks or the first actor."""
        from .decision_bike_native import install
        return install(self)

    def destroy_actor(self,actor):
        """Release a registered body before subsequent same-tick queries."""
        if not self.world.physics._free.alive:raise RuntimeError("Closed scene")
        fn=self.world.physics.lib.px_fleet_destroy_actor
        fn.argtypes=[C.c_void_p,C.c_int]
        fn.restype=C.c_int
        code=fn(self.world.physics.handle,actor.id)
        if code<0:raise RuntimeError(f"Cannot retire Drive4W {actor.id} ({code})")
        return bool(code)

    def supported(self,wp,model=None):
        t=wp.transform
        p=t.location
        pose=np.array([p.x,p.y,p.z,math.radians(t.rotation.yaw)],np.float32)
        if not self.world.physics._free.alive:
            raise RuntimeError('Closed scene')
        args=(self.world.physics.handle,pose.ctypes.data)
        if model is None:
            fn=self.world.physics.lib.px_fleet_support
            fn.argtypes=[C.c_void_p,C.c_void_p]
        else:
            fn=self.world.physics.lib.px_fleet_support_model
            fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int]
            args+= (self._ensure_models()[model],)
            if hasattr(self.world.physics.lib,'px_fleet_support_pose'):
                fn=self.world.physics.lib.px_fleet_support_pose
                fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int,C.c_float,C.c_float]
                args+=(math.degrees(t.rotation.pitch),math.degrees(t.rotation.roll))
        fn.restype=C.c_int
        result=fn(*args)
        if result<0: raise RuntimeError('Could not inspect the road at spawn')
        return result>0

    def ego_rotation(self,r):
        if not self.world.physics._free.alive: raise RuntimeError('Closed scene')
        gears=getattr(self.world.physics.lib,'px_fleet_ego_gears',None)
        if gears is not None and self.model_ids is not None:
            gears.argtypes=[C.c_void_p,C.c_int]
            gears.restype=C.c_int
            if gears(self.world.physics.handle,self.model_ids['vehicle.lincoln.mkz_2020']):
                raise RuntimeError('Incompatible measured MKZ transmission')
        fn=self.world.physics.lib.px_fleet_ego_rotation
        fn.argtypes=[C.c_void_p,C.c_float,C.c_float,C.c_float]
        fn.restype=C.c_int
        if fn(self.world.physics.handle,math.degrees(r.pitch),r.yaw,math.degrees(r.roll)):
            raise RuntimeError('Invalid raw route starting rotation')

    def request(self,slot,actor):
        """Forward a one-shot world-space transform or velocity before this tick."""
        if not self.world.physics._free.alive:
            raise RuntimeError('Closed scene')
        t,v=getattr(actor,'teleport',None),getattr(actor,'velocity_request',None)
        if t is None and v is None:
            return
        full=getattr(self.world.physics.lib,'px_fleet_request_rotator',None)
        pose=None
        if t is not None:
            p,r=t.location,t.rotation
            if full is not None:
                pose=(C.c_float*6)(p.x,p.y,p.z,math.degrees(getattr(r,"pitch",0.)),r.yaw,
                                    math.degrees(getattr(r,"roll",0.)))
            else:
                pose=(C.c_float*4)(p.x,p.y,p.z,math.radians(r.yaw))
        velocity=None if v is None else (C.c_float*3)(v.x,v.y,v.z)
        for values in (pose,velocity):
            if values is not None and any(not math.isfinite(C.c_float(x*100.).value) for x in values):
                raise ValueError('Invalid actor request in PhysX units')
        fn=full if full is not None else self.world.physics.lib.px_fleet_request
        fn.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_void_p]
        fn.restype=C.c_int
        if fn(self.world.physics.handle,slot,actor.id,pose,velocity):
            raise RuntimeError('Fleet actor changed while applying a scenario command')

    def manual_gear(self,slot,actor,gear):
        """Request neutral or a forward gear for the next input frame only."""
        p=self.world.physics
        if not p._free.alive:raise RuntimeError('Closed scene')
        if (not isinstance(gear,(int,np.integer)) or isinstance(gear,bool)
                or not 0<=gear<31 or not 0<actor.id<2**24 or not 0<=slot<self.n):
            raise ValueError('Invalid slot, actor or manual gear')
        fn=p.lib.px_fleet_manual_gear
        fn.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int]
        fn.restype=C.c_int
        rc=fn(p.handle,slot,actor.id,int(gear))
        if rc:raise ValueError(f'Cannot set gear for physical slot {slot} ({rc})')

    def gear_state(self,slot):
        """Read current gear, target gear and automatic mode from PhysX."""
        p=self.world.physics
        if not p._free.alive:raise RuntimeError('Closed scene')
        if not 0<=slot<self.n:raise ValueError('Invalid slot')
        fn=p.lib.px_fleet_gear_state
        fn.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int]
        fn.restype=C.c_int
        state=(C.c_int*3)()
        if fn(p.handle,slot,state,3):raise ValueError('No such physical drive')
        return state[0],state[1],bool(state[2])

    def constant(self,slot,actor):
        """CARLA VehicleVelocityControl runs once before simulation in local axes."""
        if not self.world.physics._free.alive: raise RuntimeError('Closed scene')
        fn=self.world.physics.lib.px_fleet_constant
        fn.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p]
        fn.restype=C.c_int
        v=actor.constant_velocity
        if fn(self.world.physics.handle,slot,actor.id,(C.c_float*3)(v.x,v.y,v.z)):
            raise RuntimeError('VehicleVelocityControl lost its physical actor')

    def handbrake(self,slot,actor,enabled):
        if not self.world.physics._free.alive: raise RuntimeError('Closed scene')
        fn=self.world.physics.lib.px_fleet_handbrake
        fn.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int]
        fn.restype=C.c_int
        if fn(self.world.physics.handle,slot,actor.id,int(enabled)):
            raise RuntimeError('Invalid parking brake actor')

    def setup_event(self,slot,ident,join_after,*,move_after=-1,brake_after=-1,location=None):
        """Schedule a setup-only CDP spawn, position request and brake in completed ticks."""
        if not self.world.physics._free.alive:raise RuntimeError('Closed scene')
        fn=self.world.physics.lib.px_fleet_setup_event
        fn.argtypes=[C.c_void_p]+[C.c_int]*5+[C.POINTER(C.c_float)]
        fn.restype=C.c_int
        if location is not None and (len(location)!=3 or not np.isfinite(location).all()):
            raise ValueError("Expected finite xyz for set_location")
        pos=None if location is None else (C.c_float*3)(*location)
        status=fn(self.world.physics.handle,slot,ident,join_after,move_after,brake_after,pos)
        if status:raise ValueError(f"Invalid setup event for slot {slot} ({status})")

    def birth(self):
        """Post-tick q and vz for every settling frame, ego first, then slots."""
        if not self.world.physics._free.alive:
            raise RuntimeError('Closed scene')
        fn=self.world.physics.lib.px_fleet_birth
        fn.argtypes=[C.c_void_p,C.c_void_p,C.c_int]
        fn.restype=C.c_int
        count=fn(self.world.physics.handle,None,0)
        width=getattr(self,'_birth_slots',self.n)+1
        if count<=0 or count%(width*8):
            raise RuntimeError("Invalid or unavailable fleet birth trace")
        out=np.empty((count//(width*8),width,8),np.float32)
        if fn(self.world.physics.handle,out.ctypes.data,out.size)!=out.size:
            raise RuntimeError('Fleet birth trace width or length changed')
        return out

    def control(self,rows,*,initial=False,lift=None,models=None,tilt=None,rotators=None):
        """[id, spawn_x,spawn_y,spawn_z,spawn_yaw, steer,throttle,brake].

        Only consumed for a new ID: spawn xyz in metres and yaw in radians.
        Supply rotators in original [pitch,yaw,roll] degrees to bypass the
        float32 radian round trip. Legacy tilt uses [pitch,roll] degrees.
        Call initial=True before reset for simultaneous neutral settling.
        """
        if not self.world.physics._free.alive:
            raise RuntimeError('Closed scene')
        a=np.ascontiguousarray(rows,dtype=np.float32)
        if a.ndim!=2 or a.shape[1]!=8 or len(a)>1024 or not np.isfinite(a).all():
            raise ValueError('Expected [slots,8] rows')
        ids=a[a[:,0]>0,0]
        if len(set(ids.tolist()))!=len(ids):
            raise ValueError('Duplicate physical actor')
        if lift is None:
            lift=.5 if initial else .2
        args=(self.world.physics.handle,a.ctypes.data,len(a),initial,lift)
        if rotators is not None and (models is None or tilt is not None):
            raise ValueError('Original rotators require models and exclude tilt')
        if models is None:
            status=self._set(*args)
        else:
            if len(models)!=len(a) or any(bool(m)!=bool(k) for m,k in zip(models,a[:,0].tolist())):
                raise ValueError('One registered model per occupied fleet slot is required')
            self._ensure_models()
            codes=np.array([self.model_ids[m] if m else 0 for m in models],np.int32)
            args+=(codes.ctypes.data,)
            if rotators is not None:
                angles=np.ascontiguousarray(rotators,dtype=np.float32)
                if angles.shape!=(len(a),3) or not np.isfinite(angles).all():
                    raise ValueError('Expected one pitch/yaw/roll triple in degrees per slot')
                fn=self.world.physics.lib.px_fleet_set_rotators
                fn.argtypes=self._set.argtypes+[C.c_void_p,C.c_void_p]
                args+=(angles.ctypes.data,)
            elif tilt is None:
                fn=self.world.physics.lib.px_fleet_set_multi
                fn.argtypes=self._set.argtypes+[C.c_void_p]
            else:
                angles=np.ascontiguousarray(tilt,dtype=np.float32)
                if angles.shape!=(len(a),2) or not np.isfinite(angles).all():
                    raise ValueError('Expected one pitch/roll pair in degrees per slot')
                fn=self.world.physics.lib.px_fleet_set_poses
                fn.argtypes=self._set.argtypes+[C.c_void_p,C.c_void_p]
                args+=(angles.ctypes.data,)
            fn.restype=C.c_int
            status=fn(*args)
        if status:
            raise RuntimeError(f'Invalid physical fleet {status}')
        self.n=len(a)
        if initial:self._birth_slots=self.n

    def read(self,*,rotator=False):
        """id, q[7], control gear, rpm, supports[4], wheel rates[4], inputs[3], vz, mass, pitch/roll deg.

        With native rotator support, rotator=True appends yaw in UE degrees.
        """
        if not self.world.physics._free.alive:
            raise RuntimeError('Closed scene')
        extended=rotator and self._rotator is not None
        a=np.empty((self.n,26 if extended else 25),np.float32)
        reader=self._rotator if extended else self._read
        status=reader(self.world.physics.handle,self.n,a.ctypes.data)
        if status or not np.isfinite(a).all():
            raise RuntimeError(f'Invalid fleet state {status}')
        return a
