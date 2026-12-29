"""Verified CARLA cooked hulls and per-model PhysX 3.4 setup. No replay dependency."""
import ctypes as C
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]/'data/fleet-vehicles'
_MEASURED_SHA256="5fd57a94e8bbcee5194bb6dd162d81918fef2dc6ec8afe1a500e2415bb7073b5"
_RATE_SHA256="aa878c634c5c7c870359f039ecb42c7818c6125e2a38d8f48f385a063406e504"


@lru_cache(1)
def _rate_overrides():
    """Read the verified cooked overrides once. Untagged rates use UE defaults."""
    raw=(ROOT.parent/"decision-rates.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=_RATE_SHA256:
        raise ValueError("Unexpected movement rates, check tools/decision_rates.py")
    doc=json.loads(raw)
    if doc["schema"]!=1 or doc["order"]!=["ThrottleInputRate","BrakeInputRate",
                                           "HandbrakeInputRate","SteeringInputRate"]:
        raise ValueError("Unsupported movement rates")
    result={}
    for key,values in doc["overrides"].items():
        if hashlib.sha256((ROOT/key/"vehicle.json").read_bytes()).hexdigest()!=doc["models"][key]:
            raise ValueError("Movement CDO mismatch for "+key)
        row=np.asarray(values,np.float32)
        if row.shape!=(8,) or not np.isfinite(row).all() or np.any(row<0):
            raise ValueError("Invalid movement rates for "+key)
        row.setflags(write=False)
        result[key]=row
    return result


@lru_cache(1)
def catalog():
    raw=(ROOT/'runtime.json').read_bytes()
    data=json.loads(raw)
    path=ROOT/'derived.json'
    data['derived_ids']=frozenset()
    if not path.is_file() or os.environ.get('CARLA_LITE_DECISION_ASSETS','1')!='1':
        return data
    # Archived fleet builds use the original one-hull ABI.
    from .physx import FLEET_LIBRARY, DECISION_PHYSX, _DECISION_SOURCES
    manifest=FLEET_LIBRARY.with_name('runtime.json')
    if (FLEET_LIBRARY!=DECISION_PHYSX or not manifest.is_file() or
            json.loads(manifest.read_bytes())['plugin_source_sha256'] not in _DECISION_SOURCES):
        return data
    pack=json.loads(path.read_bytes())
    models=pack['models']
    names={r['id'] for r in data['catalog']['catalog']}
    if (pack['schema']!=1 or pack['measured_sha256']!=hashlib.sha256(raw).hexdigest() or
            models.keys() & data['models'].keys() or not models.keys()<=names or
            any(v['physx']['blueprint']!=k or v.get('source')!='ue426_cooked'
                for k,v in models.items())):
        raise ValueError('Incompatible or overlapping derived Drive4W pack')
    # Stable numeric codes for existing captures. Only the new models append.
    data['models'].update(models)
    data['derived_ids']=frozenset(models)
    return data


def selector(town,gaps,*,vehicle_order=None):
    from .b2d_blueprints import BackgroundBlueprints
    data=catalog()
    counts=ROOT/'spawn_counts.json'
    towns=json.loads(counts.read_bytes()) if counts.is_file() else {}
    seed_config=dict(data['catalog'])
    if vehicle_order is not None:
        # LibCarla BlueprintLibrary.filter iterates an unordered_map. Preserve
        # the target client's actual order without changing catalog metadata,
        # the RNG, physical model coverage, or legacy Win64 walker validation.
        by_name={row["id"]:row for row in seed_config["catalog"]}
        order=tuple(vehicle_order)
        if len(order)!=len(by_name) or set(order)!=set(by_name):
            raise ValueError("Expected the complete original vehicle blueprint permutation")
        seed_config["catalog"]=[by_name[name] for name in order]
    if town in towns:
        seed_config['spawn_count']=towns[town]
    elif town!='Town01':
        gaps.add('town_spawn_count_unverified')
    return BackgroundBlueprints(**seed_config,available=data['models'])


def encode(model):
    """ModelData wire format. The SDK curves have bounded, zero-filled arrays."""
    p,c=model['physx'],model['physics_control']
    def pad(xs,n):
        if not 0<len(xs)<=n: raise ValueError('Unsupported SDK curve')
        return [*xs,*([0.]*(n-len(xs)))]
    if (len(c['steering_curve'])!=4 or len(p['wheels'])!=4 or p['antiroll'] or
            any(w['tire_friction']!=3.5 for w in c['wheels']) or
            any(w['filter'][1:]!=[0,0,12582915] for w in p['wheels']) or
            any(s['simulation_filter']!=[0]*4 for s in p['shapes'][1:] if not s.get('hull'))):
        raise ValueError('Model needs different steering, tire table or filter support')
    values=[c['mass'],c['drag_coefficient'],*model['drag_size_cm'],*model['nudge'],
            *(100*x for x in p['com']),100*p['shapes'][0]['contact_offset_m'],
            *p['solver_iterations'],*p['damping'],p['max_angular_rad_s'],
            *(x for pair in c['steering_curve'] for x in pair),*p['engine'],p['curve_count'],
            *pad(p['curve'],16),len(p['gears']),*pad(p['gears'],32),*pad(p['up'],32),
            *pad(p['down'],32),p['final_ratio'],p['switch_time'],p['clutch'],*p['clutch_mode'],
            *p['diff'],p['diff_type'],*p['ackermann'],*p['load_filter'],*p['substeps'],p['min_slip']]
    for w in p['wheels']:
        for key in ('suspension','wheel','tire','travel','susp_force','tire_force','centre'):
            values.extend(w[key])
    arr=np.asarray(values,np.float32)
    if arr.shape!=(324,) or not np.isfinite(arr).all():
        raise ValueError('Invalid Drive4W setup')
    return arr


@lru_cache(128)
def _stream(file, sha256):
    path=(ROOT/file).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError('Invalid hull filename')
    stream=path.read_bytes()
    if not stream.startswith(b'NXS\x01CVXM') or hashlib.sha256(stream).hexdigest()!=sha256:
        raise ValueError(f'Cooked hull hash mismatch for {file}')
    return stream


def _record(key,model,*,appended=None):
    data=encode(model)
    stream=_stream(model['hull'],model['sha256'])
    p=model['physx']
    if p['blueprint']!=key:
        raise ValueError(f'Vehicle identity mismatch for {key}')
    body=p['shapes'][0]
    masks=np.array([body['simulation_filter'],body['query_filter'],
                    *(w['filter'] for w in p['wheels'])],np.uint32)
    if masks.shape!=(6,4):raise ValueError('Incomplete collision filters')
    extra=[s for s in p['shapes'][1:] if s.get('hull')]
    scale=tuple(model.get('inertia_scale',(1.,1.,1.)))
    second=None
    if len(extra)>1 and appended is None:
        raise ValueError('Additional hulls require the extended registration ABI')
    for i,s in enumerate(extra,1):
        if any(s[k]!=body[k] for k in ('query_filter','simulation_filter')):
            raise ValueError('Mixed body filters')
        h=_stream(s['hull'],s['sha256'])
        if i==1:
            second=(h,len(h),100*s['contact_offset_m'],*scale)
        else:
            appended.append((i,h,len(h),100*s['contact_offset_m'],bytes.fromhex(s['sha256']),32))
    if not extra and scale!=(1.,1.,1.):
        second=(None,0,0.,*scale)
    return key,data,stream,masks,second


@lru_cache(1)
def _records():
    # Cooked bytes, packed model data and filters are immutable and identical
    # across independent scenes. Do no filesystem work in the actor spawn loop.
    return tuple(_record(k,v) for k,v in catalog()['models'].items())


def _inertia_row(inverse):
    """SDK stores 1/I. Its setter accepts the three principal moments in kg cm²."""
    inv=np.asarray(inverse,np.float32)
    if inv.shape!=(3,) or not np.isfinite(inv).all() or np.any(inv<=0):
        raise ValueError("Expected finite positive principal inverse inertia")
    with np.errstate(over="raise",divide="raise"):
        inertia=np.float32(1.)/inv
        if not np.array_equal(np.float32(1.)/inertia,inv):
            raise ValueError("Captured inverse inertia did not survive the SDK round trip")
    row=np.concatenate((inertia,inv))
    row.setflags(write=False)
    return row


@lru_cache(1)
def _measured_inertias():
    raw=(ROOT/"runtime.json").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=_MEASURED_SHA256:
        raise ValueError("Verify the CARLA Drive4W capture before using measured inertia")
    return {name:_inertia_row(model["physx"]["inverse_mass_inertia"][:3])
            for name,model in json.loads(raw)["models"].items()}


def install(fleet,*,models=None):
    records=_records() if models is None else (_record(k,v) for k,v in models.items())
    return _register(fleet,records,measured=models is None)


def _register(fleet,records,start=1,*,measured=False):
    physics=fleet.world.physics
    fn=physics.lib.px_fleet_register
    fn.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int,C.c_char_p,C.c_int,C.c_void_p,C.c_int]
    fn.restype=C.c_int
    # Archived fleets predate CDO rates and only have the original models.
    rate_fn=getattr(physics.lib,"px_fleet_input_rates",None)
    inertia_fn=getattr(physics.lib,"px_fleet_recorded_inertia",None) if measured else None
    inertias={}
    if inertia_fn is not None:
        inertia_fn.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int]
        inertia_fn.restype=C.c_int
        inertias=_measured_inertias()
    overrides={}
    if rate_fn is not None:
        rate_fn.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int]
        rate_fn.restype=C.c_int
        overrides=_rate_overrides()
    ids={}
    for code,(key,data,stream,masks,extra) in enumerate(records,start):
        status=fn(physics.handle,code,data.ctypes.data,len(data),stream,len(stream),masks.ctypes.data,masks.size)
        if status: raise RuntimeError(f'Cannot register {key}, SDK status {status}')
        if extra:
            ext=physics.lib.px_fleet_body_extra
            ext.argtypes=[C.c_void_p,C.c_int,C.c_char_p,C.c_int,*([C.c_float]*4)]
            ext.restype=C.c_int
            status=ext(physics.handle,code,*extra)
            if status:raise RuntimeError(f'Cannot register body {key}, SDK status {status}')
        if key in inertias:
            row=inertias[key]
            status=inertia_fn(physics.handle,code,row.ctypes.data,row.size)
            if status:raise RuntimeError(f'Cannot register inertia for {key}, SDK status {status}')
        if key in overrides:
            row=overrides[key]
            status=rate_fn(physics.handle,code,row.ctypes.data,row.size)
            if status:raise RuntimeError(f'Cannot register input rates for {key}, SDK status {status}')
        ids[key]=code
    return ids


def movement_input(fleet,slot,actor_id):
    """Read the movement component's frame inputs before SDK pad smoothing.

    The four values are throttle, brake, handbrake and steering.
    """
    physics=fleet.world.physics
    if not physics._free.alive:raise RuntimeError('Closed scene')
    fn=physics.lib.px_fleet_movement_input
    fn.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_void_p,C.c_int]
    fn.restype=C.c_int
    out=np.empty(4,np.float32)
    if fn(physics.handle,slot,actor_id,out.ctypes.data,out.size):
        raise ValueError('Stale or invalid fleet slot')
    return out


def hull_count(fleet,slot):
    physics=fleet.world.physics
    if not physics._free.alive:raise RuntimeError('Closed scene')
    fn=physics.lib.px_fleet_hull_count
    fn.argtypes=[C.c_void_p,C.c_int]
    fn.restype=C.c_int
    result=fn(physics.handle,slot)
    if result<0:raise ValueError('No such active fleet slot')
    return result


def profile(fleet,slot):
    physics=fleet.world.physics
    if not physics._free.alive: raise RuntimeError('Closed scene')
    fn=physics.lib.px_fleet_profile
    fn.argtypes=[C.c_void_p,C.c_int,C.c_void_p,C.c_int]
    fn.restype=C.c_int
    result=np.empty(23,np.float32)
    if fn(physics.handle,slot,result.ctypes.data,len(result)):
        raise ValueError('No such active fleet slot')
    return result
