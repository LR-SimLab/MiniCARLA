"""Fixed-step PhysX world for Town01 route 2 and B2D corridors, optionally with Drive4W traffic.

No policy, Torch, renderer, server or reference trace dependency. Coordinates are
CARLA world metres. The static vehicle and road package is specific to this route.
"""
from pathlib import Path
from typing import NamedTuple
import hashlib
import json

import numpy as np

from . import physx, ue_scene
from .cooked import load_scene, digest
from functools import lru_cache
from .maps import load_map

BUNDLE = Path(__file__).resolve().parents[2] / 'data/mkz-route2-full'
ROUTE_SHA = 'b73fde31d53695f9ec8e287b1a7e2b494f7be1e9843282c4c4e7628a7c7a1359'
MANIFEST_SHA = '7a291aa85c57b3cae3ee853c578f08892a5e441fb4cbbeb2cfe22ed049e27c76'
ASSETS = dict(native_road_instances=128, native_road_faces=5176,
              static_sha256='1ca21550dee07eb5a5f7b8bfad0000e369d8a6f3198ac1a042b044107eeb2eaf')


class AppliedControl(NamedTuple):
    steer: float
    throttle: float
    brake: float
    gear: int


@lru_cache(2)
def _native_scene(bundle,revision):
    """Verified inputs only. The C++ side creates all scene and solver state."""
    _,scene,metadata=load_scene(bundle,include_gpu=False)
    if scene["mesh_only"] and len(scene["triangles"])==metadata["counts"]["road_faces"]:
        # The raw SDK tile streams replace all flattened triangles. Do not
        # retain a second copy or scan unused vertices on every instantiation.
        scene["triangles"]=np.empty((0,3),np.int32)
        scene["vertices"]=scene["vertices"][:3].copy()
    return scene,metadata


class MKZWorld:
    """Route-specific diagnostic world. reset and step return x,y,z,yaw,vx,vy,yaw_rate.

    Angles are radians. Step exactly once per control, even if the finish line is
    passed. Further diagnostics are available through the underlying PhysX API.
    """
    dt = .05
    substeps = 5

    def __init__(self, *, collision_sensor=False, route_id=None,fleet=False,previous_origin_cm=(0,0,0)):
        self.fleet=bool(fleet)
        collision_sensor=bool(collision_sensor or fleet)
        self.route_id=None if route_id is None else str(route_id)
        self.town='Town01'
        if self.route_id is None:
            self.route = load_map('Town01').route(2)[20:].copy()
            if len(self.route)!=493 or hashlib.sha256(self.route.tobytes()).hexdigest()!=ROUTE_SHA:
                raise ValueError('Unexpected route or map cache')
            bundle=BUNDLE
            if digest(bundle/'manifest.json')!=MANIFEST_SHA:
                raise ValueError('Unexpected Town01 route 2 asset manifest')
            expected=ASSETS
        else:
            from .b2d_map_assets import load_route_assets
            assets=load_route_assets(self.route_id)
            self.route=assets.route.copy()
            self.town=assets.town
            bundle=assets.cooked_folder
            if bundle is None:
                raise FileNotFoundError(f'No original cooked collision bundle for {assets.town} route {assets.id}')
            meta=json.loads((bundle/'manifest.json').read_text(encoding='utf8'))
            source=meta['b2d']
            if (source['id']!=self.route_id or source['town']!=assets.town or
                source['route_sha256']!=hashlib.sha256(self.route.tobytes()).hexdigest() or
                source['xodr_sha256']!=assets.summary['xodr_sha256'] or
                meta['spawn']!={'height_m':.5,'ticks':13,'dt':.05}):
                raise ValueError('Different road or spawn for this Bench2Drive geometry')
            expected=dict(native_road_instances=len(meta['mesh']),
                          native_road_faces=sum(t['triangles'] for t in meta['mesh']),
                          static_sha256=ue_scene.static_digest(bundle))
        self.bundle=bundle
        self.route.setflags(write=False)
        scene,metadata=_native_scene(bundle,ue_scene._revision(
            bundle,"manifest.json","scene.npz","vehicle.json","filters.json"))
        self.query_first_face = metadata['query_first_face']
        iterations = scene['vehicle_calibration']['substeps']
        ue_scene.enable(sensor=collision_sensor,fleet=fleet)
        self.collision_sensor=collision_sensor
        self.physics = physx.PhysX(1,dt=self.dt,substeps=self.substeps,threads=1,
                                   vehicle=bundle/'vehicle.json',runtime='carla-0.9.15',
                                   vehicle_iterations=(iterations['low'],iterations['high']))
        try:
            self.physics.set_routes(self.route,np.array([[0,len(self.route)]],np.int32))
            self.assets = ue_scene.install(self.physics,bundle,scene)
            if self.assets!=expected:
                raise ValueError('Unexpected cooked geometry')
            self.overlay_labels={}
            self.origin_cm=(0,0,0)
            if self.fleet:
                from .fleet import install_static, set_origin
                self.overlay_labels=install_static(self)
                if self.route_id and hasattr(self.physics.lib,"px_fleet_origin"):
                    from .large_map import initial_origin
                    from .bench_world import vehicle_spawn_offset
                    from .fleet_spawn import spawn_z
                    # RouteScenario adds 0.5 m before CDP requests the hero.
                    # A later parking relocation is not the initial spawn.
                    pos=self.route[0,:3].astype(np.float64)
                    pos[2]=spawn_z(pos[2],.5,vehicle_spawn_offset())
                    origin=initial_origin(self.town,pos,previous_origin_cm)
                    if any(origin):
                        set_origin(self,origin,previous_origin_cm)
            self.runtime = physx.runtime_info()
        except BaseException:
            self.physics.close()
            raise
        self.frame = None
        self.last_control = None

    def reset(self,*,pose=None):
        poses=self.route[:1,:4] if pose is None else np.asarray([pose],dtype=np.float32)
        if poses.shape!=(1,4) or not np.isfinite(poses).all():
            raise ValueError("Expected a finite spawn [x,y,z,yaw]")
        state = self.physics.reset(poses=poses)[0]
        self.frame = 0
        self.last_control = None
        return state

    def step(self, control):
        if self.frame is None:
            raise RuntimeError('Call reset before the first control')
        a = np.asarray(control,dtype=np.float32)
        if a.shape!=(3,):
            raise ValueError('Expected [steer,throttle,brake]')
        # DefaultMovementComponent::ProcessControl samples GetCurrentGear at
        # TG_PrePhysics. A post-step telemetry reading is a different signal.
        gear = int(self.physics.telemetry()[0,1])
        state = self.physics.step(a[None])[0]
        self.last_control = AppliedControl(*map(float,a),gear)
        self.frame += 1
        return state

    def close(self):
        self.physics.close()
        self.frame = None

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()
