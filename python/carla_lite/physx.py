"""NVIDIA PhysX 3.4 CPU reference, optionally using the shipped 0.9.15 core. See docs/physx.md for calibration limits."""
import ctypes as c
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import weakref

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
LIBRARY = _ROOT / "build-physx" / ("Release/lite_physx.dll" if sys.platform == "win32" else "liblite_physx.so")


STOCK_LIBRARY=_ROOT/"build-physx-stock/Release/lite_physx.dll"
TRAFFIC_LIBRARY=_ROOT/"build-physx-traffic/Release/lite_physx.dll"
MINI_LIBRARY=_ROOT/"build-physx-mini/Release/lite_physx.dll"
FLEET_LIBRARY=_ROOT/"build-physx-fleet/Release/lite_physx.dll"
MULTI_LIBRARY=_ROOT/"build-physx-multi/Release/lite_physx.dll"
DECISION_PHYSX=_ROOT/"build-physx-decision/Release/lite_physx.dll"
if MULTI_LIBRARY.with_name('runtime.json').is_file():
    FLEET_LIBRARY=MULTI_LIBRARY
if os.environ.get("CARLA_LITE_DECISION_PHYSX","1")=="1" and DECISION_PHYSX.with_name('runtime.json').is_file():
    FLEET_LIBRARY=DECISION_PHYSX
_FLEET_PLUGIN_SHA256='53668840022289cb0c97e1a05f3ad809e54e9b76e3628f4bbe9badcda2d38a33'
_MULTI_PLUGIN_SHA256='c33e07d7ed54bb56083215d42a1bd5390b004bb5a9059f5e4a5c53f14768df54'
STOCK_BIN=_ROOT/".sources/server/WindowsNoEditor/Engine/Binaries/ThirdParty/PhysX3/Win64/VS2015"
_CARLA_ENGINE_REVISION="e9d9e60c85f643e10eeb03f42f61554d18dcb30f"
_CARLA_LINK_SHA256="be5c3eb025afa1bb5c9d3896e41d9c2b32f0b8dfc6e7c62a1adbd5d7d30fc23a"
_CARLA_PLUGIN_SHA256="7bfd4729e2d27498c25d1c81609c7988151365e97b5f3fa0e1d140a5ee10b628"
# Separate pins keep archived single-vehicle and fleet evidence reproducible.
# Both current generated variants include the original SIMD VectorMod body.
_UE_ANGLES_SHA256="a0dabef51ec5c05f2a3b6303e68e6678cf7dc5fa41049bf9d4216f152676a4fb"
_FLEET_ANGLES_SHA256="d2c653d2a2c0013c49b310a4189e0c8fa87ed7f796ecf5edf84e3420fc004ebf"
_UE_MASS_SHA256="74780f17e25f78f531bcd6455bb4952c8c252b801aa05865bf46cd2fbc716fcc"
_FLEET_MASS_SHA256="be2a644db45002d77bfcf064260f731d63d5e54765f300d4ad001a9ab5e21d01"
_UE_BODY_SHA256="dbb7d91ecb1884275aef1d75d946b9c161196b161c9dd6a1ca5c156523cba4c3"
_FLEET_ROOT_ROTATION_SHA256="c89cd370d6d5331ceb8d5f3bdf1e9f0572c31e5d6054df36f18fe2b3c01293ea"
_FLEET_ROOT_OFFSET_SHA256="0917adc47bec7ca21de7b747f3fe32f4d6ef5c9a6ce3f54a2141ab3f5a3df2bf"
_FLEET_BODY_SHA256="00eff2eb673c9461c4b2f320941727da619a1fcaa5bdad6bfbb8702468871382"
_UE_OVERRIDE_SHA256="82adde3a65b614b8c7d21df3980ea4b449bbb3342b7b56cc60faa49350efbb91"
_FLEET_DOOR_SHA256="37ca2e296e28b3255849335f0d14cd2231d05cb38edc6cca9737c2ec2c662788"
_UE_CACHE_SHA256="ce5e2e2b7f87b048f92cf60135cd6038497fd5232eecea07dcec0e239ab9353e"
_FLEET_PRIOR_OBSERVER_SHA256="bf5a06f0a977960129d0624bc3e62b9e0dcff501fbf0b4862fa33de4e87e12c3"
_FLEET_PRIOR_DRIVE_SHA256="48cbc9c1e6304c0c771f1517d09786b031bc411fb191d47ac2d840b567d3657d"
_FLEET_PRIOR_BONES_SHA256="5fdec4b07c29c375dd3e46883385b454a9ca3b98fbc518b17460995772e0fd80"
_FLEET_CACHE_SHA256="e33cd8b61e3b196415844e125e305e1847d03f9bf381a8be5d673fec303cb66b"
_DECISION_SOURCES=frozenset((_FLEET_PRIOR_BONES_SHA256,_FLEET_CACHE_SHA256))
# Pin the original Win64 release at build time. Running the independently
# packaged adapter requires no CARLA executable, UE installation or source tree.
_STOCK_SHA256={
    "PhysX3_x64.dll": "09c50ddccf9b31dcf97e57505f0b4616c8a963b6d4502ce10d836f0c460a1b00",
    "PhysX3Common_x64.dll": "1ed491817611f251cdea84d438ccd9d9ab8cb7cf42a1ecd7476834b7bbe53be4",
    "PhysX3Cooking_x64.dll": "bff31ef9eaded496fecdb1e2f89f3108b9529d6e221e56d53c7321cf2575bcd4",
    "PxFoundation_x64.dll": "7690c1572c74cf8029258fa1feeb00ba938d6a6c4b5fea34b9fb421224672dbe",
    "PxPvdSDK_x64.dll": "39a7088bb1cb810fc2d6e461d3517339b34769d61ae5447df9ec3a629e048cf5"
}
_active=None
_identity={}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select_runtime(runtime, *, traffic=None, sensor=None, fleet=None):
    """Select before creating any scene. Different releases must not share a process."""
    global _active, LIBRARY
    if runtime not in ("sdk","carla-0.9.15"):
        raise ValueError("Expected sdk or carla-0.9.15")
    if _active is not None and _active!=runtime:
        raise RuntimeError("Start a fresh process to change the PhysX runtime")
    if runtime=='carla-0.9.15':
        if fleet is None:
            fleet = traffic is None and sensor is None and LIBRARY==FLEET_LIBRARY
        if sensor is None:
            sensor = traffic is None and LIBRARY==MINI_LIBRARY
        if traffic is None:
            traffic = LIBRARY==TRAFFIC_LIBRARY
        new=FLEET_LIBRARY if fleet else MINI_LIBRARY if sensor else TRAFFIC_LIBRARY if traffic else STOCK_LIBRARY
        if _active and LIBRARY!=new and _load.cache_info().currsize:
            raise RuntimeError("Select a single stock adapter per process before loading PhysX")
        if sys.platform!='win32' or not new.exists():
            raise FileNotFoundError("Build with tools/build_stock_core.py"+
                                    (" --target fleet" if fleet else " --target mini" if sensor else " --target traffic" if new==TRAFFIC_LIBRARY else ""))
        LIBRARY=new
    _active=runtime


def runtime_info():
    return dict(_identity)


def _stock_modules():
    # Windows may reuse a previously loaded DLL with the same file name.
    # Check the actual current-process module path, not only the build folder.
    dll=c.WinDLL("kernel32",use_last_error=True)
    dll.GetModuleHandleW.argtypes=[c.c_wchar_p]
    dll.GetModuleHandleW.restype=c.c_void_p
    dll.GetModuleFileNameW.argtypes=[c.c_void_p,c.c_wchar_p,c.c_uint32]
    loaded={}
    for filename in ('PhysX3_x64.dll','PhysX3Common_x64.dll','PhysX3Cooking_x64.dll','PxFoundation_x64.dll','PxPvdSDK_x64.dll'):
        handle=dll.GetModuleHandleW(filename)
        if not handle:
            continue
        path=c.create_unicode_buffer(32768)
        if not dll.GetModuleFileNameW(handle,path,len(path)):
            raise OSError(c.get_last_error())
        digest=_digest(Path(path.value))
        if digest!=_STOCK_SHA256[filename]:
            raise RuntimeError("Different version already loaded: "+filename)
        loaded[filename]=digest
    return loaded


@lru_cache(maxsize=1)
def _load():
    select_runtime(_active or "sdk")
    if _active=="carla-0.9.15":
        manifest=json.loads(LIBRARY.with_name("runtime.json").read_text())
        if LIBRARY==TRAFFIC_LIBRARY and manifest.get("variant")!="traffic":
            raise RuntimeError("Expected dedicated live traffic adapter")
        if LIBRARY==MINI_LIBRARY and (manifest.get("variant")!="mini" or not manifest.get("collision_source")):
            raise RuntimeError("Expected Mini CARLA collision adapter")
        if LIBRARY==FLEET_LIBRARY and (manifest.get("variant")!="fleet" or not manifest.get("collision_source")):
            raise RuntimeError("Expected fleet adapter")
        inputs=manifest.get("link_inputs",{})
        fleet_sources={_MULTI_PLUGIN_SHA256,_FLEET_ANGLES_SHA256,_FLEET_MASS_SHA256,_FLEET_ROOT_ROTATION_SHA256,
                       _FLEET_ROOT_OFFSET_SHA256,_FLEET_BODY_SHA256,_FLEET_DOOR_SHA256,
                       _FLEET_PRIOR_OBSERVER_SHA256,_FLEET_PRIOR_DRIVE_SHA256}|_DECISION_SOURCES
        allowed=(_DECISION_SOURCES if LIBRARY==DECISION_PHYSX else
                 fleet_sources if LIBRARY==MULTI_LIBRARY else
                 fleet_sources|{_FLEET_PLUGIN_SHA256} if LIBRARY==FLEET_LIBRARY else
                 {_CARLA_PLUGIN_SHA256,_UE_ANGLES_SHA256,_UE_MASS_SHA256,_UE_BODY_SHA256,_UE_OVERRIDE_SHA256,_UE_CACHE_SHA256})
        link_digest=hashlib.sha256(json.dumps(inputs,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        if (manifest['stock']!=_STOCK_SHA256 or manifest['vehicle_revision']!=_CARLA_ENGINE_REVISION
                or link_digest!=_CARLA_LINK_SHA256
                or manifest.get("plugin_source_sha256") not in allowed
                or _digest(LIBRARY)!=manifest['adapter_sha256']
                or any(_digest(LIBRARY.with_name(f))!=h for f,h in _STOCK_SHA256.items())):
            raise RuntimeError("Stock PhysX runtime fingerprint mismatch")
        _stock_modules()
    if not LIBRARY.is_file():
        raise FileNotFoundError("Build the NVIDIA reference with python tools/physx_build.py")
    lib = c.CDLL(str(LIBRARY))
    _identity.update(runtime=_active,adapter_sha256=_digest(LIBRARY))
    if _active=="carla-0.9.15":
        modules=_stock_modules()
        if not {"PhysX3_x64.dll","PhysX3Common_x64.dll","PxFoundation_x64.dll"}<=modules.keys():
            raise RuntimeError("CARLA core did not load")
        lib.px_carla_engine_revision.argtypes=[]
        lib.px_carla_engine_revision.restype=c.c_char_p
        if lib.px_carla_engine_revision().decode("ascii")!=_CARLA_ENGINE_REVISION:
            raise RuntimeError("Unexpected CARLA engine headers or plugin revision")
        _identity.update(loaded_dll_sha256=modules,vehicle_revision=manifest['vehicle_revision'],
                         link_inputs=inputs,plugin_source_sha256=manifest["plugin_source_sha256"],
                         variant=manifest["variant"])
    ptr = c.c_void_p
    lib.px_create.argtypes = [c.c_int, c.c_int, c.c_int, c.c_float, ptr]
    lib.px_create.restype = ptr
    for name, count in (("px_destroy", 1), ("px_reset", 5), ("px_step", 3), ("px_telemetry", 2),
                        ("px_wheel_steer_deg", 2), ("px_suspension_contacts", 2),
                        ("px_suspension_substeps", 2), ("px_body_motion", 2)):
        f = getattr(lib, name)
        f.argtypes = [ptr] * count
        f.restype = None
    lib.px_routes.argtypes = [ptr, ptr, c.c_int, ptr]
    lib.px_routes.restype = c.c_int
    lib.px_contact_scene.argtypes = [ptr, ptr, c.c_int, ptr, c.c_int, c.c_int, ptr, c.c_int, ptr]
    lib.px_contact_scene.restype = c.c_int
    lib.px_contact_events.argtypes = [ptr, c.c_int, ptr, c.c_int]
    lib.px_contact_events.restype = c.c_int
    lib.px_tire.argtypes = [c.c_int, ptr, ptr]
    lib.px_tire.restype = c.c_int
    lib.px_profile.argtypes = [ptr, c.c_int, ptr, c.c_int]
    lib.px_profile.restype = c.c_int
    return lib


def _sedan(p, dims):
    """Map the reduced model's SI values into the CARLA API input representation."""
    if len(p["torque"]) != 5 or len(p["steering"]) != 4 or len(p["gears"]) != 6:
        raise ValueError("Expected sedan profile with 5 torque, 4 steering and 6 gear entries")
    return {
        "mass": p["mass"], "max_rpm": p["max_rpm"], "moi": p["engine_moi"],
        "drag_coefficient": p["air_area"]/(dims[1]*dims[2]), "clutch_strength": p["clutch"],
        "gear_switch_time": p["shift_time"], "final_ratio": p["final_ratio"],
        "damping_rate_full_throttle": .12, "damping_rate_zero_throttle_clutch_engaged": .12,
        "damping_rate_zero_throttle_clutch_disengaged": .12,
        "forward_gears": [{"ratio": r, "up_ratio": .86, "down_ratio": .32} for r in p["gears"]],
        "torque_curve": [[p["max_rpm"]*i/4, p["peak"]*t] for i, t in enumerate(p["torque"])],
        "steering_curve": [[54*i, v] for i, v in enumerate(p["steering"])],
        "wheels": [{"radius": p["radius"]*100, "max_brake_torque": p["brake_torque"]*factor,
                    "max_steer_angle": np.degrees(p["max_steer"]) if factor == 1 else 0,
                    "long_stiff_value": 10000, "lat_stiff_value": 18}
                   for factor in (1, 1, .65, .65)]}


def _params(vehicle, surface, com_height, spring, damper, compression, droop):
    # Synthetic engineering parameters are only for SDK tests without a CARLA export.
    data = {} if vehicle is None else (vehicle if isinstance(vehicle, dict)
                                      else json.loads(Path(vehicle).read_text(encoding="utf-8-sig")))
    dims = np.array(data.get("bounding_box", {}).get("extent", [2.3, .93, .70])) * 2
    wheelbase, track = 2.8, 1.60
    reduced = "front_split" in data
    if reduced:
        p = _sedan(data, dims)
        spring, damper, com_height = data["spring"], data["damper"], data["cg_height"]
        compression, droop = data["compression"], data["droop"]
        wheelbase, track = data["front"]+data["rear"], data["half_track"]*2
    else:
        p = data["physics_control"] if vehicle is not None else {}
    wheels = p.get("wheels", [{} for _ in range(4)])
    if len(wheels) != 4 or not p.get("use_gear_autobox", True):
        raise ValueError("PhysX reference supports automatic four-wheel vehicles only")
    if p and not reduced:
        pos = np.asarray([w["position"] for w in wheels], dtype=float) * .01
        if pos.shape != (4, 3):
            raise ValueError("Expected four wheel positions in CARLA world centimetres")
        wheelbase = np.linalg.norm(pos[:2].mean(0) - pos[2:].mean(0))
        track = np.linalg.norm(pos[::2] - pos[1::2], axis=1).mean()
    gears = ([[g["ratio"], g["up_ratio"], g["down_ratio"]] for g in p["forward_gears"]]
             if p else [[r, .70, .46] for r in (4, 2, 1.5, 1.1, 1)])
    torque = p.get("torque_curve", [[0, 400], [2000, 500], [6000, 400]])
    steer = p.get("steering_curve", [[0, 1], [20, .9], [60, .8], [120, .7]])
    values = [p.get("mass", 1500), *dims, wheelbase, track, com_height, spring, damper,
              compression, droop, p.get("drag_coefficient", .3), surface,
              p.get("max_rpm", 6000), p.get("moi", 1), p.get("damping_rate_full_throttle", .15),
              p.get("damping_rate_zero_throttle_clutch_engaged", 2),
              p.get("damping_rate_zero_throttle_clutch_disengaged", .35),
              p.get("gear_switch_time", .5), p.get("clutch_strength", 10), p.get("final_ratio", 4),
              len(gears), len(torque), len(steer)]
    if min(values[:11]) <= 0 or min(values[11:]) < 0 or min(values[13:15] + values[19:21]) <= 0:
        raise ValueError("Invalid vehicle or suspension parameters")
    for rows, n, width in ((gears, 12, 3), (torque, 8, 2), (steer, 8, 2)):
        if not 1 <= len(rows) <= n or np.shape(rows) != (len(rows), width):
            raise ValueError(f"Expected 1..{n} rows of width {width}")
        ar = np.asarray(rows, dtype=np.float32)
        if ar.min() < 0 or (width == 2 and np.any(np.diff(ar[:, 0]) <= 0)):
            raise ValueError("Invalid gear or curve values")
        values.extend(np.pad(ar, ((0, n-len(rows)), (0, 0))).ravel())
    if max(row[1] for row in torque) <= 0 or torque[-1][0] > values[13] or max(row[1] for row in steer) > 1:
        raise ValueError("Invalid normalized engine/steering range")
    if any(r[0] <= 0 or max(r[1:]) > 1 for r in gears):
        raise ValueError("Invalid forward gear")
    for i, w in enumerate(wheels):
        wheel = [w.get("radius", 34)*.01, w.get("max_brake_torque", 1600),
                 w.get("max_steer_angle", 35 if i < 2 else 0), w.get("damping_rate", .25),
                 w.get("tire_friction", 1), w.get("lat_stiff_max_load", 2),
                 w.get("lat_stiff_value", 17.9), w.get("long_stiff_value", 1000)]
        if min(wheel) < 0 or min(wheel[:1] + wheel[5:]) <= 0 or wheel[2] > 90:
            raise ValueError("Invalid wheel parameters")
        values.extend(wheel)
    if reduced:
        extras = [data[k] for k in ("front", "wheel_moi", "ix", "iy", "iz", "front_split",
                                    "steer_rate", "rolling")]
        if min(extras[:5]) <= 0 or data["rear"] <= 0 or min(extras[5:]) < 0 or extras[5] > 1:
            raise ValueError("Invalid inertia, axle geometry, front split or drag")
        values.extend([*extras, 1])
    else:
        from .vehicle import axle_distances
        front,_=axle_distances(p,wheelbase)
        # This term is not exported by CARLA. Preserve the original 20 kg disk
        # estimate unless a separate calibration explicitly requests an override.
        inertia = data.get("effective_wheel_moi_kg_m2")
        if inertia is not None and not 0 < inertia <= 100:
            raise ValueError("Effective wheel inertia must be in (0, 100] kg m^2")
        values.extend([front, inertia or 0, 0, 0, 0, .45, 2.5, 0, 0])
    values.append(p.get("auto_box_latency_s", 2.0))
    values.append(p.get("neutral_settle_s", 0.0))
    buf = np.asarray(values, dtype=np.float32)
    if buf.shape != (135,) or not np.isfinite(buf).all() or min(buf[-2:]) < 0:
        raise ValueError("Invalid PhysX parameter buffer")
    return buf


def _boxes(values):
    a = np.ascontiguousarray(values, dtype=np.float32)
    if a.shape == (0,):
        a = a.reshape(0, 7)
    if (a.ndim != 2 or a.shape[1] != 7 or len(a) >= 2**24
            or not np.isfinite(a).all() or (a[:, 4:] <= 0).any()):
        raise ValueError("Expected finite [M,7] world boxes with positive half extents")
    return a


_WHEEL_FIELDS = {
    "stiffness": "spring_N_m", "damper": "damper_Ns_m", "compression": "max_compression_m",
    "droop": "max_droop_m", "sprung": "sprung_mass_kg", "width": "width_m",
    "moi": "moi_kg_m2", "mass": "mass_kg", "radius": "radius_m",
}
_OFFSET_FIELDS = {
    "center": "center_from_com_m", "suspension_force_offset": "suspension_force_offset_m",
    "tire_force_offset": "tire_force_offset_m",
}
_GROUP_FIELDS = {
    "differential": ("type", "front_rear_split", "front_left_right_split",
                     "rear_left_right_split", "centre_bias", "front_bias", "rear_bias"),
    "ackermann": ("accuracy", "wheelbase_m", "front_track_m", "rear_track_m"),
    "substeps": ("threshold_mps", "low", "high"),
}


def calibration_from_diagnostic(data, *, tire_friction):
    """Extract static settings from vehicle_si.json. Supply absolute contacting tireFriction.

    The diagnostic records tire, engine, shape and query metadata too. These remain
    controlled by the original profile and mesh setup. No state or forces are copied.
    """
    if [w["name"] for w in data["wheels"]] != ["FL", "FR", "RL", "RR"]:
        raise ValueError("Expected FL FR RL RR order")
    keys = (*_WHEEL_FIELDS, *_OFFSET_FIELDS, "handbrake_Nm")
    out = {k: data[k] for k in (*_GROUP_FIELDS, "tire_load_filter", "min_slip_denominator_mps")}
    if "principal_xyzw" in data and data["principal_xyzw"] not in ([0, 0, 0, 1], [0, 0, 0, -1]):
        raise ValueError("Only axis-aligned principal inertia is supported")
    out.update({k: data[k] for k in ("com", "inertia", "solver_iterations", "damping",
                                     "max_angular_rad_s") if k in data})
    if "shapes" in data:
        body = data["shapes"][0]
        if body["geometry"] != "convex" or not body["simulation"]:
            raise ValueError("Expected simulated convex chassis at shape 0")
        out["contact_offset_m"] = body["contact_offset_m"]
    out["tire_friction"] = tire_friction
    out["wheels"] = [{k: w[k] for k in keys} for w in data["wheels"]]
    return out


def _pack_calibration(config, defaults):
    optional = ("inertia", "com", *_GROUP_FIELDS, "tire_friction",
                "tire_load_filter", "min_slip_denominator_mps", "solver_iterations",
                "damping", "max_angular_rad_s", "contact_offset_m")
    if (not isinstance(config, dict) or "wheels" not in config
            or set(config).difference(optional, {"wheels"})):
        raise ValueError(f"Expected wheels and optional fields {optional}")
    wheels = config["wheels"]
    if not isinstance(wheels, (list, tuple)) or len(wheels) != 4:
        raise ValueError("Expected four wheel records FL FR RL RR")
    values = []

    def vector(v, n=3):
        a = np.asarray(v)
        if a.shape != (n,) or a.dtype.kind not in "iuf":
            raise ValueError(f"Expected numeric vector with {n} components")
        values.extend(a)

    def fields(d, keys, name):
        if not isinstance(d, dict) or set(d) != set(keys):
            raise ValueError(f"Expected {name} keys {tuple(keys)}")
        for k in keys:
            x = d[k]
            if np.ndim(x) or np.asarray(x).dtype.kind not in ("iu" if k in ("type", "low", "high") else "iuf"):
                raise ValueError(f"Invalid numeric type for {k}")
            values.append(x)

    merged = {**defaults, **config}
    vector(merged["inertia"])
    vector(merged["com"])
    for group, keys in _GROUP_FIELDS.items():
        fields(merged[group], keys, group)
    mu = merged["tire_friction"]
    vector([mu]*4 if np.ndim(mu) == 0 else mu, 4)
    vector(merged["tire_load_filter"], 4)
    vector([merged["min_slip_denominator_mps"]], 1)
    if np.asarray(merged["solver_iterations"]).dtype.kind not in "iu":
        raise ValueError("solver_iterations requires integer position and velocity counts")
    vector(merged["solver_iterations"], 2)
    vector(merged["damping"], 2)
    vector([merged["max_angular_rad_s"], merged["contact_offset_m"]], 2)
    for i, w in enumerate(wheels):
        if not isinstance(w, dict) or set(w) - {"handbrake_Nm"} != set(_WHEEL_FIELDS) | set(_OFFSET_FIELDS):
            raise ValueError(f"Expected wheel keys {(*_WHEEL_FIELDS, *_OFFSET_FIELDS)}")
        fields({k: w[k] for k in _WHEEL_FIELDS}, _WHEEL_FIELDS, "wheel")
        for key in _OFFSET_FIELDS:
            vector(w[key])
        vector([w.get("handbrake_Nm", defaults["wheels"][i]["handbrake_Nm"])], 1)
    with np.errstate(over="ignore"):
        buf = np.array(values, np.float32)
    if not np.isfinite(buf).all():
        raise ValueError("Calibration must be finite and fit float32")
    mask = sum(1 << i for i, k in enumerate(optional) if k in config)
    return buf, mask


def _cook_key(*buffers):
    """Fingerprint ordered ABI bytes, including the absolute anchors and hull sizes."""
    digest=hashlib.sha256()
    for item in buffers:
        view=memoryview(item)
        digest.update(view.nbytes.to_bytes(8,"little"))
        if view.nbytes:
            digest.update(view)
    return digest.digest(),digest.digest_size


class PhysX:
    """One independent scene per environment. State arrays are owned by the caller."""

    def __init__(self, num_envs, dt=.05, substeps=5, *, threads=None, vehicle=None, runtime=None, vehicle_iterations=None,
                 surface=1., slope=0., com_height=.55, spring=35000., damper=4500., compression=.25, droop=.12):
        if threads is None:
            threads = min(num_envs, os.cpu_count() or 1)
        if not 1 <= num_envs <= 2048 or not 1 <= threads <= 1024 or not 1 <= substeps <= 1000 or not 0 < dt <= 1:
            raise ValueError("Invalid PhysX configuration")
        self.num_envs, self.dt, self.substeps = num_envs, dt, substeps
        self.slopes = np.broadcast_to(np.asarray(slope, dtype=np.float32), (num_envs,)).copy()
        if not np.all(np.abs(self.slopes) < np.pi/2):
            raise ValueError("Road slope must be in radians, strictly between -pi/2 and pi/2")
        if runtime is not None:
            select_runtime(runtime)
        self.lib = _load()
        params = _params(vehicle, surface, com_height, spring, damper, compression, droop)
        if self.lib.px_abi_size() != params.nbytes:
            raise RuntimeError("PhysX ABI version mismatch. Rebuild with tools/physx_build.py")
        self.handle = self.lib.px_create(num_envs, min(threads, num_envs), substeps, dt, params.ctypes.data)
        if not self.handle:
            raise RuntimeError("PhysX initialization failed")
        self._free = weakref.finalize(self, self.lib.px_destroy, self.handle)
        if vehicle_iterations is None and _active=='carla-0.9.15':
            # The local 3.4.0 Vehicle build oscillates at launch at 3/1.
            # These iterations are within each physical 10 ms step.
            vehicle_iterations=(6,2)
        self.vehicle_iterations=tuple(vehicle_iterations or (3,1))
        if vehicle_iterations is not None:
            low,high=vehicle_iterations
            if not all(isinstance(x,int) and 1<=x<=64 for x in (low,high)):
                raise ValueError('Vehicle iteration counts must be integers in 1..64')
            configure=self.lib.px_vehicle_iterations
            configure.argtypes=[c.c_void_p,c.c_int,c.c_int]
            configure.restype=c.c_int
            if configure(self.handle,low,high):
                raise RuntimeError('Unable to set vehicle iterations')
        self._origins = np.zeros((num_envs, 4), np.float32)
        self.shared_cooked_instances=self.shared_query_instances=0
        self._calibration_open = self._needs_reset = False
        self._base_iterations = self.vehicle_iterations
        self.reset()

    def set_routes(self, points, ranges):
        """Install shared [P,9] route points and per-scene [first,count], then reset.

        A zero count keeps a scene on its original constant-slope plane.
        Arrays are copied once. Starting poses default to each route's first sample.
        """
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        points = np.ascontiguousarray(points, np.float32)
        ranges = np.asarray(ranges)
        if (points.ndim != 2 or points.shape[1] != 9 or not 2 <= len(points) < 2**24
                or not np.isfinite(points).all() or np.any(np.abs(points[:, 8]) >= np.pi/2)):
            raise ValueError("Expected finite [P,9] samples with pitch in radians")
        if (ranges.shape != (self.num_envs, 2) or not np.issubdtype(ranges.dtype, np.integer)
                or np.any(ranges < 0) or np.any(ranges > len(points))):
            raise ValueError("Expected integer [num_envs,2] offset and length pairs")
        r = np.ascontiguousarray(ranges, np.int32)
        if np.any(r[:, 0] >= len(points)) or np.any(r[:, 1] == 1) or np.any(r.sum(1) > len(points)):
            raise ValueError("Route range out of bounds or shorter than two samples")
        origins = points[r[:, 0], :4].copy()
        origins[r[:, 1] == 0] = 0
        if self.lib.px_routes(self.handle, points.ctypes.data, len(points), r.ctypes.data):
            raise RuntimeError("PhysX could not install routes")
        self._origins = origins
        return self.reset()

    def close(self):
        self._free()

    def set_contact_scene(self, static_boxes=(), curb_boxes=(), wheel_contacts=True,
                          road_boxes=(), replace_ground_xy=None):
        """Install shared world boxes [x,y,z,yaw_rad,hx,hy,hz] before reset().

        All groups are rigid solids. Curbs and roads support suspension rays.
        replace_ground_xy=[xmin,ymin,xmax,ymax] masks the original plane inside the rectangle.
        Setting wheel_contacts=False leaves only the chassis as collision geometry.
        """
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        s, c_, r = _boxes(static_boxes), _boxes(curb_boxes), _boxes(road_boxes)
        clip = None
        if replace_ground_xy is not None:
            rect = np.ascontiguousarray(replace_ground_xy, dtype=np.float32)
            if rect.shape != (4,) or not np.isfinite(rect).all() or np.any(rect[:2] >= rect[2:]):
                raise ValueError("Expected finite [xmin,ymin,xmax,ymax] with positive area")
            clip = rect.ctypes.data
        self._scene_replaced()
        if self.lib.px_contact_scene(self.handle, s.ctypes.data, len(s), c_.ctypes.data, len(c_),
                                     int(bool(wheel_contacts)),r.ctypes.data,len(r),clip):
            raise RuntimeError("Could not install PhysX contact geometry")

    def set_mesh_scene(self, vertices, triangles, *, replace_ground_xy=None,
                       wheel_contacts=False, double_sided=False, static_boxes=(), curb_boxes=(),
                       static_hulls=(), chassis_stream=None, use_cooked_mass=False,
                       wheel_centers_m=None, com_nudge_m=(.30, 0., -.20),
                       inertia_scale=(1., 1., 1.), ue_settings=None, sweep_stream=None,
                     query_mesh=None, vehicle_calibration=None, spawn=None, mesh_only=False, ue_filters=None,
                     _native_tiles_only=False):
        """Install one shared world-space CARLA triangle mesh, then call reset().

        Optional query_mesh=(vertices, triangles) contributes only to suspension queries.
        For native UE scenes CARLA_LITE_SHARE_MESH=0 disables cooked mesh sharing.
        shared_cooked_instances counts reused residual meshes, pole hulls, chassis
        and suspension meshes. shared_query_instances counts only the latter.
        Its input triangle IDs follow the primary mesh. Optional vehicle_calibration
        installs the static Vehicle SDK settings before the next reset.
        vertices [V,3] are xyz metres. Integer triangles [T,3] index the input
        vertices. Winding is kept. double_sided affects suspension queries only.
        Set replace_ground_xy=[xmin,ymin,xmax,ymax] to remove plane support in
        that area, including mesh gaps. Previous obstacle boxes are discarded.
        With mesh_only=True the auxiliary route plane is disabled everywhere
        for suspension queries and rigid contacts. Gaps have no fallback.
        Mesh contact indices refer to zero-based input triangle rows.
        Each static_hulls entry is a world-space [N,3] convex point cloud.
        Static hulls and static_boxes block the body only. Suspension rays see
        the mesh and curb_boxes. Rigid wheel collision is opt-in.

        chassis_stream is a trusted native PhysX CVXM byte stream in UE cm.
        Wheel centers are FL/FR/RL/RR in Vehicle_Base CARLA xyz metres.
        Defaults match MKZ 2020. With use_cooked_mass=True, mass comes from
        the profile, COM from the hull centroid plus com_nudge_m, and diagonal
        moments from centroidal inertia times the xyz inertia_scale. Products
        of inertia are omitted to keep the Vehicle SDK chassis axes aligned.
        Otherwise the profile inertia and axle-relative COM are retained.
        Supplying a chassis enables -9.80 m/s² gravity, PCM off, and UE-style
        shape contact offsets unless ue_settings=False is explicitly passed.
        clear_contact_scene() restores the original vehicle and scene settings.

        For an MKZ sweep diagnostic, pass the first trusted Wheel_Shape CVXM
        in sweep_stream. Each wheel uses one blocking sweep per substep in
        place of the default ray. The shape uses .355 m radius and .23 m
        width with the asset pivot preserved. This excludes rigid wheel hits.
        """
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        v = np.ascontiguousarray(vertices, dtype=np.float32)
        t = np.asarray(triangles)
        if (v.ndim != 2 or v.shape[1] != 3 or not 3 <= len(v) < 2**31
                or not np.isfinite(v).all()):
            raise ValueError("Expected finite [V,3] mesh vertices in metres")
        if _native_tiles_only and not (mesh_only and ue_settings and ue_filters is not None
                                       and _identity.get('coordinates')=='xyz_cm' and t.size==0):
            raise ValueError("Native tiles without residual surfaces need a UE centimetre scene")
        if (t.ndim != 2 or t.shape[1] != 3 or len(t)>=2**24 or (not len(t) and not _native_tiles_only)
                or not np.issubdtype(t.dtype, np.integer) or (len(t) and (t.min() < 0 or t.max() >= len(v)))):
            raise ValueError("Expected [T,3] valid integer triangle indices")
        t = np.ascontiguousarray(t, dtype=np.int32)
        # Cleaning is disabled in cooking to retain original surface IDs.
        for start in range(0, len(t), 65536):
            abc = v[t[start:start+65536]]
            normals = np.cross(abc[:, 1]-abc[:, 0], abc[:, 2]-abc[:, 0])
            if not np.isfinite(normals).all() or np.any(~normals.any(axis=1)):
                raise ValueError("Degenerate triangle or nonfinite normal")
        share=(ue_filters is not None and _identity.get("coordinates")=="xyz_cm" and
               os.environ.get("CARLA_LITE_SHARE_MESH","1")=="1" and
               hasattr(self.lib,"px_mesh_scene_shared") and hasattr(self.lib,"px_query_mesh_shared"))
        key_types=[c.c_char_p,c.c_int] if share else []
        if query_mesh is not None:
            qv = np.ascontiguousarray(query_mesh[0], np.float32)
            qt = np.asarray(query_mesh[1])
            if (qv.ndim != 2 or qv.shape[1] != 3 or not 3 <= len(qv) < 2**31
                    or not np.isfinite(qv).all() or qt.ndim != 2 or qt.shape[1] != 3
                    or not 1 <= len(qt) < 2**24-len(t) or not np.issubdtype(qt.dtype,np.integer)
                    or qt.min() < 0 or qt.max() >= len(qv)):
                raise ValueError("Invalid scene query mesh")
            qt = np.ascontiguousarray(qt,np.int32)
            for start in range(0, len(qt), 65536):
                abc = qv[qt[start:start+65536]]
                normals = np.cross(abc[:,1]-abc[:,0], abc[:,2]-abc[:,0])
                if not np.isfinite(normals).all() or np.any(~normals.any(axis=1)):
                    raise ValueError("Invalid query triangle")
            install_query = self.lib.px_query_mesh_shared if share else self.lib.px_query_mesh
            install_query.argtypes = [c.c_void_p,c.c_void_p,c.c_int,c.c_void_p,c.c_int]+key_types
            install_query.restype = c.c_int
        clip = None
        if replace_ground_xy is not None:
            rect = np.ascontiguousarray(replace_ground_xy, dtype=np.float32)
            if rect.shape != (4,) or not np.isfinite(rect).all() or np.any(rect[:2] >= rect[2:]):
                raise ValueError("Expected finite [xmin,ymin,xmax,ymax] with positive area")
            clip = rect.ctypes.data
        s, curb = _boxes(static_boxes), _boxes(curb_boxes)
        hulls = [np.asarray(h, dtype=np.float32) for h in static_hulls]
        for points in hulls:
            if (points.ndim!=2 or points.shape[1]!=3 or not 4<=len(points)<2**31
                    or not np.isfinite(points).all()
                    or np.linalg.matrix_rank((points-points[0]).astype(np.float64)) < 3):
                raise ValueError("Expected a finite 3D convex point cloud [N,3]")
        cloud = np.ascontiguousarray(np.concatenate(hulls)) if hulls else np.empty((0,3),np.float32)
        sizes = np.array([len(h) for h in hulls],np.int32)
        if sweep_stream is not None:
            if wheel_contacts:
                raise ValueError("Suspension sweeps exclude rigid wheel contacts")
            sweep_stream = bytes(sweep_stream)
            if not (sweep_stream.startswith(b"NXS\x01CVXM") and 128 <= len(sweep_stream) < 2**31):
                raise ValueError("Expected one complete little-endian wheel NXS CVXM stream")
            sweep = self.lib.px_sweep_wheels
            sweep.argtypes = [c.c_void_p, c.c_char_p, c.c_int]
            sweep.restype = c.c_int
        if chassis_stream is None and (use_cooked_mass or wheel_centers_m is not None):
            raise ValueError("Chassis registration requires chassis_stream")
        if ue_settings is None:
            ue_settings = chassis_stream is not None
        if chassis_stream is not None:
            chassis_stream = bytes(chassis_stream)
            if not (chassis_stream.startswith(b"NXS\x01CVXM") and 128<=len(chassis_stream)<2**31):
                raise ValueError("Expected one complete little-endian NXS CVXM stream")
        if wheel_centers_m is None:
            wheel_centers_m = [[x,y,.35954094] for x in (1.47183868,-1.38863220)
                               for y in (-.79645981,.79645981)]
        centers = np.asarray(wheel_centers_m,np.float32)
        if (centers.shape != (4, 3) or not np.isfinite(centers).all()
                or np.shape(com_nudge_m) != (3,) or np.shape(inertia_scale) != (3,)
                or np.linalg.matrix_rank(centers[1:, :2] - centers[0, :2]) != 2):
            raise ValueError("Invalid Vehicle_Base wheel centers, COM nudge or inertia scale")
        spec = np.array([*centers.flat,*com_nudge_m,*inertia_scale,float(use_cooked_mass)],np.float32)
        if not np.isfinite(spec).all() or np.any(spec[15:18]<=0):
            raise ValueError("Invalid Vehicle_Base mass configuration")
        if ue_filters is not None:
            if _active!="carla-0.9.15" or not mesh_only:
                raise ValueError("The measured UE filters require the CARLA runtime and mesh_only")
            labels=("suspension","body_query","body_sim","road_query","road_sim",
                    "complex_query","complex_sim","box_query","box_sim")
            filters=np.ascontiguousarray([ue_filters[k] for k in labels],dtype=np.uint32)
            if filters.shape!=(9,4) or not (filters[:,3]>1).all():
                raise ValueError("Expected nine UE four-word filters")
            install_filters=self.lib.px_ue_filters
            install_filters.argtypes=[c.c_void_p,c.c_void_p,c.c_int]
            install_filters.restype=c.c_int
        if mesh_only:
            if clip is not None:
                raise ValueError("mesh_only cannot be combined with replace_ground_xy")
            disable_ground = self.lib.px_disable_ground
            disable_ground.argtypes = [c.c_void_p]
            disable_ground.restype = c.c_int
        install = self.lib.px_mesh_scene_shared if share else self.lib.px_mesh_scene_ex
        install.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_int,
                            c.c_int, c.c_int, c.c_void_p, c.c_void_p, c.c_int, c.c_void_p, c.c_int,
                            c.c_void_p,c.c_void_p,c.c_int,c.c_char_p,c.c_int,c.c_void_p,c.c_int]+key_types
        install.restype = c.c_int
        key=_cook_key(v,t,sizes,cloud,chassis_stream or b"") if share else ()
        query_key=_cook_key(qv,qt) if share and query_mesh is not None else ()
        self._scene_replaced()
        reused=install(self.handle, v.ctypes.data, len(v), t.ctypes.data, len(t),
                   int(bool(wheel_contacts)), int(bool(double_sided)), clip,
                   s.ctypes.data,len(s),curb.ctypes.data,len(curb),cloud.ctypes.data,
                   sizes.ctypes.data,len(sizes),chassis_stream,len(chassis_stream or b""),
                   spec.ctypes.data,int(bool(ue_settings)),*key)
        if reused<0 or (not share and reused):
            raise RuntimeError("PhysX could not cook or install mesh, chassis or obstacles")
        if mesh_only and disable_ground(self.handle):
            self.clear_contact_scene()
            raise RuntimeError("Could not disable the auxiliary ground plane")
        if sweep_stream is not None and sweep(self.handle, sweep_stream, len(sweep_stream)):
            self.clear_contact_scene()
            raise RuntimeError("PhysX could not install wheel sweep geometry")
        if query_mesh is not None:
            queries=install_query(self.handle, qv.ctypes.data, len(qv), qt.ctypes.data, len(qt),*query_key)
            if queries<0 or (not share and queries):
                self.clear_contact_scene()
                raise RuntimeError("PhysX could not install suspension query geometry")
            self.shared_query_instances=queries
        self.shared_cooked_instances=reused+self.shared_query_instances
        if ue_filters is not None and install_filters(self.handle,filters.ctypes.data,filters.size):
            self.clear_contact_scene()
            raise RuntimeError("Could not install measured UE collision filters")
        if spawn is not None:
            if _active=="carla-0.9.15":
                settle = self.lib.px_spawn_frames
                settle.argtypes = [c.c_void_p,c.c_float,c.c_int,c.c_float]
                timing = (spawn["ticks"],spawn["dt"])
            else:
                settle = self.lib.px_spawn_settle
                settle.argtypes = [c.c_void_p,c.c_float,c.c_float]
                timing = (spawn["ticks"]*spawn["dt"],)
            settle.restype = c.c_int
            if settle(self.handle, spawn["height_m"], *timing):
                self.clear_contact_scene()
                raise ValueError("Invalid spawn height or settle duration")
        self._calibration_open = True
        if vehicle_calibration is not None:
            try:
                self.set_vehicle_calibration(vehicle_calibration)
            except Exception:
                self.clear_contact_scene()
                raise

    def _scene_replaced(self):
        self.shared_cooked_instances=self.shared_query_instances=0
        self._calibration_open = self._needs_reset = False
        self.vehicle_iterations = self._base_iterations

    def vehicle_calibration(self, index=0):
        """Read the installed SDK settings in CARLA xyz SI, suitable for set_vehicle_calibration()."""
        p = self.profile(index)
        read = self.lib.px_calibration_details
        read.argtypes = [c.c_void_p, c.c_int, c.c_void_p, c.c_int]
        read.restype = c.c_int
        steps = (c.c_float * 22)()
        if read(self.handle, index, steps, len(steps)):
            raise RuntimeError("Cannot read Vehicle SDK calibration settings")

        def xyz(v):
            return list(v) if p["metres_per_length_unit"]<.1 else [v[2], v[0], v[1]]

        return dict(inertia=xyz(p["mass_space_inertia_kg_m2"]), com=xyz(p["com_m"]),
                    differential=p["differential"], ackermann=p["ackermann"],
                    substeps=dict(threshold_mps=steps[0], low=int(steps[1]), high=int(steps[2])),
                    tire_friction=steps[3:7], tire_load_filter=steps[7:11],
                    min_slip_denominator_mps=steps[11],
                    solver_iterations=[int(steps[16]), int(steps[17])], damping=steps[18:20],
                    max_angular_rad_s=steps[20], contact_offset_m=steps[21],
                    wheels=[{**{k: w[f] for k, f in _WHEEL_FIELDS.items()},
                             **{k: xyz(w[f]) for k, f in _OFFSET_FIELDS.items()},
                             "handbrake_Nm": steps[12+i]} for i, w in enumerate(p["wheels"])])

    def tire_friction(self):
        """Last SDK wheel query tireFriction [N,4], distinct from static pair settings."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        out = np.empty((self.num_envs, 4), np.float32)
        read = self.lib.px_query_friction
        read.argtypes = [c.c_void_p, c.c_void_p]
        read.restype = None
        read(self.handle, out.ctypes.data)
        return out

    def set_vehicle_calibration(self, config):
        """Install one measured configuration across all scenes after set_mesh_scene and before reset.

        wheels requires four records FL FR RL RR. Each has stiffness (N/m), damper (Ns/m),
        compression, droop, width and radius (m), sprung and mass (kg), moi (kg m²),
        center, suspension_force_offset and tire_force_offset (xyz m from COM).
        Optional full groups are inertia (diagonal kg m²), com (local xyz m), differential,
        ackermann, substeps, tire_load_filter, min_slip_denominator_mps and tire_friction
        (absolute surface/tire pair coefficient, scalar or four values). Optional rigid-body
        fields are solver_iterations [position, velocity], damping [linear, angular],
        max_angular_rad_s and contact_offset_m (active chassis only). Wheel records
        may include handbrake_Nm. Use vehicle_calibration() for the schema. Axes are
        forward, right, up. Vehicle substeps are internal iterations per physical step.
        Replacing or clearing the mesh scene restores the original vehicle.
        """
        if not self._free.alive or not self._calibration_open:
            raise RuntimeError("Set calibration once after set_mesh_scene and before reset")
        buf, mask = _pack_calibration(config, self.vehicle_calibration())
        apply = self.lib.px_vehicle_calibration
        apply.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int]
        apply.restype = c.c_int
        status = apply(self.handle, buf.ctypes.data, len(buf), mask)
        if status == -3:
            raise ValueError("Sweep geometry requires radius .355 m and width .23 m")
        if status:
            raise ValueError("Invalid SDK wheel, suspension, inertia, differential or substep parameters")
        if "substeps" in config:
            self.vehicle_iterations = tuple(int(config["substeps"][k]) for k in ("low", "high"))
        self._needs_reset = True
        self._calibration_open = False

    def clear_contact_scene(self):
        """Restore the original SDK scene configuration before reset()."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        self.lib.px_contact_scene(self.handle, None, 0, None, 0, -1, None, 0, None)
        self._scene_replaced()

    def set_traffic_targets(self, rows, reset_mask=None, *, walker_heights=None):
        """Move proxy slots in world metres, before solver substeps, never from a noisy BEV."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        if _identity.get('variant') not in ('traffic','mini','fleet') or _identity.get('coordinates')!='xyz_cm':
            raise RuntimeError("Call ue_scene.enable(traffic=True) and install the native centimetre scene")
        rows=np.ascontiguousarray(rows,np.float32)
        if (rows.ndim!=3 or rows.shape[0]!=self.num_envs or rows.shape[2]!=10
                or not 0<rows.shape[1]<=1024 or not np.isfinite(rows).all()):
            raise ValueError("Expected finite [num_envs,slots,10] traffic rows")
        mask=None
        if reset_mask is not None:
            mask=np.ascontiguousarray(reset_mask,np.uint8)
            if mask.shape!=(self.num_envs,):
                raise ValueError("Expected one reset bit per environment")
        params=[c.c_void_p,c.c_void_p,c.c_int,c.c_void_p]
        args=[self.handle,rows.ctypes.data,rows.shape[1],None if mask is None else mask.ctypes.data]
        if walker_heights is None:
            fn=self.lib.px_traffic_actors
        else:
            heights=np.ascontiguousarray(walker_heights,dtype=np.float32)
            if heights.shape!=rows.shape[:2] or not np.isfinite(heights).all():
                raise ValueError("Expected one finite capsule half-height per slot")
            fn=self.lib.px_traffic_capsules
            params.append(c.c_void_p)
            args.append(heights.ctypes.data)
        fn.argtypes=params
        fn.restype=c.c_int
        status=fn(*args)
        if status:
            raise RuntimeError(f"PhysX rejected traffic targets ({status})")

    def vehicle_spawn_blocker(self,pose,half_extents,kind):
        """Return 0 for a free pose, 1 for the ego, or 2 + occupied traffic slot."""
        if not self._free.alive or _identity.get('variant') not in ('mini','fleet') or self.num_envs!=1:
            raise RuntimeError('Expected one live mini scene')
        row=np.array([*pose,*half_extents,kind],np.float32)
        if row.shape!=(7,) or not np.isfinite(row).all() or kind not in (1,3):
            raise ValueError('Invalid vehicle spawn shape or pose')
        fn=self.lib.px_vehicle_spawn_blocker
        fn.argtypes=[c.c_void_p,c.c_void_p]
        fn.restype=c.c_int
        code=fn(self.handle,row.ctypes.data)
        if code<0:
            raise RuntimeError(f'Cannot query vehicle spawn occupancy ({code})')
        return code

    def carla_hits(self):
        """Per-frame notifications after UE normal projection and CARLA de-duplication.

        This list is separate from the solver event stream. Dynamic indices are
        proxy slots, static indices are per-shape tags, not user-visible actor IDs.
        """
        if not self._free.alive or _identity.get('variant') not in ('mini','fleet'):
            raise RuntimeError("Select the mini collision adapter before creating the world")
        fn=self.lib.px_carla_hits
        fn.argtypes=[c.c_void_p,c.c_int,c.c_void_p,c.c_int]
        fn.restype=c.c_int
        kinds=('unknown','ground','curb','static','chassis','tire','mesh','hull','vehicle','walker','bicycle',
               'obstacle','construction','environment')
        hits=[]
        for lane in range(self.num_envs):
            n=fn(self.handle,lane,None,0)
            if n<0:
                raise RuntimeError("Invalid scene or lost contact notification")
            data=np.empty((n,10),np.float32)
            if n and fn(self.handle,lane,data.ctypes.data,n)!=n:
                raise RuntimeError("Changed sensor buffer")
            hits.append([dict(substep=int(r[0]),kind=kinds[int(r[1])],index=int(r[2]),
                              tile_start=int(r[3])-1 if int(r[1])==6 else None,
                              normal_impulse=r[4:7].tolist(),impulse_Ns=float(r[7]),points=int(r[8])) for r in data])
            if n and hasattr(self.lib,"px_carla_pair_info"):
                info=self.lib.px_carla_pair_info
                info.argtypes=fn.argtypes
                info.restype=c.c_int
                pairs=np.empty((n,3),np.uint32)
                if info(self.handle,lane,pairs.ctypes.data,n)!=n:
                    raise RuntimeError("Changed collision dispatch order")
                for hit,(side,index,count) in zip(hits[-1],pairs):
                    hit.update(ego_pair_side=int(side),shape_pair=int(index),pair_count=int(count))
        return hits

    def contact_flags(self):
        """Whether each scene had any reported nonzero solver impulse in the last step."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        flags=np.empty(self.num_envs,np.float32)
        for i in range(self.num_envs):
            count=self.lib.px_contact_events(self.handle,i,None,0)
            if count<0:
                raise RuntimeError("PhysX contact event buffer overflow")
            flags[i]=count>0
        return flags

    def contact_events(self):
        """Per-scene solver contacts with nonzero reported normal impulse in the last step.

        Wheel -1 is chassis. Positions are solver points, including the SDK suspension
        application point for wheels. Events contain no suspension spring impulses.
        """
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        kinds = ("unknown", "ground", "curb", "static", "chassis", "tire", "mesh", "hull",
                 "vehicle", "walker", "bicycle", "obstacle", "construction", "environment")
        result = []
        for i in range(self.num_envs):
            n = self.lib.px_contact_events(self.handle, i, None, 0)
            if n < 0:
                raise RuntimeError("PhysX contact event buffer overflow")
            data = np.empty((n, 14), np.float32)
            if n and self.lib.px_contact_events(self.handle, i, data.ctypes.data, n) != n:
                raise RuntimeError("PhysX contacts changed while reading")
            result.append([dict(substep=int(r[0]), kind=kinds[int(r[1])], index=int(r[2]),
                                wheel=int(r[3]), point_m=r[4:7].tolist(), normal=r[7:10].tolist(),
                                impulse_ns=r[10:13].tolist(), impulse_norm_ns=float(r[13]))
                           for r in data])
        return result

    def suspension_contacts(self):
        """[N,4,9] FL/FR/RL/RR. Kind (0 none, 1 ground, 2 curb, 3 mesh), index, xyz, normal, spring N."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        out = np.empty((self.num_envs, 4, 9), np.float32)
        self.lib.px_suspension_contacts(self.handle, out.ctypes.data)
        return out

    def suspension_substeps(self):
        """Last step [N,substeps,4,9], same channels as suspension_contacts()."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        out = np.empty((self.num_envs, self.substeps, 4, 9), np.float32)
        self.lib.px_suspension_substeps(self.handle, out.ctypes.data)
        return out

    def body_motion(self):
        """[N,6] CARLA roll/pitch radians, world angular velocity xyz rad/s, world vz m/s."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        out = np.empty((self.num_envs, 6), np.float32)
        self.lib.px_body_motion(self.handle, out.ctypes.data)
        return out

    def _out(self):
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        return np.empty((self.num_envs, 7), np.float32)

    def reset(self, mask=None, poses=None):
        n = self.num_envs
        m = np.ones(n, np.uint8) if mask is None else np.ascontiguousarray(mask, np.bool_)
        p = self._origins if poses is None else np.ascontiguousarray(poses, np.float32)
        if m.shape != (n,) or p.shape != (n, 4) or not np.isfinite(p).all():
            raise ValueError("Expected mask [N] and finite poses [N,4]")
        if self._needs_reset and not m.all():
            raise RuntimeError("All scenes must be reset after calibration")
        out = self._out()
        self.lib.px_reset(self.handle, m.ctypes.data, p.ctypes.data, self.slopes.ctypes.data, out.ctypes.data)
        self._calibration_open = self._needs_reset = False
        return out

    def step(self, actions):
        if self._needs_reset:
            raise RuntimeError("Call reset before stepping a calibrated vehicle")
        a = np.ascontiguousarray(actions, np.float32)
        if a.shape != (self.num_envs, 3) or not np.isfinite(a).all():
            raise ValueError("Expected finite actions [N,3]")
        if a.max() > 1 or a[:, 0].min() < -1 or a[:, 1:].min() < 0:
            raise ValueError("Expected steer in [-1,1] and throttle/brake in [0,1]")
        out = self._out()
        self.lib.px_step(self.handle, a.ctypes.data, out.ctypes.data)
        self._calibration_open = False
        return out

    def profile(self, index=0):
        """Read native SDK parameters for this vehicle, including suspension and inertia."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        if not 0 <= index < self.num_envs:
            raise IndexError(index)
        buf = c.create_string_buffer(65536)
        if self.lib.px_profile(self.handle, index, buf, len(buf)):
            raise RuntimeError("PhysX snapshot failed")
        return json.loads(buf.value)

    def wheel_steer_deg(self):
        """SDK wheel query angles [N,4] in degrees, FL/FR/RL/RR, positive right."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        out = np.empty((self.num_envs, 4), np.float32)
        self.lib.px_wheel_steer_deg(self.handle, out.ctypes.data)
        return out

    def telemetry(self):
        """RPM, gear, then 4 each of rad/s, jounce m, spring N, long slip, lateral rad, contact."""
        if not self._free.alive:
            raise RuntimeError("PhysX has been closed")
        out = np.empty((self.num_envs, 26), np.float32)
        self.lib.px_telemetry(self.handle, out.ctypes.data)
        return out


def tire_reference(samples):
    """Direct SDK shader call, [N,5] slip, tan(lat slip), normal N, rest N, friction."""
    a = np.ascontiguousarray(samples, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 5 or not np.isfinite(a).all() or np.any(a[:, 2:] <= 0):
        raise ValueError("Expected finite [N,5] with strictly positive loads and friction")
    out = np.empty((len(a), 2), np.float32)
    if _load().px_tire(len(a), a.ctypes.data, out.ctypes.data):
        raise RuntimeError("PhysX tire calculation failed")
    return out
