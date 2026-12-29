"""Resolve default CARLA 0.9.15 Drive4W tire columns without a scene or a server.

The input is the complete cooked vehicle.json, before ApplyVehiclePhysicsControl.
Assumes all four physical wheels exist at BeginPlay and no friction trigger. The
returned type indices belong to the local 4-column adapter, never to another UE
process. The tool only audits and exports metadata, never edits runtime assets.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / ".sources/ue4-carla-physics/Engine"
VEHICLES = ENGINE / "Plugins/Runtime/PhysXVehicles/Source/PhysXVehicles"
PRIVATE = VEHICLES / "Private"
CARLA = ROOT / ".sources/carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Vehicle"
SDK = ENGINE / "Source/ThirdParty/PhysX3/PhysX_3.4/Source/PhysXVehicle/src"
# Pin every source used to justify merging identical columns. The line ranges
# are provenance for the export, not a dependency on an installed game.
SOURCES = {
    CARLA/"CarlaWheeledVehicle.cpp": ("d793f7d61940d41f4ef81ca78b368d2f1751b8ac27040e97fc098460a6a0293e",
                                    "98,158-198,385-396,474,645-652"),
    PRIVATE/"WheeledVehicleMovementComponent.cpp": ("e2f4c6c58bc1ba8f847af3101494d336d505c1c40e287a7a554f578cfa308b52",
                                                    "544,818-840,918-940"),
    VEHICLES/"Public/VehicleWheel.h": ("9b9a8cd14e1d529781952f93e24a7eec7c8bd58ac94297412e090657b2b790b6", "96-98"),
    PRIVATE/"TireConfig.cpp": ("47d5c7717e43a8c72d754a33c5d88f766ddd59c766d83cd0ce38901b2ef31fa2",
                              "22-29,61-77,100-105,116-134"),
    PRIVATE/"PhysXVehicleManager.cpp": ("d18d599dcced100e3eb36220650dc668f37917f398b7e93e402c07c64f853190",
                                       "197-247,410-414,472"),
    SDK/"PxVehicleUpdate.cpp": ("face50bc0460ded43facdbea8e858e8478119d8abadd73e49c1188698631181c", "2825"),
}


@lru_cache(maxsize=1)
def _begin_play_scale():
    for path, (digest, _) in SOURCES.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Tire setup source changed: " + path.name)
    cpp = (CARLA/"CarlaWheeledVehicle.cpp").read_text(encoding="utf-8-sig")
    section = cpp.split("void ACarlaWheeledVehicle::BeginPlay()", 1)[1].split("GetOverlappingActors(", 1)[0]
    scale, = re.findall(r"float FrictionScale = ([\d.]+)f;", section)
    return float(scale)


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def resolve(asset, *, material_frictions=(), bikes=False):
    """Return cooked and BeginPlay scales and optional material-by-wheel pairs.

    Supply UPhysicalMaterial.Friction values, not rigid body combine coefficients.
    Unknown/null materials, triggers and user-applied physics require separate data.
    """
    if __package__:
        from .decision_bike_source import is_bike_4w
    else:
        from decision_bike_source import is_bike_4w
    if asset["factory"]["NumberOfWheels"] != 4 and not (bikes and is_bike_4w(asset)):
        raise ValueError("Only Drive4W setup is covered")
    paths = list(asset["wheel_tire_paths"])
    if len(paths) != 4:
        raise ValueError("Expected 4 TireConfig references")
    columns, cooked = [], []
    for path, tire, defaults in zip(paths, asset["wheel_tires"], asset["wheel_defaults"], strict=True):
        key = path.rsplit("/", 1)[-1]
        package = asset["packages"][path]
        export = package["exports"][key]
        if (package["path"] != path or defaults["TireConfig"] != key or export["class_name"] != "TireConfig"
                or export["template_path"] != ["/Script/PhysXVehicles", "Default__TireConfig"]
                or export["values"] != tire or set(tire) != {"FrictionScale"}
                or set(export["tags"]) != {"FrictionScale"}):
            raise ValueError("Unexpected tire config or per-material overrides: " + path)
        cooked.append(tire["FrictionScale"])
        # Only relative equality matters. Real UTireConfig IDs are assigned by
        # PostInitProperties and can change when objects are freed or duplicated.
        columns.append(list(dict.fromkeys(paths)).index(path))
    scale = _begin_play_scale()
    friction = [scale] * 4
    pairs = []
    for value in material_frictions:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Missing or invalid physical material friction")
        # UTireConfig::GetTireFriction, single precision, no TireFrictionScales.
        pairs.append([_f32(_f32(value) * _f32(x)) for x in friction])
    return dict(cooked_friction=cooked, friction=friction, tire_paths=paths, columns=columns,
                type=list(range(4)), pairs=pairs)


def read(path):
    return json.loads(path.read_bytes())


def audit():
    # Check compatibility with the adapter's one surface and four identical
    # columns. This does not infer that all CARLA materials have this friction.
    adapter = (ROOT/"core/physics/physx/reference.cpp").read_text(encoding="utf-8")
    material, = re.findall(r"material=check\(px.createMaterial\(([\d.]+)f,", adapter)
    observed = read(ROOT/"data/mkz-runtime/manifest.json")["calibration"]["tire_friction"]
    models = {}
    for path in sorted((ROOT/"data/fleet-vehicles").glob("*/vehicle.json")):
        asset = read(path)
        if asset["factory"]["NumberOfWheels"] != 4:
            continue
        result = resolve(asset, material_frictions=[float(material)])
        if asset["blueprint"] != path.parent.name or result["pairs"] != [[observed]*4]:
            raise ValueError("Cannot share the current adapter table: " + path.parent.name)
        models[path.parent.name] = result
    captures = {}
    for path in sorted((ROOT/"logs/fleet-models/stock").glob("*/physx.json")):
        model = models[path.parent.name]
        vehicle = read(path.parent/"vehicle.json")
        sdk = read(path)
        scales = [w["tire_friction"] for w in vehicle["physics_control"]["wheels"]]
        ids = [w["type"] for w in sdk["wheels"]]
        if (sdk["blueprint"] != path.parent.name or vehicle["blueprint"] != path.parent.name
                or model["friction"] != scales or len(ids) != 4
                or any(ids[i] == ids[j] and model["friction"][i] != model["friction"][j]
                       for i in range(4) for j in range(i))):
            raise ValueError("Stock tire mismatch: " + path.parent.name)
        captures[path.parent.name] = dict(friction=scales, stock_type=ids)
    if len(captures) < 12:
        raise ValueError("Missing fleet captures")
    return dict(models=models, captures=captures, adapter_surface=float(material), measured_pair=observed,
                sources={p.relative_to(ROOT).as_posix(): dict(sha256=d, lines=l)
                         for p, (d, l) in SOURCES.items()},
                scope="Tire data only. Normal 4W BeginPlay without triggers or user overrides. "
                      "One measured MKZ pair. Columns are local. No Volkswagen runtime capture.")


if __name__ == "__main__":
    report = audit()
    out = ROOT/"logs/decision/tire-table.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(len(report["models"]), "4W tire sets,", len(report["captures"]), "stock checks,", out)
