"""Offline UE4.26 skeletal Vehicle profile and suspension query filters.

Runtime owner and component IDs are zero placeholders, matching the portable
fleet_model_pack convention. The body index is a real PhysicsAsset array index.
"""
from functools import lru_cache
from pathlib import Path
import re

if __package__:
    from .cooked_vehicle import Package, require
else:
    from cooked_vehicle import Package, require


ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / ".sources/server/WindowsNoEditor"
ASSETS = SERVER / "CarlaUE4/Content/Carla"
ENGINE = ROOT / ".sources/ue4-carla-physics/Engine"
UE = ENGINE / "Source/Runtime/Engine"
VEHICLES = ENGINE / "Plugins/Runtime/PhysXVehicles/Source/PhysXVehicles/Private"
# UE private files cached as Git objects. No Git calls or lazy fetch at runtime.
SOURCE_BLOBS = {
    "Collision/CollisionProfile.cpp": "471992c02680c5f37483c0e00fbce31cd276d674",
    "Collision/PhysicsFiltering.cpp": "8a20a900380eef9049fa9a31a0afa63e71483ecb",
    "SkeletalMeshComponentPhysics.cpp": "6a69644834b449c902c1fa97dd74032b0d2124cf",
}


def _read(path):
    return path.read_text(encoding="utf-8-sig")


def _profile(types, base, project):
    enum = types.split("enum ECollisionChannel", 1)[1].split("};", 1)[0]
    names = re.findall(r"^\s*(ECC_\w+)\s+UMETA", enum, re.M)
    channels = names[:names.index("ECC_GameTraceChannel18")+1]
    require(len(channels) == 32 and len(set(channels)) == 32, "Unexpected channel enum")
    gizmo, = re.findall(r"#define\s+COLLISION_GIZMO\s+(ECC_\w+)", types)
    # CollisionProfile.cpp initializes all channels to Block except Gizmo,
    # then merges the project's DefaultChannelResponses into the templates.
    responses = dict.fromkeys(channels, "ECR_Block")
    responses[gizmo] = "ECR_Ignore"
    for line in (base + "\n" + project).splitlines():
        line = line.strip()
        if line.startswith("+DefaultChannelResponses="):
            channel, response = re.findall(
                r"\(Channel=(ECC_\w+),DefaultResponse=(ECR_\w+),", line)[0]
            require(channel in channels and response in ("ECR_Block", "ECR_Ignore", "ECR_Overlap"),
                    "Unsupported project collision response")
            responses[channel] = response
        if line.startswith(('+EditProfiles=(Name="Vehicle"', '-Profiles=(Name="Vehicle"')):
            raise ValueError("Vehicle profile override requires review")
    profiles = [s for s in (base + "\n" + project).splitlines()
                if s.startswith('+Profiles=(Name="Vehicle"')]
    require(len(profiles) == 1 and
            'CollisionEnabled=QueryAndPhysics,ObjectTypeName="Vehicle",CustomResponses=,' in profiles[0],
            "Expected unmodified UE Vehicle profile")
    # FPhysicsFilterBuilder::FPhysicsFilterBuilder
    block, touch = (sum(1 << i for i, name in enumerate(channels) if responses[name] == kind)
                    for kind in ("ECR_Block", "ECR_Overlap"))
    return channels.index("ECC_Vehicle"), block, touch


@lru_cache(1)
def _rules():
    types = _read(UE / "Classes/Engine/EngineTypes.h")
    flags = _read(UE / "Public/Physics/PhysicsFiltering.h")
    channel, block, touch = _profile(types, _read(SERVER / "Engine/Config/BaseEngine.ini"),
                                    _read(SERVER / "CarlaUE4/Config/DefaultEngine.ini"))
    extra, = re.findall(r"NumExtraFilterBits\s*=\s*(\d+)", types)
    width, = re.findall(r"NumCollisionChannelBits\s*=\s*(\d+)", flags)
    kind = channel << (32 - int(width) - int(extra))
    bits = {name: int(value, 16) for name, value in re.findall(
        r"EPDF_(\w+)\s*=\s*(0x[0-9a-fA-F]+)", flags)}
    vehicle = _read(VEHICLES / "WheeledVehicle.cpp")
    require("Mesh->SetCollisionProfileName(UCollisionProfile::Vehicle_ProfileName)" in vehicle and
            "Mesh->BodyInstance.bNotifyRigidBodyCollision = true" in vehicle,
            "Check vehicle component profile")
    wheel = _read(VEHICLES / "VehicleWheel.cpp")
    require("SweepType = EWheelSweepType::SimpleAndComplex" in wheel, "Check wheel default")
    movement = _read(VEHICLES / "WheeledVehicleMovementComponent.cpp")
    require("CollisionResponse.SetAllChannels(ECR_Ignore)" in movement and
            "CreateShapeFilterData(ECC_Vehicle, FMaskFilter(0)" in movement, "Check wheel filter")
    return kind, block, touch, bits


def _body_index(vehicle):
    path = Path(vehicle["physics_asset"])
    require(not path.anchor and ".." not in path.parts and path.suffix == "", "Bad physics asset path")
    for ext in (".uasset", ".uexp"):
        src = (ASSETS / path).with_suffix(ext).resolve()
        src.relative_to(ASSETS.resolve())
        require(src.stat().st_size < 16 * 1024**2, "Unexpected PhysicsAsset size")
    package = Package(ASSETS, path)
    record = vehicle["packages"][vehicle["physics_asset"]]
    require(all(record[k] == package.result[k] for k in ("path", "uasset_sha256", "uexp_sha256")),
            "PhysicsAsset provenance mismatch")
    assets = []
    bodies = {}
    for j, e in enumerate(package.exports, 1):
        kind = package.obj(e[0])
        if kind == "PhysicsAsset":
            assets.append(package.read(j)["SkeletalBodySetups"])
        elif kind == "SkeletalBodySetup":
            name = package.obj(j)
            require(name not in bodies, "Ambiguous body export")
            bodies[name] = package.read(j)
    require(len(assets) == 1 and len(set(assets[0])) == len(assets[0]), "Invalid body list")
    # SkeletalMeshComponentPhysics.cpp copies the setup and assigns BodyIdx
    # from SkeletalBodySetups. Neither the export number nor bone ID is BodyIdx.
    body = vehicle["chassis"]
    matches = [i for i, name in enumerate(assets[0]) if
               bodies[name]["BoneName"].casefold() == body["BoneName"].casefold()]
    require(len(matches) == 1 and bodies[assets[0][matches[0]]] == body, "Chassis CDO mismatch")
    return matches[0]


def extract(vehicle_dict, *, bikes=False):
    """Return normalized simulation, query and wheel filter words for Drive4W."""
    v = vehicle_dict
    if __package__:
        from .decision_bike_source import is_bike_4w
    else:
        from decision_bike_source import is_bike_4w
    require((v["factory"]["NumberOfWheels"] == 4 or (bikes and is_bike_4w(v))) and len(v["wheel_defaults"]) == 4 and
            v["factory"]["Class"] == v["package"], "Expected matching four-wheel blueprint")
    index = _body_index(v)
    kind, block, touch, flags = _rules()
    chassis = v["chassis"]
    body = chassis.get("DefaultInstance", {})
    mesh = {**v["parent_mesh"].get("BodyInstance", {}), **v["vehicle_mesh"].get("BodyInstance", {})}
    require(not ({"CollisionProfileName", "ObjectType", "CollisionResponses", "CollisionEnabled",
                  "MaskFilter", "bContactModification"} & (body.keys() | mesh.keys())),
            "Unexpected vehicle filter override")
    require(chassis.get("CollisionReponse") is None and
            chassis["CollisionTraceFlag"] == "CTF_UseSimpleAsComplex", "Unexpected chassis response")
    # BodyInstance.cpp:4112-4232. CCD comes from the unwelded PhysicsAsset
    # body (default false), while contact notification needs BOTH objects.
    sim = kind
    if body.get("bUseCCD", False):
        sim |= flags["CCD"]
    if body.get("bNotifyRigidBodyCollision", False) and mesh.get("bNotifyRigidBodyCollision", True):
        sim |= flags["ContactNotify"]
    simple, complex_ = flags["SimpleCollision"], flags["ComplexCollision"]
    sweeps = {w.get("SweepType", "EWheelSweepType::SimpleAndComplex").split("::")[-1]
              for w in v["wheel_defaults"]}
    require(len(sweeps) == 1 and sweeps <= {"SimpleAndComplex", "Simple", "Complex"},
            "Mixed or unrecognized wheel sweep types")
    sweep, = sweeps
    wheel = kind | (simple if sweep != "Complex" else 0) | (complex_ if sweep != "Simple" else 0)
    return dict(simulation_filter=[index, block, 0, sim],
                query_filter=[0, block, touch, sim | simple | complex_],
                wheel_filter=[0, 0, 0, wheel])
