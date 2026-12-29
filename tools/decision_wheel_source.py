"""Generate private UE4.26 wheel setup and compare it to captured CARLA data.

Use --build for a serial Release build and verification, or build separately
after generating the source and run with --verify.
No fleet pack is updated. Runtime data is only read in compare(), after extraction.
"""
import argparse
from ctypes import c_float
import hashlib
import json
import math
import os
import re
import subprocess

from ue_physics import COMPONENT, PHYSX, REPO, ROOT, git, require, sha256, verify
from ue_vehicle_source import CPP, GENERIC, HEADER, MATH, INTERFACE, MASS, mass_source

OUT = ROOT / "build-decision-wheels"
ASSETS = ROOT / "data/fleet-vehicles"
STOCK = ROOT / "logs/fleet-models/stock"
WHEEL = COMPONENT + "/Private/VehicleWheel.cpp"
LAYOUT = dict(wheel=9, suspension=8, tire=10, travel=3, susp_force=3, tire_force=3, centre=3)
CMAKE = r"""
cmake_minimum_required(VERSION 3.18)
project(decision_wheels LANGUAGES CXX)
if(NOT MSVC OR NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
  message(FATAL_ERROR "Use Win64 MSVC Release")
endif()
set(root "${CMAKE_CURRENT_SOURCE_DIR}/../.sources")
set(px "${root}/ue4-carla-physics/Engine/Source/ThirdParty/PhysX3")
set(bin "${root}/server/WindowsNoEditor/Engine/Binaries/ThirdParty/PhysX3/Win64/VS2015")
add_executable(decision_wheels wheel_setup.cpp)
target_compile_features(decision_wheels PRIVATE cxx_std_17)
target_compile_options(decision_wheels PRIVATE /fp:fast /utf-8)
set_property(TARGET decision_wheels PROPERTY MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
target_include_directories(decision_wheels SYSTEM PRIVATE "${px}/PhysX_3.4/Include" "${px}/PxShared/include")
foreach(lib PhysX3Vehicle PhysX3Extensions PhysX3 PhysX3Common PhysX3Cooking PxPvdSDK PxFoundation)
  target_link_libraries(decision_wheels PRIVATE "${px}/Lib/Win64/VS2015/${lib}_x64.lib")
endforeach()
foreach(dll PhysX3_x64 PhysX3Common_x64 PhysX3Cooking_x64 PxFoundation_x64 PxPvdSDK_x64)
  add_custom_command(TARGET decision_wheels POST_BUILD COMMAND "${CMAKE_COMMAND}" -E copy_if_different
    "${bin}/${dll}.dll" "$<TARGET_FILE_DIR:decision_wheels>")
endforeach()
"""


def read(path):
    return json.loads(path.read_bytes())


def number(x):
    require(type(x) in (float, int) and math.isfinite(x), "not a finite number")
    return repr(float(x)) + "f"


def vec(v):
    require(len(v) == 3, "expected xyz")
    return "PxVec3(" + ",".join(map(number, v)) + ")"


def resting_position(v, setup, position):
    """GetWheelRestingPosition for a wheel parented directly to the root body.

    fleet_vehicle_assets stores the composed mesh point plus AdditionalOffset.
    Undo that addition before changing frames. The skeleton and constraint
    positions refer to other assets and cannot substitute for the mesh point.
    WheelClass.Offset overrides are unsupported by the CDO field reader.
    """
    root = v["root_pose"]
    require(root["index"] == 0 and root["parent"] == -1 and
            v["chassis"]["BoneName"].casefold() in ("vehicle_base", "bike_rig"),
            "expected root body")
    scale = root["scale"]
    origin = root["xyz_cm"]
    mesh_scale = v["mesh_pose"]["scale"]
    added = setup.get("AdditionalOffset", (0., 0., 0.))
    mesh = position["mesh_plus_offset_cm"]
    for values in (origin, mesh_scale, scale, added, mesh):
        require(len(values) == 3 and all(map(math.isfinite, values)), "invalid wheel frame")
    require(min(scale) > 0 and min(mesh_scale) > 0, "nonpositive wheel frame scale")
    x, y, z, w = root["xyzw"]
    require(abs(math.hypot(x, y, z, w) - 1.) < 1.e-7, "non-unit root rotation")
    # The exported frame is T + R * S * p. Apply the inverse translation,
    # inverse quaternion and reciprocal scale in that order. Keep the asset
    # precision through the inverse, then store the local FVector as floats.
    a, b, c = [(p-d)*m-t for p, d, m, t in zip(mesh, added, mesh_scale, origin)]
    cx, cy, cz = y*c-z*b, z*a-x*c, x*b-y*a
    local = (a + 2*(y*cz-z*cy-w*cx), b + 2*(z*cx-x*cz-w*cy), c + 2*(x*cy-y*cx-w*cz))
    return [c_float(c_float(p/s).value + d).value for p, s, d in zip(local, scale, added)]


def model_code(v, fields, *, bikes=False):
    bike = False
    if bikes:
        if __package__:
            from .decision_bike_source import is_bike_4w
        else:
            from decision_bike_source import is_bike_4w
        bike = is_bike_4w(v)
    require(v["factory"]["NumberOfWheels"] == 4 or bike, "outside 4W")
    shapes = v["convexes"]
    geometry = v["chassis"]["AggGeom"]
    require(1 <= len(shapes) <= (5 if bike else 2) and set(geometry) == {"ConvexElems"} and
            len(geometry["ConvexElems"]) == len(shapes), "unsupported compound chassis")
    require(all(s.get("bContributeToMass", True) for s in geometry["ConvexElems"]), "non-contributing hull")
    motion = {**v["parent_movement"], **v["movement"]}
    require(len(motion["WheelSetups"]) == 4, "wheel setup count")
    require(not motion.get("bDeprecatedSpringOffsetMode"), "legacy suspension")
    lines = ["{ Vehicle a;"]
    if "Mass" in motion:
        require(motion["Mass"] > 0, "mass")
        lines.append("a.Mass=" + number(motion["Mass"]) + ";")
    lines.append("a.nudge=" + vec(v["COMNudge_cm"]) + ";")
    lines.append("a.scale=" + vec(motion.get("InertiaTensorScale", [1.,1.,1.])) + ";")
    for i, (setup, position, defaults) in enumerate(zip(
            motion["WheelSetups"], v["wheel_positions"], v["wheel_defaults"], strict=True)):
        require(position["bone"].casefold() == setup["BoneName"].casefold(), "bone mismatch")
        offset = (resting_position(v, setup, position) if "root_pose" in v
                  else position["mesh_plus_offset_cm"])  # already-local standalone fixtures
        lines.append(f"a.offsets[{i}]=" + vec(offset) + ";")
        if setup.get("bDisableSteering", False):
            lines.append(f"a.setup[{i}].bDisableSteering=true;")
        for key, x in defaults.items():
            if key in ("CollisionMesh", "TireConfig"):
                continue
            require(key in fields, "unsupported wheel override: " + key)
            value = str(x).lower() if type(x) is bool else number(x)
            lines.append(f"a.setup[{i}].WheelClass.{key}={value};")
    lines.append("a.run(physics,material,streams,sizes,"+str(len(shapes))+"); }")
    return "\n".join(lines)


def generate(*, bikes=False):
    os.environ.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="file")
    manifest = verify(fetch=False)
    paths = [CPP, WHEEL, GENERIC, MATH, HEADER, INTERFACE, MASS,
             PHYSX + "/PhysX_3.4/Include", PHYSX + "/PxShared/include"]
    blobs = {}
    for entry in git("ls-tree", "-r", "HEAD", "--", *paths).splitlines():
        spec, name = entry.split("\t", 1)
        body = (REPO/name).read_bytes()
        blob = hashlib.sha1(b"blob %d\0" % len(body) + body).hexdigest()
        require(blob == spec.split()[2], "modified input: " + name)
        blobs[name] = blob
    require(len(blobs) > 200, "missing PhysX SDK headers")
    manifest.update(sources=blobs, ranges=[], assets={})

    def part(name, first, last):
        require(name in blobs, "missing source " + name)
        manifest["ranges"].append([name, first, last])
        return "\n" + "\n".join((REPO/name).read_text(encoding="utf-8-sig").splitlines()[first-1:last]) + "\n"

    resting = "".join(part(CPP, 731, 750).split())
    require("WheelClass.GetDefaultObject()->Offset+WheelSetup.AdditionalOffset" in resting and
            "GetComposedRefPoseMatrix(WheelSetup.BoneName).GetOrigin()*Mesh->GetRelativeScale3D()" in resting and
            "RootBodyMTX.InverseTransformPosition(BonePosition)" in resting and
            "Offset+=LocalBonePosition" in resting, "review original wheel resting position")
    defaults = part(WHEEL, 23, 43)
    fields = re.findall(r"^\s*(\w+) = ", defaults, re.M)
    require(len(fields) == 21, "unexpected wheel defaults")
    declarations = "\n".join(("bool" if k.startswith("b") else
                              "FVector" if k == "SuspensionTravelDirection" else "float")
                             + " " + k + ";" for k in fields)
    models, excluded, cases = {}, {}, []
    for path in sorted(ASSETS.glob("*/vehicle.json")):
        v = read(path)
        name = path.parent.name
        require(v["blueprint"] == name, "vehicle identity")
        require("root_pose" in v and "mesh_pose" in v, "missing mesh root: " + name)
        manifest["assets"][name] = sha256(path)
        try:
            block = model_code(v, fields, bikes=bikes)
        except ValueError as exc:
            excluded[name] = str(exc)
            continue
        # Materialize verified cooked streams in the local build. A stale
        # executable then also fails the asset hash check at verification.
        prefix, streams, sizes = ["{"], [], []
        for i, record in enumerate(v["convexes"]):
            hull = record["chassis"]
            require(record["transform_baked"] and hull["file"] == f"chassis_{i}.bin", "hull frame")
            data = (path.parent / hull["file"]).read_bytes()
            require(data.startswith(b"NXS\x01CVXM") and hashlib.sha256(data).hexdigest() == hull["sha256"],
                    "invalid convex stream")
            prefix.append(f"static const PxU8 hull{i}[]={{")
            prefix.extend(",".join(map(str,data[j:j+64]))+"," for j in range(0,len(data),64))
            prefix.append("};")
            streams.append(f"hull{i}")
            sizes.append(f"sizeof(hull{i})")
        prefix.append("const PxU8* streams[]={"+",".join(streams)+"};")
        prefix.append("PxU32 sizes[]={"+",".join(sizes)+"};")
        cases.append("\n".join([*prefix, block, "}"]))
        models[name] = dict(friction=[w["FrictionScale"] for w in v["wheel_tires"]],
                            tire_paths=v["wheel_tire_paths"])
    require("vehicle.ford.crown" in models, "missing Crown inputs")
    # Map UObject lookup to per-wheel defaults. Tire registration (line 544)
    # depends on process order. Keep paths rather than fabricating a runtime ID.
    body = r"""
#include <PxPhysicsAPI.h>
#include <vehicle/PxVehicleUtilSetup.h>
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace physx;
using uint32 = PxU32;
using int32 = PxI32;
struct FVector {
    float X,Y,Z;
    FVector(float x=0,float y=0,float z=0):X(x),Y(y),Z(z){}
};
#define FORCEINLINE inline
#define UE_NODISCARD [[nodiscard]]
""" + part(MATH,48,48) + "struct FMath {" + part(MATH,403,407) + part(MATH,410,414) + part(MATH,578,582) + part(GENERIC,325,325) + r"""
};
#undef UE_NODISCARD
#undef FORCEINLINE
#undef PI
""" + part(HEADER,756,759) + mass_source(part) + r"""
}
// In the game the mass properties are stored in the skeletal body before
// the movement component reads them. Preserve that rounding boundary under
// MSVC /fp:fast even though the offline program executes both consecutively.
__declspec(noinline) PxMassProperties bodySetup(const PxShape* const* shapes,PxU32 count,const PxVec3& nudge) {
    return carla426::bodyMass(shapes,count,nudge);
}
struct UVehicleWheel {
""" + declarations + "\nUVehicleWheel() {" + defaults + r"""
}
UVehicleWheel* GetDefaultObject(){return this;}
};
struct Setup { UVehicleWheel WheelClass; bool bDisableSteering=false; };
template<class T> struct Four {
    T data[4];
    T* GetData(){return data;}
    T& operator[](int i){return data[i];}
};
struct Vehicle {
    float Mass;
    bool bDeprecatedSpringOffsetMode;
    Setup setup[4];
    Four<PxVec3> offsets;
    PxVec3 nudge, scale;
    Vehicle(){
""" + part(CPP,102,102) + part(CPP,123,123) + r"""
    }
    void run(PxPhysics* physics,PxMaterial* material,const PxU8** streams,PxU32* sizes,PxU32 count){
        auto* PVehicleActor=physics->createRigidDynamic(PxTransform(PxIdentity));
        const PxShape* shapes[2]={};
        for(PxU32 j=0;j<count;++j){
            PxDefaultMemoryInputData buffer(const_cast<PxU8*>(streams[j]),sizes[j]);
            auto* mesh=physics->createConvexMesh(buffer);
            if(!mesh) std::exit(4);
            shapes[j]=PxRigidActorExt::createExclusiveShape(*PVehicleActor,PxConvexMeshGeometry(mesh),*material);
            mesh->release();
            if(!shapes[j]) std::exit(5);
        }
        auto mass=bodySetup(shapes,count,nudge);
        PxQuat axes;
        PVehicleActor->setMassSpaceInertiaTensor(PxMassProperties::getMassSpaceInertia(mass.inertiaTensor,axes));
        PVehicleActor->setMass(mass.mass);
        PVehicleActor->setCMassLocalPose(PxTransform(mass.centerOfMass,axes));
        carla426::vehicleMass(PVehicleActor,Mass,scale);
        const auto com=PVehicleActor->getCMassLocalPose().p;
        auto* PWheelsSimData=PxVehicleWheelsSimData::allocate(4);
        const auto PCOMOffset=com;
        const int NumWheels=4;
        auto& WheelSetups=setup;
        auto& WheelOffsets=offsets;
        Four<float> SprungMasses{};
""" + part(CPP,526,543) + part(CPP,546,553) + part(CPP,448,480) + r"""
        const auto inv=PVehicleActor->getMassSpaceInvInertiaTensor();
        std::cout<<PVehicleActor->getMass()<<' '<<com.x<<' '<<com.y<<' '<<com.z<<' '
                 <<inv.x<<' '<<inv.y<<' '<<inv.z<<' '<<PVehicleActor->getInvMass()<<'\n';
        for(int j=0;j<4;++j){
            const auto& w=PWheelsSimData->getWheelData(j);
            const auto& s=PWheelsSimData->getSuspensionData(j);
            const auto& t=PWheelsSimData->getTireData(j);
            for(float x:{w.mRadius,w.mWidth,w.mMass,w.mMOI,w.mDampingRate,w.mMaxBrakeTorque,
                         w.mMaxHandBrakeTorque,w.mMaxSteer,w.mToeAngle,s.mSpringStrength,
                         s.mSpringDamperRate,s.mMaxCompression,s.mMaxDroop,s.mSprungMass,
                         s.mCamberAtRest,s.mCamberAtMaxCompression,s.mCamberAtMaxDroop,
                         t.mLatStiffX,t.mLatStiffY,t.mLongitudinalStiffnessPerUnitGravity,
                         t.mCamberStiffnessPerUnitGravity}) std::cout<<x<<' ';
            for(auto& row:t.mFrictionVsSlipGraph) for(float x:row) std::cout<<x<<' ';
            for(auto v:{PWheelsSimData->getSuspTravelDirection(j),PWheelsSimData->getSuspForceAppPointOffset(j),
                        PWheelsSimData->getTireForceAppPointOffset(j),PWheelsSimData->getWheelCentreOffset(j)})
                std::cout<<v.x<<' '<<v.y<<' '<<v.z<<' ';
            std::cout<<'\n';
        }
        PWheelsSimData->free();
        PVehicleActor->release();
    }
};
int main(){
    PxDefaultAllocator allocator;
    PxDefaultErrorCallback errors;
    auto* f=PxCreateFoundation(PX_FOUNDATION_VERSION,allocator,errors);
    if(!f) return 2;
    PxTolerancesScale scale; scale.length=100.f; scale.speed=1000.f;
    auto* physics=PxCreatePhysics(PX_PHYSICS_VERSION,*f,scale,false,nullptr);
    if(!physics || !PxInitVehicleSDK(*physics)) return 3;
    auto* material=physics->createMaterial(.7f,.7f,.3f);
    std::cout<<std::setprecision(17)<<"@REVISION@\n";
""" + "\n".join(cases) + r"""
    material->release(); PxCloseVehicleSDK(); physics->release(); f->release();
}
"""
    if bikes:
        if __package__:
            from .decision_bike_source import BIKES
        else:
            from decision_bike_source import BIKES
        require(set(BIKES).issubset(models), "missing bicycles: " + str(excluded))
        require(body.count("const PxShape* shapes[2]") == 1, "unexpected compound buffer")
        body = body.replace("const PxShape* shapes[2]", "const PxShape* shapes[5]")
    revision = hashlib.sha256((CMAKE + body + json.dumps(manifest, sort_keys=True)).encode()).hexdigest()
    return body.replace("@REVISION@", revision), dict(revision=revision, manifest=manifest,
                                                       models=models, excluded=excluded)


def unpack(output, report):
    lines = output.splitlines()
    require(lines[0] == report["revision"], "stale executable: regenerate and build Release")
    require(len(lines) == 1 + 5*len(report["models"]), "output row count")
    rows = iter(lines[1:])
    for name, model in report["models"].items():
        mass, x, y, z, *inv = map(float, next(rows).split())
        require(len(inv)==4 and all(math.isfinite(k) and k>0. for k in inv), "mass or inertia")
        model.update(mass=mass, com_cm=[x, y, z], inverse_mass_inertia=inv, wheels=[])
        for _ in range(4):
            values = list(map(float, next(rows).split()))
            require(len(values) == sum(LAYOUT.values()) and all(map(math.isfinite, values)), name)
            row = {}
            for k, n in LAYOUT.items():
                row[k], values = values[:n], values[n:]
            require(row["suspension"][4] > 0, name + " invalid sprung mass")
            model["wheels"].append(row)
        total = sum(w["suspension"][4] for w in model["wheels"])
        require(math.isclose(total, mass, rel_tol=1e-3), name + " suspended mass sum")


def compare(models):
    results = {}
    for path in sorted(STOCK.glob("*/physx.json")):
        name = path.parent.name
        p = read(path)
        v = read(path.parent / "vehicle.json")
        require(name == p["blueprint"] == v["blueprint"], "capture identity")
        m = models[name]
        result = results[name] = dict(groups={}, mismatches=[])

        def check(group, idx, actual, expected):
            stats = result["groups"].setdefault(group, dict(total=0, exact=0, max_abs=0.))
            stats["total"] += 1
            stats["exact"] += int(actual == expected)
            stats["max_abs"] = max(stats["max_abs"], abs(actual-expected))
            # Same acceptance threshold as tools/fleet_model_pack.py. Also report exact matches.
            if not math.isclose(actual, expected, rel_tol=2e-6, abs_tol=2e-5):
                result["mismatches"].append([group, idx, actual, expected])

        check("mass", 0, m["mass"], p["mass"])
        for k, x in enumerate(m["com_cm"]):
            check("com_cm", k, x, 100*p["com"][k])
        for i, (a, b) in enumerate(zip(m["wheels"], p["wheels"], strict=True)):
            for group in LAYOUT:
                for j, (x, y) in enumerate(zip(a[group], b[group], strict=True)):
                    check(group, [i, j], x, y)
            check("friction", i, m["friction"][i], v["physics_control"]["wheels"][i]["tire_friction"])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--verify", action="store_true")
    action.add_argument("--build", action="store_true", help="Generate, build with one job, and verify")
    parser.add_argument("--bikes", action="store_true", help="include bicycle 4W assets in a separate build")
    args = parser.parse_args()
    out = OUT.with_name("build-decision-bikes") if args.bikes else OUT
    source, report = generate(bikes=args.bikes)
    print(len(report["models"]), "4W models,", len(report["excluded"]), "excluded")
    if not args.verify:
        out.mkdir(exist_ok=True)
        (out/"wheel_setup.cpp").write_text(source, encoding="utf-8")
        (out/"CMakeLists.txt").write_text(CMAKE, encoding="utf-8")
        if not args.build:
            return
        subprocess.run(["cmake","-S",str(out),"-B",str(out/"obj"),"-A","x64"],check=True)
        subprocess.run(["cmake","--build",str(out/"obj"),"--config","Release","--parallel","1"],check=True)
    exe = out / "obj/Release/decision_wheels.exe"
    for name, meta in report["manifest"]["files"].items():
        if name.endswith(".dll"):
            require(sha256(exe.parent/name) == meta["sha256"], "SDK DLL mismatch: " + name)
    unpack(subprocess.check_output([str(exe)], text=True, timeout=30), report)
    report["validation"] = results = compare(report["models"])
    report["scope"] = ("Drive4W with one or two verified convex hulls. SDK mass properties, "
                       "UE body mass and movement inertia, wheel offsets relative to root body. "
                       "No process-specific tire IDs, filters, drivetrain or scene. "
                       "Uncaptured rows remain candidates until the fleet audit.")
    if args.bikes:
        report["scope"] = report["scope"].replace("one or two", "one to five")
    (out/"wheels.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    failures = {name: len(v["mismatches"]) for name, v in results.items() if v["mismatches"]}
    print(len(results), "captures; mismatches", failures)
    require(len(results) >= 12 and not failures, "see wheels.json validation")


if __name__ == "__main__":
    main()
