"""Use pinned source ranges privately, keeping UObject and engine builds out of the CPU adapter."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from ue_physics import COMPONENT, PHYSX, REPO, SERVER, git, require, sha256, verify

CPP = COMPONENT+"/Private/WheeledVehicleMovementComponent.cpp"
FOUR = COMPONENT+"/Private/WheeledVehicleMovementComponent4W.cpp"
HEADER = COMPONENT+"/Public/WheeledVehicleMovementComponent.h"
MATH = "Engine/Source/Runtime/Core/Public/Math/UnrealMathUtility.h"
GENERIC = "Engine/Source/Runtime/Core/Public/GenericPlatform/GenericPlatformMath.h"
ATAN = "Engine/Source/Runtime/Core/Private/GenericPlatform/GenericPlatformMath.cpp"
ROTATOR = "Engine/Source/Runtime/Core/Private/Math/UnrealMath.cpp"
SSE = MATH.replace("UnrealMathUtility","UnrealMathSSE")
VECTOR = MATH.replace("UnrealMathUtility","UnrealMathVectorCommon")
QUAT = MATH.replace("UnrealMathUtility","Quat")
ROTATOR_H = MATH.replace("UnrealMathUtility","Rotator")
TRANSFORM = MATH.replace("UnrealMathUtility","TransformVectorized")
SCENE_H = "Engine/Source/Runtime/Engine/Classes/Components/SceneComponent.h"
COMPONENT_CPP = "Engine/Source/Runtime/Engine/Private/Components/SceneComponent.cpp"
PRIMITIVE_CPP = "Engine/Source/Runtime/Engine/Private/Components/PrimitiveComponent.cpp"
PRIMITIVE_PHYS = "Engine/Source/Runtime/Engine/Private/PrimitiveComponentPhysics.cpp"
SKELETAL_PHYS = "Engine/Source/Runtime/Engine/Private/SkeletalMeshComponentPhysics.cpp"
MSVC = "Engine/Source/Programs/UnrealBuildTool/Platform/Windows/VCToolChain.cs"
SCB = PHYSX+"/PhysX_3.4/Source/PhysX/src/buffering/ScbBody.h"
CORE = PHYSX+"/PhysX_3.4/Source/SimulationController/src/ScBodyCore.cpp"
SCENE = "Engine/Source/Runtime/Engine/Private/PhysicsEngine/PhysScene_PhysX.cpp"
SUBSTEP = "Engine/Source/Runtime/Engine/Private/PhysicsEngine/PhysSubstepTasks.cpp"
MANAGER = COMPONENT+"/Private/PhysXVehicleManager.cpp"
VEHICLE_WHEEL = COMPONENT+"/Private/VehicleWheel.cpp"
WHEEL_PROXY = COMPONENT+"/Private/VehicleAnimInstance.cpp"
WHEEL_HANDLER = COMPONENT+"/Private/AnimNode_WheelHandler.cpp"
PHYS_ANIM = "Engine/Source/Runtime/Engine/Private/PhysicsEngine/PhysAnim.cpp"
FILTER = "Engine/Source/Runtime/Engine/Public/Physics/PhysicsFiltering.h"
QUERY = "Engine/Source/Runtime/Engine/Public/CollisionQueryParams.h"
TYPES = "Engine/Source/Runtime/Engine/Classes/Engine/EngineTypes.h"
SUPPORT = "Engine/Source/Runtime/Engine/Private/PhysicsEngine/PhysXSupport.cpp"
BODY, MASS, INTERFACE = [SUPPORT.replace("PhysXSupport", name) for name in
                         ("BodyInstance","BodyUtils","PhysicsInterfacePhysX")]
INI = SERVER/"CarlaUE4/Config/DefaultEngine.ini"
INI_SHA = "5551fd6e7b8e3d92f71b47783b6a72055d14557dd9d14cb8fdb49389ec394682"
VELOCITY = "Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Vehicle/VehicleVelocityControl.cpp"
VELOCITY_SHA = "a2ebb67f4f76f0f624353fca058a2edacd7f03c9e6465158bf6a63c1a8fd5dd1"


def verified_sources(fleet=False):
    # Check the actual files read by the compiler, not just the checkout's HEAD.
    paths=[CPP,FOUR,HEADER,MATH,GENERIC,ATAN,ROTATOR,SSE,VECTOR,QUAT,MSVC,SCB,CORE,SCENE,SUBSTEP,MANAGER,FILTER,QUERY,TYPES,SUPPORT,BODY,MASS,INTERFACE,
           ROTATOR_H,TRANSFORM,SCENE_H,COMPONENT_CPP,PRIMITIVE_CPP,PRIMITIVE_PHYS,SKELETAL_PHYS,
           PHYSX+"/PhysX_3.4/Include",PHYSX+"/PxShared/include",
           PHYSX+"/PhysX_3.4/Source/PhysXVehicle/src",PHYSX+"/PxShared/src/foundation/include"]
    if fleet:
        paths.extend([VEHICLE_WHEEL,WHEEL_PROXY,WHEEL_HANDLER,PHYS_ANIM])
    ids={}
    for line in git("ls-tree","-r","HEAD","--",*paths).splitlines():
        spec,name=line.split("\t",1)
        blob=spec.split()[2]
        body=(REPO/name).read_bytes()
        original=b"blob "+str(len(body)).encode()+b"\0"+body
        require(hashlib.sha1(original).hexdigest()==blob,"changed UE input: "+name)
        ids[name]=blob
    require(len(ids)>200,"incomplete PhysX includes")
    return ids


def wheel_pose_source(part):
    """WheelHandler's component-space transforms for physics queries only."""
    # Preserve the actual getters and handler assignments. Adapt the
    # non-owning UVehicleWheel view and vector types to the linked SDK.
    def state(start,end):
        return (part(VEHICLE_WHEEL,start,end)
                .replace("FMath::RadiansToDegrees","rotation426::RadiansToDegrees")
                .replace("VehicleManager->GetWheelsStates_AssumesLocked(VehicleSim)","states")
                .replace("VehicleSim->PVehicle->","drive.")
                .replace("ensure(!FMath::IsNaN(RotationAngle));",""))
    assignments=part(WHEEL_PROXY,98,103).replace("LocOffset.X","LocOffset.x").replace(
        "LocOffset.Y","LocOffset.y").replace("LocOffset.Z","LocOffset.z")
    transform=(part(WHEEL_HANDLER,69,74)
               .replace("WheelAnimData[Wheel.WheelIndex].","WheelInstance.")
               .replace("FQuat BoneQuat(WheelInstance.RotOffset);",
                        "PxQuat BoneQuat=WheelInstance.RotOffset.Quaternion();")
               .replace("BoneQuat * NewBoneTM.GetRotation()",
                        "rotation426::product(BoneQuat,NewBoneTM.GetRotation())"))
    # Fail closed if the source component changes coordinate system.
    require("BCS_ComponentSpace" in part(WHEEL_HANDLER,67,67)
            and "BCS_ComponentSpace" in part(WHEEL_HANDLER,77,77)
            and "InSpaceBases[BoneIndex] * CurrentLocalToWorld" in part(PHYS_ANIM,608,613)
            and "SetKinematicTarget_AssumesLocked" in part(PHYS_ANIM,626,631),
            "Review UE wheel kinematic transform order")
    return r"""
#ifdef MINI_FLEET
namespace carla426 {
struct WheelView {
    const PxVehicleDrive4W& drive;
    const PxWheelQueryResult* states;
    PxU32 WheelIndex;
    float GetSteerAngle() const {
""" + state(61,61)+r"""
    }
    float GetRotationAngle() const {
""" + state(74,76)+r"""
    }
    float GetSuspensionOffset() const {
""" + state(89,89)+r"""
    }
};
struct WheelOffset {
    rotation426::Angles RotOffset{};
    PxVec3 LocOffset{0.f};
    void read(const WheelView* VehicleWheel) {
        auto& WheelInstance=*this;
""" + assignments+r"""
    }
};
struct WheelPose {
    PxVec3 position;
    PxQuat rotation;
    PxQuat GetRotation() const {return rotation;}
    void SetRotation(PxQuat q){rotation=q;}
    void AddToTranslation(PxVec3 d){position+=d;}
    void apply(const WheelOffset& WheelInstance) {
        auto& NewBoneTM=*this;
""" + transform+r"""
    }
};
}
#endif
"""


def mass_source(part):
    """The headless fleet and offline wheel bake must share the UE mass pipeline."""
    return r"""
namespace carla426 {
inline PxMassProperties bodyMass(const PxShape* const* shapes,PxU32 count,const PxVec3& nudge,float overrideKg=0.f) {
    const float InDensityKGPerCM=.001f;
    PxMassProperties OutProperties;
""" + part(INTERFACE,2730,2730).replace("PShapes.GetData(), PShapes.Num()","shapes, count") + r"""
    const auto& MassProps=OutProperties;
    const float RaiseMassToPower=.75f, KINDA_SMALL_NUMBER=1.e-4f;
""" + part(MASS,137,151).replace("OwningBodyInstance->bOverrideMass == false","overrideKg==0.f").replace(
    "OwningBodyInstance->GetMassOverride()","overrideKg").replace("FMath::Pow","powf").replace(
    "OwningBodyInstance->MassScale","1.f").replace("FMath::Max","PxMax") + part(MASS,155,158)+r"""
    FinalMassProps.centerOfMass+=nudge;
""" + part(MASS,160,162).replace("U2PVector(OwningBodyInstance->InertiaTensorScale)","PxVec3(1.f)") + r"""
}
inline PxMassProperties bodyMass(PxShape* chassis,const PxVec3& nudge) {
    const PxShape* shapes[]={chassis};
    return bodyMass(shapes,1,nudge);
}
inline void vehicleMass(PxRigidDynamic* PVehicleActor,float Mass,const PxVec3& scale=PxVec3(1.f)) {
    struct {float X,Y,Z;} InertiaTensorScale{scale.x,scale.y,scale.z};
""" + part(CPP,386,398).replace("U2PVector(GetLocalCOM())","PVehicleActor->getCMassLocalPose().p") + r"""
}"""


def fleet_setup_source(part):
    """Use the registered PhysicsAsset and wheel shapes in UE's Drive4W setup."""
    return r"""
namespace carla426 {
// UWheeledVehicleMovementComponent::SetupWheels. Four wheels are appended
// after the chassis. The local stack buffer replaces TArray storage.
inline void mapDriveWheels(PxRigidDynamic* PVehicleActor,PxVehicleWheelsSimData* PWheelsSimData) {
    using int32=int;
    const int32 NumWheels=4;
""" + part(CPP,557,558) + r"""
    if(NumChassisShapes<1 || NumShapes>255) throw std::runtime_error("Drive4W shape count");
    PxShape* Shapes[255];
""" + part(CPP,564,572).replace("Shapes.GetData()","Shapes") + r"""
}
// The owner releases the temporary wheel setup after this call. Its
// lifetime is independent of the drive's internal copy.
inline PxVehicleDrive4W* setupDrive(PxPhysics* GPhysXSDK,PxRigidDynamic* PRigidDynamic,
        const PxVehicleWheelsSimData* PWheelsSimData,const PxVehicleDriveSimData4W& DriveData) {
""" + part(FOUR,267,267) + r"""
    if(!PVehicleDrive4W) throw std::bad_alloc();
""" + part(FOUR,282,283) + r"""
    auto* PVehicle=PVehicleDrive4W;
    PVehicle->mDriveDynData.setUseAutoGears(true);
""" + part(CPP,923,923) + r"""
    // PTireShader in the adapter consumes the SDK tire data directly.
    // PxVehicleWheels::setup already assigns the pointers in the owned copy.
    return PVehicleDrive4W;
}
}
"""


def audit_mass_source(part):
    """Preserve UE's density call and runtime scale inputs for the isolated birth audit."""
    body = part(MASS,137,147).replace("OwningBodyInstance->bOverrideMass == false","true").replace(
        "FMath::Pow","powf").replace("FMath::Max","PxMax") + part(MASS,155,158) + r"""
    FinalMassProps.centerOfMass+=nudge;
""" + part(MASS,160,162).replace("U2PVector(OwningBodyInstance->InertiaTensorScale)",
                               "OwningBodyInstance->InertiaTensorScale")
    scale=part(PHYSX+"/PhysX_3.4/Include/extensions/PxMassProperties.h",254,281)
    require(scale.strip().endswith("}") and scale.count("rotateInertia(")==2,"Unexpected PxMassProperties")
    scale=scale.replace("rotateInertia(","PxMassProperties::rotateInertia(")
    header=r"""
__declspec(noinline) PxMassProperties massAtBody(const PxShape* const* shapes,PxU32 count,
        const PxVec3& nudge,const AuditBodyProperties* OwningBodyInstance) {
    const float KINDA_SMALL_NUMBER=1.e-4f,RaiseMassToPower=OwningBodyInstance->RaiseMassToPower;
    PxMassProperties MassProps;
    massAtDensity(MassProps,shapes,count,gPerCm3ToKgPerCm3(OwningBodyInstance->Density));
"""
    return r"""
namespace carla426 {
static thread_local int auditAssembly=0;
API int px_ue_audit_assembly(int mode) {
    if(mode<0 || mode>6) return -1;
    auditAssembly=mode;
    return 0;
}
// Exercise the UE object/property boundary with the same material and body
// defaults as bodyMass. No command, pose or measurement is accepted here.
struct AuditBodyProperties {
    float Density=1.f,RaiseMassToPower=.75f,MassScale=1.f;
    PxVec3 InertiaTensorScale=PxVec3(1.f);
};
""" + part(MASS,31,37) + r"""
__declspec(noinline) void massAtDensity(PxMassProperties& OutProperties,
        const PxShape* const* shapes,PxU32 count,float InDensityKGPerCM) {
""" + part(INTERFACE,2730,2730).replace("PShapes.GetData(), PShapes.Num()","shapes, count") + r"""
}
""" + header + body + r"""
}
// Diagnostic negative control. UE's Windows MSVC configuration uses /fp:fast.
// Keep the same upstream expressions and constrain reassociation only here.
#pragma float_control(precise, on, push)
namespace precise {
""" + scale + header + body.replace("PxMassProperties::scaleInertia(","scaleInertia(") + r"""
}
__declspec(noinline) float drag(float ForwardSpeed,float DragCoefficient,float width,float height) {
    float ChassisWidth,ChassisHeight;
""" + part(CPP,104,105)+r"""
    if(width>0) ChassisWidth=width;
    if(height>0) ChassisHeight=height;
""" + part(CPP,985,986)+part(CPP,989,992)+r"""
        return DragMag;
    }
    return 0.f;
}
}
#pragma float_control(pop)
inline PxMassProperties auditBodyMass(const PxShape* const* shapes,PxU32 count,const PxVec3& nudge) {
    const AuditBodyProperties properties;
    if(auditAssembly==4 || auditAssembly==6)
        return precise::massAtBody(shapes,count,nudge,&properties);
    if(auditAssembly!=1 && auditAssembly!=3) return bodyMass(shapes,count,nudge);
    return massAtBody(shapes,count,nudge,&properties);
}
}
"""


def door_source(part):
    """UE's PhysX joint construction and drive, for validated hard swing limits."""
    def canonical(lines):
        return (lines.replace("FMath::DegreesToRadians", "radians").replace("FMath::Min", "PxMin")
                .replace("FMath::ClampAngle", "limitAngle").replace("FMath::Clamp", "clampUE")
                .replace("U2PDriveType(InDriveType)", "InDriveType"))
    return r"""
#include <extensions/PxD6Joint.h>
namespace carla426 {
inline PxD6Joint* createDoorJoint(PxPhysics* GPhysXSDK,PxRigidDynamic* Actor1,const PxTransform& InLocalFrame1,
                                  PxRigidDynamic* Actor2,const PxTransform& InLocalFrame2) {
    auto U2PTransform=[](const PxTransform& pose){return pose;};
""" + part(INTERFACE,1799,1799) + r"""
    return NewJoint;
}
inline void configureDoorJoint(PxD6Joint* Joint,PxPhysics* GPhysXSDK,float limit,float other,float strength) {
    const float KINDA_SMALL_NUMBER=1.e-4f;
    auto radians=[](float x){return x*(PxPi/180.f);};
    auto clampUE=[](float x,float low,float high){return x<low?low:x<high?x:high;};
    // Only positive angles strictly inside [0.0001,179.9999] reach this adapter.
    auto limitAngle=[](float angle,float,float){return angle;};
    const bool bInProjectionEnabled=true;
    const float InLinearTolerance=5.f,InAngularToleranceDegrees=180.f;
    const float InLinearBreakForce=PX_MAX_F32,InAngularBreakForce=PX_MAX_F32;
""" + canonical(part(INTERFACE,2054,2056)+part(INTERFACE,2080,2080)) + r"""
    Joint->setConstraintFlag(PxConstraintFlag::eCOLLISION_ENABLED,false);
    for(auto axis : {PxD6Axis::eX,PxD6Axis::eY,PxD6Axis::eZ,PxD6Axis::eTWIST,PxD6Axis::eSWING1})
        Joint->setMotion(axis,PxD6Motion::eLOCKED);
    Joint->setMotion(PxD6Axis::eSWING2,PxD6Motion::eLIMITED);
    {
        const float InLimit=KINDA_SMALL_NUMBER;
        struct {float ContactDistance,Restitution;} InParams{5.f,0.f};
""" + canonical(part(INTERFACE,2121,2122)+part(INTERFACE,2131,2131)) + r"""
    }
    {
        struct {float Swing1LimitDegrees,Swing2LimitDegrees,ContactDistance,Restitution;} InParams{limit,other,1.f,0.f};
""" + canonical(part(INTERFACE,2141,2149)+part(INTERFACE,2158,2158)) + r"""
    }
""" + part(INTERFACE,1698,1698) + r"""
    auto drive=[&](PxD6Drive::Enum InDriveType,bool position) {
        struct {bool bEnablePositionDrive,bEnableVelocityDrive; float Stiffness,Damping,MaxForce;}
            InDrive{position,false,strength,1.f,0.f};
""" + canonical(part(INTERFACE,1774,1777)) + r"""
    };
    drive(PxD6Drive::eX,false);
    drive(PxD6Drive::eY,false);
    drive(PxD6Drive::eZ,false);
    drive(PxD6Drive::eSWING,true);
    drive(PxD6Drive::eTWIST,false);
    Joint->setDrive(PxD6Drive::eSLERP,PxD6JointDrive());
}
}
"""


def component_source(part):
    """UE's unparented root, with the engine cache and finite unit-scale inputs."""
    identity=part(TYPES,1509,1517)+part(TYPES,1520,1527)+part(TYPES,1541,1548)
    identity=(identity.replace("FORCEINLINE_DEBUGGABLE","inline").replace("FQuat","PxQuat")
                      .replace("InQuat.GetNormalized().Rotator()","angles(unitQuat(InQuat))")
                      .replace("CachedQuat == InQuat","exact(CachedQuat,InQuat)"))
    update=part(COMPONENT_CPP,2771,2776)+part(COMPONENT_CPP,2785,2789)
    update=update.replace("NewLocation.Equals(GetRelativeLocation())","samePoint(NewLocation,location)")
    require("GetComponentTransformFromBodyInstance(UseBI)" in part(PRIMITIVE_PHYS,567,574)
            and "TransformToRoot * BodyTransform" in part(SKELETAL_PHYS,3637,3644)
            and "TraceStart + Delta" in part(PRIMITIVE_CPP,2105,2115)
            and "RelativeRotationCache.RotatorToQuat_ReadOnly(NewRotation)" in part(COMPONENT_CPP,2870,2882),
            "Review unparented skeletal root movement")
    return r"""
using FRotator=Angles;
#define VectorSubtract _mm_sub_ps
#define VectorAdd _mm_add_ps
#define VectorLoadFloat1 _mm_load1_ps
inline VectorRegister VectorAbs(VectorRegister r){return _mm_andnot_ps(GlobalVectorConstants::SignBit,r);}
inline bool VectorAnyGreaterThan(VectorRegister a,VectorRegister b){return _mm_movemask_ps(_mm_cmpgt_ps(a,b))!=0;}
inline VectorRegister VectorLoadFloat3_W0(const Angles* a){return _mm_setr_ps(a->Pitch,a->Yaw,a->Roll,0.f);}
inline bool Angles::Equals(const Angles& R,float Tolerance) const {
""" + part(ROTATOR_H,563,567) + r"""
}
inline Angles Angles::GetNormalized() const {
    alignas(16) float xyz[4];
    _mm_store_ps(xyz,normalize(*this));
    return {xyz[0],xyz[1],xyz[2]};
}
inline PxQuat unitQuat(PxQuat q) {
    const auto vec=_mm_loadu_ps(&q.x);
    const auto n=VectorReciprocalSqrtAccurate(VectorDot4(vec,vec));
    _mm_storeu_ps(&q.x,_mm_mul_ps(n,vec));
    return q;
}
inline bool exact(PxQuat a,PxQuat b){
    return _mm_movemask_ps(_mm_cmpeq_ps(_mm_loadu_ps(&a.x),_mm_loadu_ps(&b.x)))==15;
}
inline bool sameRotation(PxQuat a,PxQuat b,float eps) {
    auto Rotation=_mm_loadu_ps(&a.x),InRotation=_mm_loadu_ps(&b.x);
    struct {VectorRegister Value;} Tolerance{_mm_set1_ps(eps)};
""" + part(TRANSFORM,682,682)+part(TRANSFORM,684,685)+r"""
}
inline bool samePoint(PxVec3 a,PxVec3 b) {
    auto Translation=_mm_setr_ps(a.x,a.y,a.z,0.f),InTranslation=_mm_setr_ps(b.x,b.y,b.z,0.f);
    struct {VectorRegister Value;} Tolerance{_mm_set1_ps(1.e-4f)};
""" + part(TRANSFORM,691,692)+r"""
}
#undef VectorSubtract
#undef VectorAdd
#undef VectorLoadFloat1
struct RotationCache {
    mutable FRotator CachedRotator{};
    mutable PxQuat CachedQuat{PxIdentity};
""" + identity + r"""
};
""" + part(SCENE_H,91,91)+part(SCENE_H,93,93)+r"""
struct ComponentPose {
    PxVec3 location{0.f};
    FRotator relative{};
    RotationCache RelativeRotationCache;
    FRotator GetRelativeRotation() const {return relative;}
    void SetRelativeLocation_Direct(PxVec3 p){location=p;}
    void SetRelativeRotation_Direct(FRotator a){relative=a;}
    PxQuat rotation()const{return RelativeRotationCache.CachedQuat;}
    void move(PxVec3 Delta,PxQuat NewRotationQuat) {
        const PxVec3 NewLocation=location+Delta;
        if((NewLocation-location).magnitudeSquared()==0.f &&
           sameRotation(NewRotationQuat,rotation(),SCENECOMPONENT_QUAT_TOLERANCE))return;
""" + update+r"""
        }
    }
    void set(PxVec3 p,PxQuat q){move(p-location,q);}
    void sync(PxVec3 p,PxQuat q) {
        if(samePoint(p,location) && sameRotation(q,rotation(),1.e-4f))return;
        const auto Delta=p-location;
        const auto NewRotation=angles(q);
        if(Delta.isZero() && NewRotation.Equals(relative,SCENECOMPONENT_ROTATOR_TOLERANCE))return;
        move(Delta,RelativeRotationCache.RotatorToQuat_ReadOnly(NewRotation));
    }
};
#undef SCENECOMPONENT_QUAT_TOLERANCE
#undef SCENECOMPONENT_ROTATOR_TOLERANCE
"""


def generate(target,*,fleet=False,audit=False):
    manifest=verify()
    manifest["sources"]=verified_sources(fleet=fleet)
    require(sha256(INI)==INI_SHA,"expected CARLA 0.9.15 DefaultEngine.ini")
    manifest["ini_sha256"]=INI_SHA
    ranges=[]
    def part(file,first,last):
        lines=(REPO/file).read_text(encoding="utf-8-sig").splitlines()
        require(last<=len(lines),file)
        ranges.append([file,first,last])
        return "\n#line "+str(first)+' "' + file+'"\n'+"\n".join(lines[first-1:last])+"\n"

    scene=part(SCENE,1891,1910)+part(SCENE,1920,1942)+part(SCENE,1947,1947)+part(SCENE,1951,1953)
    config=dict(re.findall(r"^(\w+)=([^\n]+)$",INI.read_text().split("[/Script/Engine.PhysicsSettings]")[1].split("\n[")[0],re.M))
    bool_fields=sorted(set(re.findall(r"UPhysicsSettings::Get\(\)->(b\w+)",scene)))
    settings=[]
    for field in bool_fields:
        require(config[field] in ("False","True"),field)
        settings.append("bool "+field+" = "+config[field].lower()+";")
    settings.append("float BounceThresholdVelocity = "+repr(float(config["BounceThresholdVelocity"])/100.)+"f;")
    require(config["bSubstepping"]=="True","expected UE substepping")
    # Wheel query skips the unreachable debug UObject iterator. Only distinct
    # components (one dynamic chassis vs static world) reach the pair filter.
    filters=(part(TYPES,670,670)+part(QUERY,12,12)+part(FILTER,18,28)+part(FILTER,34,35)+
             part(FILTER,120,124)+part(MANAGER,39,68)+part(MANAGER,83,87)+
             part(SUPPORT,132,162)+part(SUPPORT,189,228))
    # Extract the original routines, replacing only the UE object/data access boundary.
    # The adapter uses metres. Drag's inputs and output cross a cm boundary explicitly.
    rates = "struct Rate { float RiseRate, FallRate; };"
    rate_parameter = ""
    gear_flags = "    const bool bRawGearUpInput=false,bRawGearDownInput=false;\n"
    rate_defaults = part(CPP,114,121)
    controls_body = ("    Rate ThrottleInputRate,BrakeInputRate,HandbrakeInputRate,SteeringInputRate;\n"
                     "    const float HandbrakeInput=0;\n" + gear_flags + rate_defaults)
    if fleet:
        # A single movement CDO supplies both the frame interpolation and the
        # PhysX pad ramp. Apply inherited UE values to untagged properties.
        rates = r"""
struct InputRates {
    struct InputRate {
        float RiseRate, FallRate;
""" + part(HEADER,184,196)+r"""
    };
    InputRate ThrottleInputRate,BrakeInputRate,HandbrakeInputRate,SteeringInputRate;
    InputRates() {
""" + rate_defaults + r"""
    }
};
"""
        rate_parameter = ",float HandbrakeInput=0.f,const InputRates* overrides=nullptr"
        rate_body = """
    const auto& [ThrottleInputRate,BrakeInputRate,HandbrakeInputRate,SteeringInputRate] =
        overrides ? *overrides : InputRates{};
"""
        controls_body = rate_body + gear_flags
    text = r"""
#pragma once
namespace carla426 {
using namespace physx;
#define FORCEINLINE inline
#define CONSTEXPR constexpr
#define UE_NODISCARD [[nodiscard]]
using int32 = PxI32;
using uint32 = PxU32;
using ECollisionChannel = uint32;
""" + filters + r"""
#undef ECC_TO_BITFIELD
struct FMath {
""" + part(GENERIC,140,143)+part(GENERIC,230,233)+part(GENERIC,714,725)+part(GENERIC,700,704)+part(MATH,49,49)+part(MATH,238,241)+part(MATH,410,414)+r"""
};
#undef FORCEINLINE
#undef CONSTEXPR
#undef UE_NODISCARD
#undef SMALL_NUMBER
struct PhysicsFrame {
    float DeltaSeconds, SubTime, TotalSubTime, Alpha, StepScale;
    uint32 NumSubsteps, CurrentSubStep;
    explicit PhysicsFrame(float UseDelta) {
        const float FrameRate = """ + config["MaxSubstepDeltaTime"] + """f;
        const uint32 MaxSubSteps = """ + config["MaxSubsteps"] + """;
""" + part(SUBSTEP,418,424)+part(SUBSTEP,436,439)+r"""
    }
    float next() {
""" + part(SUBSTEP,469,480)+r"""
        return DeltaTime;
    }
};
""" + part(HEADER,33,91)+part(HEADER,746,749)+part(CPP,605,606)+part(CPP,609,687)+r"""
#undef ONE_THIRD
#undef ONE_TWENTYSEVENTH
""" + part(CPP,57,63) + r"""
    const void* realShaderData=shaderData;
""" + part(CPP,66,80)+part(CPP,696,705)+part(CPP,84,86)+r"""
}
""" + rates + r"""
inline void updateControls(PxVehicleDrive4W* PVehicleDrive, const PxFixedSizeLookupTable<8>& SpeedSteerLookup,
                           float DeltaTime,float SteeringInput,float ThrottleInput,float BrakeInput""" + rate_parameter + """) {
""" + controls_body + part(FOUR,307,317)+part(FOUR,329,335)+r"""
}
inline float dragForceN(float speedMps, float DragCoefficient) {
    float ChassisWidth,ChassisHeight;
    const float ForwardSpeed=speedMps*100.f;
""" + part(CPP,104,105)+part(CPP,985,986)+part(CPP,989,992)+r"""
        return DragMag/100.f;
    }
    return 0.f;
}
inline void configure(PxSceneDesc& PSceneDesc) {
    struct Settings {
"""+"\n".join(settings)+r"""
    } settings;
    constexpr int GPhysXForceNoKinematicStaticPairs=0, GPhysXForceNoKinematicKinematicPairs=0;
""" + scene.replace("UPhysicsSettings::Get()->","settings.") +r"""
}
}
"""
    # Pass all contributing hulls together. Density and the power rule are
    # applied once before the movement component overwrites principal mass.
    text+=mass_source(part)+r"""
inline float dragCm(float ForwardSpeed, float DragCoefficient) {
    float ChassisWidth,ChassisHeight;
""" + part(CPP,104,105)+part(CPP,985,986)+part(CPP,989,992)+r"""
        return DragMag;
    }
    return 0.f;
}
}
"""
    require("PxRigidBodyExt::computeMassPropertiesFromShapes(shapes, count)" in text,"Check the mass interface range")
    require('Arguments.Add("/fp:fast")' in (REPO/MSVC).read_text(encoding="utf-8-sig"),
            "Check the MSVC floating point mode")
    # Only the unbuffered case of a body not yet in a scene. A registered
    # actor requires the engine's full scene notification path.
    text+=r"""
namespace carla426 {
inline void initializeDetachedPose(PxTransform& mBufferedBody2World,PxTransform& body2World,const PxTransform& p) {
""" + part(SCB,353,353)+part(CORE,117,117).replace("mCore.body2World","body2World")+r"""
}
}
"""
    text+=("#define FORCEINLINE inline\n"+part(MATH,48,48)+part(MATH,60,61)+
           "namespace rotation426 {\n"+part(MATH,486,525)+
           part(ATAN,33,76).replace("FGenericPlatformMath::Atan2","Atan2").replace("FMath::Abs","PxAbs")+
           "inline float yaw(const PxQuat& q) { const float X=q.x,Y=q.y,Z=q.z,W=q.w;\n"+
           part(ROTATOR,604,605).replace("FMath::Square(Y)","(Y*Y)").replace("FMath::Square(Z)","(Z*Z)")+
           part(ROTATOR,615,615)+part(ROTATOR,633,633).replace("RotatorFromQuat.Yaw = FMath::","return ")+
           "}\n")
    # Both the component cache and the raw FRotator from a GRP waypoint
    # enter FRotator::Quaternion. Raw pitch and yaw can exceed a full turn.
    text+=part(MATH,533,557).replace("FMath::Abs","PxAbs").replace("FMath::Sqrt","PxSqrt")+part(MATH,54,54)+r"""
using VectorRegister=__m128;
using VectorRegisterInt=__m128i;
using uint32=PxU32;
namespace GlobalVectorConstants {
    const auto FloatOneHalf=_mm_set1_ps(.5f);
    const auto Float360=_mm_set1_ps(360.f);
    const auto FloatNonFractional=_mm_set1_ps(FLOAT_NON_FRACTIONAL);
    const auto Float180=_mm_set1_ps(180.f);
    const auto FloatOne=_mm_set1_ps(1.f);
    const auto FloatMinusOne=_mm_set1_ps(-1.f);
    const auto SignBit=_mm_set1_ps(-0.f);
    const auto Pi=_mm_set1_ps(PI);
    const auto PiByTwo=_mm_set1_ps(PI*.5f);
    const auto TwoPi=_mm_set1_ps(PI*2.f);
    const auto OneOverTwoPi=_mm_set1_ps(.5f/PI);
    const auto DEG_TO_RAD_HALF=_mm_set1_ps((PI/180.f)*.5f);
    const auto QMULTI_SIGN_MASK0=_mm_setr_ps(1.f,-1.f,1.f,-1.f);
    const auto QMULTI_SIGN_MASK1=_mm_setr_ps(1.f,1.f,-1.f,-1.f);
    const auto QMULTI_SIGN_MASK2=_mm_setr_ps(-1.f,1.f,1.f,-1.f);
}
inline __m128 VectorSelect(__m128 mask,__m128 a,__m128 b) {
    return _mm_or_ps(_mm_and_ps(mask,a),_mm_andnot_ps(mask,b));
}
#define VectorMultiply _mm_mul_ps
#define VectorAdd _mm_add_ps
#define VectorSubtract _mm_sub_ps
#define VectorZero _mm_setzero_ps
""" + part(SSE,38,38)+part(SSE,342,342)+part(SSE,366,374)+part(SSE,402,402)+part(SSE,411,411)+part(SSE,516,516)+part(SSE,544,575)+r"""
#define VectorBitwiseOr _mm_or_ps
#define VectorBitwiseAnd _mm_and_ps
#define VectorAbs(x) _mm_andnot_ps(GlobalVectorConstants::SignBit,x)
""" + part(SSE,294,294)+part(SSE,820,820)+part(SSE,829,829)+part(SSE,910,913)+part(SSE,1181,1184)+part(SSE,1209,1219)+part(VECTOR,115,127)+r"""
#undef FLOAT_NON_FRACTIONAL
#undef VectorMax
#undef VectorMin
#undef VectorNegate
""" + part(SSE,49,54)+part(SSE,65,68)+part(SSE,278,278)+part(SSE,471,471)+part(SSE,854,854)+part(SSE,1300,1350).replace("RESTRICT","__restrict")+r"""
inline PxQuat quaternion(float Pitch,float Yaw,float Roll) {
""" + part(ROTATOR,430,459).replace("FQuat RotationQuat;","PxQuat RotationQuat;").replace("VectorStoreAligned(Result, &RotationQuat);","_mm_storeu_ps(&RotationQuat.x,Result);")+r"""
    return RotationQuat;
}
""" + part(SSE,841,841)+part(SSE,1136,1144)+r"""
inline PxQuat product(const PxQuat& a,const PxQuat& b) {
    PxQuat q;
    _mm_storeu_ps(&q.x,VectorQuaternionMultiply2(_mm_loadu_ps(&a.x),_mm_loadu_ps(&b.x)));
    return q;
}
#undef VectorSwizzle
#undef VectorReplicate
#undef VectorBitwiseXor
#undef VectorShuffle
#undef VectorBitwiseOr
#undef VectorBitwiseAnd
#undef VectorAbs
#undef VectorMultiply
#undef VectorAdd
#undef VectorSubtract
#undef VectorZero
#undef SHUFFLEMASK
#undef VectorMultiplyAdd
#undef VectorCompareGT
#undef VectorCompareGE
#undef VectorReciprocalSqrt
inline float sq(float f) {return f*f;}
struct Angles {
    float Pitch,Yaw,Roll;
    bool operator==(Angles a)const{return Pitch==a.Pitch && Yaw==a.Yaw && Roll==a.Roll;}
    bool operator!=(Angles a)const{return !(*this==a);}
    PxQuat Quaternion()const{return quaternion(Pitch,Yaw,Roll);}
    Angles GetNormalized()const;
    bool Equals(const Angles&,float Tolerance=1.e-4f)const;
};
inline float NormalizeAxis(float a) {
    a=fmodf(a,360.f);
    if(a<0.f) a+=360.f;
    return a>180.f?a-360.f:a;
}
inline Angles angles(PxQuat q) {
    const float X=q.x,Y=q.y,Z=q.z,W=q.w;
""" + part(ROTATOR,603,605).replace("FMath::Square","sq")+part(ROTATOR,614,635).replace("FRotator RotatorFromQuat","Angles RotatorFromQuat").replace("FMath::Square","sq").replace("FMath::","").replace("FRotator::","")+r"""
    return RotatorFromQuat;
}
inline VectorRegister normalize(const Angles& a) {
    return VectorNormalizeRotator(_mm_setr_ps(a.Pitch,a.Yaw,a.Roll,0.f));
}
""" + component_source(part) + r"""
inline PxVec3 forward(PxQuat q) {
    const float X=q.x,Y=q.y,Z=q.z,W=q.w;
    const PxVec3 V(1.f,0.f,0.f);
""" + part(QUAT,1096,1099).replace("FVector::CrossProduct(Q, V)","Q.cross(V)").replace("FVector::CrossProduct(Q, T)","Q.cross(T)").replace("FVector","PxVec3")+r"""
}
}
#undef FORCEINLINE
#undef PI
#undef INV_PI
#undef HALF_PI
"""
    # Keep the manager's three raycast-vehicle phases in the original order.
    # UE arrays and the TickVehicle receiver are supplied by the fleet adapter.
    if fleet:
        # ACarla WorldObserver exports degrees as a float. Keep UE's
        # PI literal and force the intermediate store at the SDK boundary.
        # MSVC /fp:fast folds (180.f / PxPi) to a different coefficient.
        require("GetUnrealWorldAngularVelocityInRadians()" in part(PRIMITIVE_PHYS,261,267),
                "Review WorldObserver angular velocity source")
        marker="#undef PI\n"
        require(text.count(marker)==1,"Missing UE math namespace")
        angle=r"""
#ifdef MINI_FLEET
#if defined(_MSC_VER)
#pragma float_control(precise, on, push)
#endif
namespace rotation426 {
""" + part(MATH,567,571).replace("FORCEINLINE","inline") + r"""
inline float observerYawRate(float radians) {
    const float degrees=RadiansToDegrees(radians);
    return float(double(degrees)*(3.14159265358979323846/180.0));
}
}
#if defined(_MSC_VER)
#pragma float_control(pop)
#endif
#endif
"""
        text=text.replace(marker,angle+marker)
        # The skeletal TransformToRoot uses the vectorized transform math.
        # Keep the same cross-product order as UE for the small residual
        # between component coordinates and the pre-vehicle COM frame.
        marker="#undef VectorSwizzle"
        require(text.count(marker)==1,"Missing quaternion intrinsics")
        rotate=part(SSE,481,488)+part(VECTOR,181,203)+r"""
inline PxVec3 rotatePosition(const PxQuat& q,const PxVec3& p) {
    const auto xyz=VectorQuaternionRotateVector(_mm_loadu_ps(&q.x),_mm_setr_ps(p.x,p.y,p.z,0.f));
    alignas(16) float result[4];
    _mm_store_ps(result,xyz);
    return PxVec3(result[0],result[1],result[2]);
}
"""
        text=text.replace(marker,rotate+marker)
        # Keep the non-fleet extraction byte-identical. The 4W source already
        # calls setAnalogHandbrake in its per-substep input block.
        require('float HandbrakeInput=0.f,' in text and 'setAnalogHandbrake(HandbrakeInput)' in text,
                'Check UE handbrake input')
        velocity_file=REPO.parent/"carla"/VELOCITY
        require(sha256(velocity_file)==VELOCITY_SHA,"Unexpected CARLA VehicleVelocityControl.cpp")
        manifest["constant_velocity"]={"source":VELOCITY,"sha256":VELOCITY_SHA}
        lines=velocity_file.read_text(encoding="utf-8-sig").splitlines()
        start=next(i for i,s in enumerate(lines) if "FTransform Transf = OwnerVehicle->GetActorTransform()" in s)
        tick="\n".join(lines[start:start+3])
        require('SetPhysicsLinearVelocity(LocVel, false, "None")' in tick,"Check CARLA constant velocity tick")
        tick=tick.replace("OwnerVehicle->GetActorTransform()","{rootRotation}").replace(
            'PrimitiveComponent->SetPhysicsLinearVelocity(LocVel, false, "None");',
            'if(!LocVel.isFinite()) return false;\n  body.setLinearVelocity(LocVel);')
        text+=r"""
#ifdef MINI_FLEET
namespace carla426 {
// Apply the SDK's dynamic-body origin shift to both detached pose slots.
// No kinematic target exists on a freshly spawned hero.
inline void shiftSpawnedBody(PxTransform& mBufferedBody2World,PxTransform& body2World,const PxVec3& shift) {
""" + part(SCB,615,615)+part(CORE,671,671).replace("mCore.body2World","body2World")+r"""
}
// Vehicle roots use unit scale. Reuse FQuat::RotateVector for TransformVector
// on the local velocity, after the CARLA server's m/s to cm/s conversion.
inline bool constantVelocity(PxRigidDynamic& body,PxQuat rootRotation,PxVec3 TargetVelocity) {
    using FVector=PxVec3;
    struct FTransform {
        PxQuat q;
        FVector TransformVector(FVector V) const {
            const float X=q.x,Y=q.y,Z=q.z,W=q.w;
""" + part(QUAT,1096,1099).replace("FVector::CrossProduct(Q, V)","Q.cross(V)").replace("FVector::CrossProduct(Q, T)","Q.cross(T)")+r"""
        }
    };
""" + f'#line {start+1} "{VELOCITY}"\n' + tick + r"""
    return true;
}
// The movement CDO can override either of the default chassis dimensions.
inline float modelDragCm(float ForwardSpeed,float DragCoefficient,float width,float height) {
    float ChassisWidth,ChassisHeight;
""" + part(CPP,104,105)+r"""
    if(width>0) ChassisWidth=width;
    if(height>0) ChassisHeight=height;
""" + part(CPP,985,986)+part(CPP,989,992)+r"""
        return DragMag;
    }
    return 0.f;
}
// CARLA disables bReverseAsBrake. The local AI controller uses the normal
// non-RVO branch. These values persist from one scene PreTick to the next.
struct MovementInput {
    float SteeringInput=0, ThrottleInput=0, BrakeInput=0, HandbrakeInput=0;
    void PreTick(float DeltaTime,const float* raw,bool bRawHandbrakeInput=false,const InputRates* overrides=nullptr) {
""" + rate_body + r"""
        const float RawSteeringInput=raw[0],RawThrottleInput=raw[1],RawBrakeInput=raw[2];
        auto CalcSteeringInput=[&]() {
""" + part(CPP,1197,1197)+r"""
        };
        auto CalcThrottleInput=[&]() {
""" + part(CPP,1282,1282)+r"""
        };
        auto CalcBrakeInput=[&]() {
""" + part(CPP,1246,1246)+r"""
        };
        auto CalcHandbrakeInput=[&]() {
""" + part(CPP,1253,1253)+r"""
        };
""" + part(CPP,1129,1132)+r"""
    }
};
// The 4W component normalizes the original rich-curve keys before the
// Vehicle SDK copies them. Keep UE's near-zero tests and clamping here.
struct EngineCurveInput {
    float MaxRPM;
    struct FRichCurveKey {float Time,Value;} keys[8];
};
inline void setupTorqueCurve(const EngineCurveInput& Setup,int32 NumTorqueCurveKeys,
                             float PeakTorque,PxVehicleEngineData& PxSetup) {
    using FRichCurveKey=EngineCurveInput::FRichCurveKey;
    auto TorqueKeys=Setup.keys;
""" + part(FOUR,176,176)+part(FOUR,179,186).replace("FRichCurveKey&","const FRichCurveKey&")+r"""
}
template<class FleetHost> inline void stockFleetUpdate(FleetHost& host,float DeltaTime) {
    using int32=int;
    auto& Vehicles=host.Vehicles;
    auto& PRaycastVehicles=host.PRaycastVehicles;
    auto& PRaycastVehiclesWheelsStates=host.PRaycastVehiclesWheelsStates;
    auto& WheelRaycastQueryResults=host.WheelRaycastQueryResults;
    auto* WheelRaycastBatchQuery=host.WheelRaycastBatchQuery;
    auto* SurfaceTirePairs=host.friction;
    auto GetSceneGravity_AssumesLocked=[&host](){return host.scene->getGravity();};
""" + part(MANAGER,422,423)+part(MANAGER,432,435)+part(MANAGER,471,472)+r"""
}
#endif
"""
    if fleet:
        text+=door_source(part)+fleet_setup_source(part)+wheel_pose_source(part)
    if audit:
        require(fleet,"The birth audit requires fleet vehicles")
        diagnostic=target.with_name("audit_mass.inl")
        diagnostic.parent.mkdir(parents=True,exist_ok=True)
        diagnostic.write_bytes(audit_mass_source(part).encode())
        manifest["audit_mass_sha256"]=sha256(diagnostic)
    # Record the input ranges separately so a build can be audited without redistributing UE files.
    manifest["ranges"]=ranges
    target.parent.mkdir(parents=True,exist_ok=True)
    data=(text+'\n#define CARLA_UE_PHYSICS_COMMIT "'+manifest["commit"]+'"\n').encode()
    if not target.exists() or target.read_bytes()!=data:
        target.write_bytes(data)
    manifest["extracted_sha256"]=sha256(target)
    target.with_suffix(".json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("target",type=Path)
    parser.add_argument("--fleet",action="store_true")
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    generate(args.target,fleet=args.fleet,audit=args.audit)
