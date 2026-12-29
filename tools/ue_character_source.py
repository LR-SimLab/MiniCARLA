"""Compile the UE4.26 default capsule floor and fall calculations in the fleet build.

Keep source excerpts in the private build directory. Replace only engine-side
types, component access and scene queries. This host has no root motion, water,
moving bases, custom slope override or nonzero perch threshold.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

from decision_vehicle_filters import _profile
from ue_physics import COMMIT, REPO, ROOT, SERVER, git, require, sha256

ENGINE = "Engine/Source/Runtime/Engine/"
CHAR = ENGINE+"Private/Components/CharacterMovementComponent.cpp"
MOVE = ENGINE+"Private/Components/MovementComponent.cpp"
PRIM = ENGINE+"Private/Components/PrimitiveComponent.cpp"
TYPES = ENGINE+"Classes/Engine/EngineTypes.h"
PROFILE = ENGINE+"Private/Collision/CollisionProfile.cpp"
VOL = ENGINE+"Private/PhysicsVolume.cpp"
NORMAL = ENGINE+"Private/Collision/CollisionConversionsPhysx.cpp"
HIT = ENGINE+"Private/Collision/CollisionConversions.cpp"
SCENE = ENGINE+"Private/Collision/SceneQuery.cpp"
WORLD = ENGINE+"Private/Collision/WorldCollision.cpp"
BODY = ENGINE+"Private/PhysicsEngine/BodySetup.cpp"
GEOM = ENGINE+"Private/PhysicsEngine/PhysicsGeometry.cpp"
SHAPE = "Engine/Source/Runtime/PhysicsCore/Private/PhysicsInterfaceUtilsCore.cpp"
FILTER = ENGINE+"Private/PhysicsEngine/CollisionQueryFilterCallback.cpp"
FILTER_H = ENGINE+"Private/PhysicsEngine/CollisionQueryFilterCallback.h"
PARAMS = ENGINE+"Public/CollisionQueryParams.h"
CAPSULE = ENGINE+"Private/Components/CapsuleComponent.cpp"
INTERFACE = ENGINE+"Private/PhysicsEngine/PhysicsInterfacePhysX.cpp"
NP_SHAPE = "Engine/Source/ThirdParty/PhysX3/PhysX_3.4/Source/PhysX/src/NpShape.cpp"
UMATH = "Engine/Source/Runtime/Core/Private/Math/UnrealMath.cpp"
ROT_H = "Engine/Source/Runtime/Core/Public/Math/Rotator.h"
UTILITY = "Engine/Source/Runtime/Core/Public/Math/UnrealMathUtility.h"


def _orient(part, flags):
    """Standing WalkerControl. No path following request, controller yaw or root motion."""
    require(flags["bOrientRotationToMovement"] and not flags["bUseControllerRotationYaw"],
            "Walker orientation profile changed")
    require("FRotator(0.f, 360.0f, 0.0f)" in part(419,419), "Unexpected turn rate")
    rate, = re.findall(r"FRotator\(0.f, ([\d.f]+), 0.0f\)", part(419,419))
    routines = (part(603,615,ROT_H)+part(3335,3366,UMATH)+part(5710,5714)
                +part(215,218,UTILITY))
    routines = (routines.replace("FORCEINLINE", "inline")
                .replace("FRotator::ClampAxis", "ClampAxis")
                .replace("FMath::Fmod", "std::fmod")
                .replace("FMath::FixedTurn", "FixedTurn")
                .replace("Abs<float>", "PxAbs")
                .replace(" = SMALL_NUMBER", ""))
    orient = """
static rotation426::Angles movementAngles(const FVector& Acceleration,
                                         const rotation426::Angles& CurrentRotation) {
""" + part(5723,5724)+part(5732,5733)+"""
    const auto unit=horizontal::safeNormal(Acceleration);
    const float X=unit.x,Y=unit.y;
    rotation426::Angles R{0.f,0.f,0.f};
""" + part(201,201,UMATH)+"""
    return R;
}
static float advancingYaw(float current, const FVector& Acceleration,float DeltaTime) {
    const rotation426::Angles CurrentRotation{0.f,current,0.f};
    auto DesiredRotation=movementAngles(Acceleration,CurrentRotation);
    const auto deltaYaw=GetAxisDeltaRotation("""+rate+""",DeltaTime);
""" + part(5780,5780)+part(5789,5792)+part(5800,5803)+"""
        rotation426::ComponentPose component;
        component.location=FVector(0.f);
        component.relative=CurrentRotation;
        component.RelativeRotationCache.RotatorToQuat(CurrentRotation);
        component.move(FVector(0.f),DesiredRotation.Quaternion());
        return component.RelativeRotationCache.CachedRotator.Yaw;
    }
    return current;
}
"""
    orient = (orient.replace(".SizeSquared()", ".magnitudeSquared()")
              .replace("FMath::Atan2", "rotation426::Atan2")
              .replace("180.f / PI", "180.f / PxPi")
              .replace("FRotator::NormalizeAxis", "rotation426::NormalizeAxis")
              .replace("FMath::IsNearlyEqual", "IsNearlyEqual")
              .replace("FMath::FixedTurn", "FixedTurn")
              .replace("DeltaRot.Yaw", "deltaYaw"))
    return routines + orient


def _component_sweep(files, part, native):
    """Default movement flags, no moving bases and no overlap notification delegates."""
    require("bDiscardInitialOverlaps = !InQueryParams.bFindInitialOverlaps" in files[FILTER_H][55]
            and "bFindInitialOverlaps = true;" in files[PARAMS][151]
            and "MoveIgnoreFirstBlockingOverlap = 0;" in files[MOVE][543],
            "Initial overlap handling changed")
    require("GetScaledCapsuleRadius() + Inflation" in files[CAPSULE][235]
            and "GetScaledCapsuleHalfHeight() + Inflation" in files[CAPSULE][236],
            "Inflated shape changed")
    out = """
using ECollisionQueryHitType = spawn::ECollisionQueryHitType;
static ECollisionQueryHitType sweepPostFilter(bool bIsOverlap, ECollisionQueryHitType PreFilterReturnValue) {
    constexpr bool bIsSweep=true, bDiscardInitialOverlaps=false;
""" + part(240,259,FILTER)
    out += part(71,71,PRIM)+part(80,80,PRIM)+"""
static bool ignoreMoveHit(const FHitResult& TestHit, const FVector& MovementDirDenormalized, bool neverIgnore) {
""" + part(1948,1949,PRIM)+part(1966,1974,PRIM)+part(1991,1999,PRIM)
    out = (out.replace("(MoveFlags & MOVECOMP_NeverIgnoreBlockingOverlaps)", "neverIgnore")
           .replace("MovementDirDenormalized.GetSafeNormal()", "horizontal::safeNormal(MovementDirDenormalized)"))
    out += """
static int selectMoveHit(const std::vector<FHitResult>& Hits,const FVector& Delta,bool neverIgnore) {
    constexpr int INDEX_NONE=-1;
    constexpr float BIG_NUMBER=3.4e+38f;
""" + (part(2198,2226,PRIM)+part(2251,2251,PRIM)).replace(
        "ShouldIgnoreHitResult(MyWorld, TestHit, Delta, Actor, MoveFlags)",
        "ignoreMoveHit(TestHit,Delta,neverIgnore)").replace("Hits.Num()", "int(Hits.size())").replace(
        "int32 ", "int ") + "return BlockingHitIndex;\n}\n"
    out += part(589,589,MOVE)+part(596,596,MOVE)+part(436,436)+part(438,438)
    out = re.sub(r"(?m)^\s*(MaxDepenetrationWith\w+ = )", r"\nconstexpr float \1", out)
    out += """
static FVector GetPenetrationAdjustment(const FHitResult& Hit) {
""" + part(606,615,MOVE)+"""
    const bool bIsProxy=false;
    constexpr float MaxDepenetrationWithGeometryAsProxy=0, MaxDepenetrationWithPawnAsProxy=0;
""" + part(2975,2975)+"""
    if(Hit.kind==CHASSIS || Hit.kind==TIRE || Hit.kind==HULL || Hit.kind==TRAFFIC_CAR ||
       Hit.kind==TRAFFIC_BICYCLE || Hit.kind==TRAFFIC_WALKER)
""" + part(2978,2982)+part(2985,2986)
    out += """
bool Movement::resolveOverlap(const FHitResult& Hit) {
    const auto Adjustment=GetPenetrationAdjustment(Hit);
    if(!Adjustment.isZero()) {
""" + part(646,646,MOVE)+"""
        const bool bEncroached=encroached(Hit.TraceStart + Adjustment,OverlapInflation);
""" + part(648,649,MOVE)+"""
            location+=Adjustment;
""" + (part(653,656,MOVE)+part(661,662,MOVE)+part(666,673,MOVE)+part(675,676,MOVE)+
       part(679,685,MOVE)+part(691,693,MOVE)+part(695,704,MOVE))
    out = (out.replace("MovementComponentCVars::", "")
           .replace("Result.GetClampedToMaxSize(MaxDistance)", "horizontal::clamped(Result,MaxDistance)")
           .replace("ConstrainDirectionToPlane(Hit.TraceEnd - Hit.TraceStart)", "(Hit.TraceEnd - Hit.TraceStart)")
           .replace(", NewRotationQuat, true, ", ", ").replace(", ETeleportType::TeleportPhysics", "")
           .replace("FVector::DotProduct(MoveDelta, Adjustment)", "MoveDelta.dot(Adjustment)")
           .replace(".IsZero()", ".isZero()"))
    require("ignoreMoveHit(TestHit" in out and "return PreFilterReturnValue" in out and
            "return bMoved;" in out, "Review component sweep paths")
    return native(out)


def build(target):
    require(git("rev-parse", "HEAD") == COMMIT, "Unpinned UE checkout")
    blobs = {}
    files = {}
    ranges = []
    for path in (CHAR, MOVE, PRIM, TYPES, PROFILE, VOL, NORMAL, HIT, SCENE, WORLD, BODY, GEOM, SHAPE,
                 FILTER, FILTER_H, PARAMS, CAPSULE, INTERFACE, NP_SHAPE, UMATH, ROT_H, UTILITY):
        raw = (REPO/path).read_bytes()
        oid = git("rev-parse", COMMIT+":"+path)
        require(hashlib.sha1(b"blob %d\0" % len(raw)+raw).hexdigest() == oid, path)
        files[path] = raw.decode("utf-8-sig").splitlines()
        blobs[path] = oid
    require(blobs[CHAR] == "9e2ed0f5c3eedc5ea2481ef591d6696881a95f76", CHAR)
    require("DefaultTerminalVelocity" in files[VOL][15], VOL)
    require("FindGeomOpposingNormal(" in files[HIT][340] and
            "EHitFlags::MTD | EHitFlags::FaceIndex" in files[SCENE][266] and
            "EHitFlags::Distance | EHitFlags::MTD;" in files[SCENE][262], "Sweep flags changed")
    require("U2PSphylBasis" in files[GEOM][172] and "Quat * ShapeLocalTransform" in files[WORLD][440],
            "Review capsule orientation")
    require("PNewShape->setLocalPose(PLocalPose)" in files[INTERFACE][848] and
            "mShape.setShape2Actor(newShape2Actor.getNormalized());" in files[NP_SHAPE][348],
            "Local pose normalization changed")
    require("DefaultLandMovementMode = MOVE_Walking" in files[CHAR][490] and
            "GetMovementBase() == NULL" in files[CHAR][1029], "Movement mode changed")
    require("SetAllChannels(ECR_Block)" in files[PROFILE][372], PROFILE)
    base = SERVER/"Engine/Config/BaseEngine.ini"
    ini = SERVER/"CarlaUE4/Config/DefaultEngine.ini"
    walkers = ROOT/"data/decision-walkers.json"
    project = ini.read_text(encoding="utf-8-sig")
    types = "\n".join(files[TYPES])
    names = re.findall(r"^\s*(ECC_\w+)\s+UMETA", types.split("enum ECollisionChannel", 1)[1], re.M)
    # There is no per-channel CollisionCylinder override in the cooked exports.
    # The unmodified Vehicle profile is also the default response container.
    _, block, touch = _profile(types, base.read_text(encoding="utf-8-sig"), project)
    from decision_walkers import movement_orientation
    catalog = json.loads(walkers.read_bytes())
    flags = movement_orientation(catalog["asset_sha256"])
    carriers = catalog["walkers"]
    require(len(carriers) == 51, "Incomplete walker catalog")
    for row in carriers.values():
        c = row["filters"]["CollisionCylinder"]
        require(c["ObjectType"] == "ECC_WorldDynamic" and c["CollisionProfileName"] == "Custom"
                and c["CollisionEnabled"] == "ECollisionEnabled::QueryOnly" and not c["responses"],
                "Unsupported walker capsule profile")
    terminal, = re.findall(r"^DefaultTerminalVelocity=([\d.]+)", project, re.M)
    require(float(terminal) > 0, "Invalid terminal velocity")

    def part(a, b, f=CHAR):
        ranges.append([f, a, b])
        return '\n#line %d "%s"\n' % (a, f)+"\n".join(files[f][a-1:b])+"\n"

    def native(s):
        # Arithmetic runs on PxVec3, at UE centimetre scale and single precision.
        s = re.sub(r"^\s*(?:UE_LOG|SCOPE_CYCLE_COUNTER|checkSlow|check|ensure)\(.*\);\s*$",
                   "", s, flags=re.M)
        for old, new in (
            ("UCharacterMovementComponent::", "Movement::"),
            ("CharacterOwner->GetCapsuleComponent()->GetScaledCapsuleSize", "getSize"),
            ("CharacterOwner->GetCapsuleComponent()->GetScaledCapsuleRadius()", "radius"),
            ("UpdatedComponent->GetComponentLocation()", "location"),
            ("UpdatedComponent->GetComponentQuat(), true, ", ""),
            ("GetWorld()->LineTraceSingleByChannel", "lineTrace"),
            (", CollisionChannel, CapsuleShape, QueryParams, ResponseParam", ", CapsuleShape"),
            (", CollisionChannel, QueryParams, ResponseParam", ""),
            ("GetPhysicsVolume()->TerminalVelocity", "terminalVelocity"),
            ("FVector::PointPlaneProject(Result, FVector::ZeroVector, GravityDir)",
             "(Result - GravityDir * Result.dot(GravityDir))"),
            ("(Result | GravityDir)", "Result.dot(GravityDir)"),
            ("(FloorNormal | Delta)", "FloorNormal.dot(Delta)"),
            (".SizeSquared()", ".magnitudeSquared()"), (".Size()", ".magnitude()"),
            (".GetSafeNormal()", ".getNormalized()"),
            ("(TestImpactPoint - CapsuleLocation).SizeSquared2D()", "xy2(TestImpactPoint-CapsuleLocation)"),
            ("(DownwardSweepResult->TraceStart - DownwardSweepResult->TraceEnd).SizeSquared2D()",
             "xy2(DownwardSweepResult->TraceStart-DownwardSweepResult->TraceEnd)"),
            ("int32 Iterations", "int Iterations"),
            ("Super::SlideAlongSurface(", "baseSlide("),
            ("Super::TwoWallAdjust(", "baseWall("),
            ("UMovementComponent::SlideAlongSurface(", "Movement::baseSlide("),
            ("UMovementComponent::TwoWallAdjust(", "Movement::baseWall("),
            ("UMovementComponent::ComputeSlideVector(", "Movement::ComputeSlideVector("),
            ("FVector::VectorPlaneProject(Delta, Normal)", "(Delta-Normal*Delta.dot(Normal))"),
            ("FVector::DotProduct(InHit.ImpactNormal, GravDir)", "InHit.ImpactNormal.dot(GravDir)"),
            ("FVector::ZeroVector", "FVector(0.f)"),
            ("(HitNormal ^ OldHitNormal)", "HitNormal.cross(OldHitNormal)"),
            ("Normal.GetSafeNormal2D()", "FVector(Normal.x,Normal.y,0.f).getNormalized()"),
            ("SlideDelta.IsNearlyZero(1e-3f)", "(SlideDelta.abs().maxElement()<=1e-3f)"),
            ("GravDir.IsZero()", "GravDir.isZero()"),
            (", Rotation, true, Hit", ", Hit"),
            (", PawnRotation, true, &", ", &"),
            ("1.f - DELTA", "1.f - 0.00001f"),
            ("ScopedStepUpMovement.RevertMove()", "location=OldLocation"),
        ):
            s = s.replace(old, new)
        s = re.sub(r"\(([\w.]+) \| ([\w.]+)\)", r"\1.dot(\2)", s)
        return re.sub(r"\.([XYZ])\b", lambda m: "."+m[1].lower(), s)

    # Default character and sweep constants, kept as original float literals.
    defaults = part(415, 432)+part(523, 523)
    def constant(pattern):
        value, = re.findall(pattern, defaults)
        return value
    require("PerchRadiusThreshold = 0.0f;" in defaults and
            "bMaintainHorizontalGroundVelocity = true;" in defaults, "Review movement variants")
    constants = native(part(77, 77)+part(81, 85)).replace("const float Movement::", "constexpr float ")
    constants += f"""
constexpr float WalkableFloorZ = {constant(r"SetWalkableFloorZ[(]([0-9.f]+)[)]")};
constexpr float MaxStepHeight = {constant(r"MaxStepHeight = ([0-9.f]+)")};
constexpr float MaxSimulationTimeStep = {constant(r"MaxSimulationTimeStep = ([0-9.f]+)")};
constexpr int MaxSimulationIterations = {constant(r"MaxSimulationIterations = ([0-9]+)")};
constexpr bool bMaintainHorizontalGroundVelocity = true;
constexpr float terminalVelocity = {float(terminal)}f;
constexpr PxU32 walkerChannel = {names.index("ECC_WorldDynamic")};
constexpr PxU32 walkerBlock = {block}u, walkerTouch = {touch}u;
"""
    # Always recompute the floor. No cache or perch edge when threshold=0.
    floor = (part(6234, 6235)+part(6249, 6252)+part(6263, 6263)+"}\n")
    # bAlwaysCheckFloor=true. Only the common no-override body-slope path.
    require("bAlwaysCheckFloor = true" in "\n".join(files[CHAR][400:590]), "Floor cache changed")
    functions = (part(346, 378)+part(1926, 1930, PRIM)+part(6026, 6040)+part(6050, 6057)
                 +part(6083, 6088)+part(6091, 6132)+part(6139, 6204)+part(6207, 6231)
                 +floor+part(6397, 6448)+part(5414, 5477)+part(3125, 3147)
                 +part(4677, 4699)+part(7121, 7122)+part(7124, 7130)+part(7142, 7146))
    functions += """
void Movement::enable(FVector& Velocity) {
""" + part(1026, 1026) + """
    walking = true;
""" + part(1140, 1140)+part(1145, 1146) + """
    if(!CurrentFloor.IsWalkableFloor()){
""" + part(1032, 1032) + """
        walking = false;
    }
}
"""
    functions += """
void Movement::fall(float deltaTime, FVector& Velocity) {
    int Iterations = 0;
    const auto Gravity = scene.getGravity();
""" + part(4216, 4221) + """
        const auto OldVelocity = Velocity;
""" + part(4247, 4247) + part(4267, 4267) + part(4305, 4305) + part(4317, 4318).replace(
        "PawnRotation, true, ", "") + """
        if(Hit.bBlockingHit && IsValidLandingSpot(location, Hit)){
            walking = true;
""" + part(1140, 1140) + part(1145, 1146) + """
            return;
        }
        if(Hit.bBlockingHit) blocked = true;
    }
}
"""
    # Grounded slide, two walls, and deferred stepping. The host does not
    # generate additional physics forces on impact or process game callbacks.
    functions += (part(707, 708, MOVE)+part(711, 711, MOVE)+part(718, 718, MOVE)
                  +part(721, 734, MOVE)+part(736, 741, MOVE)+part(749, 759, MOVE)
                  +part(764, 771, MOVE)+part(774, 807, MOVE)
                  +part(2997, 3033)+part(3036, 3075))
    def traced_step(a,b):
        """Retain the UE source line of each early return without a new decision."""
        lines = part(a, b).splitlines(keepends=True)
        for line in range(a, b+1):
            pos = line-a+2
            if lines[pos].strip() in {"return true;", "return false;"}:
                lines[pos] = lines[pos].replace("return ", f"stepExit = {line}; return ")
            if line == 6591:
                lines[pos] += "stepOld = OldLocation;\n"
            if line == 6705:
                require("GravDir * StepTravelDownHeight" in lines[pos], "Step down moved")
                lines[pos] = ("stepBegin=location; stepGoal=location+GravDir*StepTravelDownHeight;\n"
                              +lines[pos]+"stepHit=Hit; stepBase=PawnFloorPointZ; stepTried=true;\n")
        return "".join(lines)

    functions += (traced_step(6582, 6640)+traced_step(6646, 6646)+traced_step(6648, 6669)
                  +traced_step(6687, 6688)+traced_step(6697, 6796))
    functions += """
void Movement::groundMove(const FVector& Delta, FHitResult& Hit, FStepDownResult* OutStepDownResult) {
""" + part(4750, 4751) + """
    blocked = Hit.bBlockingHit;
""" + part(4754, 4755)+part(4758, 4758)+part(4764, 4773)+part(4775, 4782)+"""
        if(CanStepUp(Hit)) {
""" + part(4787, 4789)+part(4792, 4793)+"""
        } else {
""" + part(4813, 4817)
    # Keep face normals distinct from capsule separation normals on edges.
    convert = (part(18, 113, NORMAL)+part(141, 169, NORMAL)+part(177, 241, NORMAL)
               +part(249, 253, NORMAL))
    convert = re.sub(r"^\s*check\(.*\);[^\n]*$", "", convert, flags=re.M)
    convert = (convert.replace("FORCEINLINE", "inline").replace("int32 ", "int ")
               .replace("IsInvalidFaceIndex(PHit.faceIndex)", "PHit.faceIndex==0xffffffffu")
               .replace("U2PVector(", "(").replace("P2UVector(", "(")
               .replace("FVector::DotProduct(OutNormal, TraceDirectionDenorm)", "OutNormal.dot(TraceDirectionDenorm)"))
    basis = part(114,114,BODY).replace(" PI,", " PxPi,").replace("FMath::Sqrt", "PxSqrt")
    basis += part(156,156,SHAPE)
    # A geometry sweep uses the local pose read back from NpShape. The
    # single FCollisionShape floor query bypasses the shape setter entirely.
    basis += "static const PxQuat ShapeBasis = PxTransform(U2PSphylBasis).getNormalized().q;\n"
    require("CapsuleRotator" in basis and "U2PSphylBasis" in basis, "Unrecognized capsule basis")
    header = (constants + basis + convert + _component_sweep(files, part, native)
              + _orient(part, flags) + native(functions))
    require("Velocity = NewFallVelocity" in header and "SafeMoveUpdatedComponent( Adjusted, Hit)" in header
            and "Movement::FindFloor" in header, "Review character movement code")
    target.parent.mkdir(exist_ok=True, parents=True)
    target.write_text(header, encoding="utf8")
    meta = dict(commit=COMMIT, blobs=blobs, ranges=ranges, header=sha256(target),
                files={str(p.relative_to(ROOT)): sha256(p) for p in (base, ini, walkers)},
                channel=names.index("ECC_WorldDynamic"), block=block, touch=touch,
                terminal_cm_s=float(terminal), orientation=flags)
    target.with_suffix(".json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
