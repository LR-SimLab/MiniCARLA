"""Generate the private, source-pinned UE 4.26 grounded WalkerControl path.

Run with the build directory's walker_input.inl as the only argument.
No Git operations, compiler, server or asset loading required.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

from ue_physics import COMMIT, REPO, ROOT, require

CORE = "Engine/Source/Runtime/Core/Public/"
COMPONENTS = "Engine/Source/Runtime/Engine/Private/Components/"
CHAR = COMPONENTS + "CharacterMovementComponent.cpp"
MOVE = COMPONENTS + "MovementComponent.cpp"
VECTOR = CORE + "Math/Vector.h"
MATH = CORE + "Math/UnrealMathUtility.h"
SSE = CORE + "Math/UnrealPlatformMathSSE.h"
PINS = {
    CHAR: "9e2ed0f5c3eedc5ea2481ef591d6696881a95f76",
    MOVE: "4bd566863811c7ee22d1d1079e491d297c4c8acc",
    VECTOR: "aa00cb8b726a8c53df71422a3db9a03e49b9fc99",
    MATH: "88c80de997bf025d83d6d1dc9b405ef731675afb",
    CORE + "Windows/WindowsPlatformMath.h": "9bd1810b127f8a20f18bd9b0b1453ddc1047bc1f",
    CORE + "Math/UnrealPlatformMathSSE4.h": "684e1c421cbf2015e80395e05347f068f615acf2",
    SSE: "eaccb675adca1386347982f0d946f87498f84630",
}
WALKER = ROOT / ".sources/carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Walker"
CONTROL = {"WalkerController.cpp": "3aff28741439b6d0ef12163454d7473f1c0883f4db7ff1b7f8a845c5cef321f9",
           "WalkerController.h": "28978b89e1678662bf351632d9daa51ceaa85a83b7da382407e120aa53dcf185"}


def source(path, oid):
    raw = path.read_bytes()
    require(hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest() == oid,
            f"Unexpected UE blob {path.name}")
    return raw.decode("utf-8-sig").splitlines()


def native(text):
    """Keep UE algorithm bodies. Adapt vector storage and constant host conditions."""
    for old, new in (
        ("UCharacterMovementComponent::", "Input::"), ("UMovementComponent::", "Input::"),
        ("int32 Iterations", "int Iterations"),
        ("FVector::ZeroVector", "FVector(0.f)"),
        ("FVector::DotProduct(Acceleration, OldVelocity)", "Acceleration.dot(OldVelocity)"),
        ("(Velocity | OldVel)", "Velocity.dot(OldVel)"),
        (".SizeSquared()", ".magnitudeSquared()"), (".Size()", ".magnitude()"),
        (".IsZero()", ".isZero()"), ("Delta.IsNearlyZero()", "nearZero(Delta)"),
        ("GetMaxBrakingDeceleration()", "BrakingDecelerationWalking"),
        ("(bUseSeparateBrakingFriction ? BrakingFriction : Friction)", "Friction"),
        (" || (CharacterOwner && CharacterOwner->GetLocalRole() == ROLE_SimulatedProxy && !bWasSimulatingRootMotion)", ""),
    ):
        text = text.replace(old, new)
    text = re.sub(r"(\w+)\.GetSafeNormal\(\)", r"safeNormal(\1)", text)
    text = re.sub(r"(\w+)\.GetClampedToMaxSize\((\w+(?:\.\w+)?)\)", r"clamped(\1, \2)", text)
    text = re.sub(r"\.([XYZ])\b", lambda m: "." + m[1].lower(), text)
    return re.sub(r"^(float|void|FVector|bool) Input::", r"inline \1 Input::", text, flags=re.M)


def generate():
    require(COMMIT == "e9d9e60c85f643e10eeb03f42f61554d18dcb30f", "Review UE revision")
    for name, pin in CONTROL.items():
        require(hashlib.sha256((WALKER/name).read_bytes()).hexdigest() == pin, name)
    files = {path: source(REPO/path, oid) for path, oid in PINS.items()}
    ranges = []

    def part(a, b, path=CHAR):
        ranges.append([path, a, b])
        return '\n#line %d "%s"\n' % (a, path) + '\n'.join(files[path][a-1:b]) + '\n'

    def constant(n):
        value = files[CHAR][n-1].strip().split("//")[0].strip()
        if value.startswith("const float "):
            return value.replace("const float UCharacterMovementComponent::", "constexpr float ")
        return ("constexpr int " if n == 432 else "constexpr float ") + value

    require("bUseSeparateBrakingFriction = false" in files[CHAR][520] and
            "bMaintainHorizontalGroundVelocity = true" in files[CHAR][522] and
            "bUseRVOAvoidance = false" in files[CHAR][553], "Unexpected UE walking defaults")
    numbers = (81, 84, 416, 431, 432, 467, 468)
    constants = "\n".join(constant(n) for n in numbers) + "\n"
    constants += re.sub(r"#define (\w+)\s+(\(\S+\))", r"constexpr float \1 = \2;", part(49, 50, MATH))
    # The Win64 scalar InvSqrt runs two SSE refinements. PxVec3's generic
    # getNormalized() does not implement the UE tolerance branch or this path.
    helpers = "inline float FMath::InvSqrt(float F)" + part(23, 59, SSE)
    for signature, a, b in (
        ("bool nearZero(const FVector& v, float Tolerance=KINDA_SMALL_NUMBER)", 1511,1516),
        ("FVector clamped(const FVector& v, float MaxSize)", 1635,1651),
        ("FVector safeNormal(const FVector& v, float Tolerance=SMALL_NUMBER)", 1763,1777),
    ):
        code = part(a,b,VECTOR).replace("SizeSquared()", "v.magnitudeSquared()").replace("*this", "v")
        helpers += "inline " + signature + re.sub(r"\b([XYZ])\b", lambda m: "v."+m[1].lower(), code)
    # Authoritative WalkerControl with no navigation requests, forced acceleration,
    # RVO, animation, crouch, water or external movement.
    methods = (part(402,410,MOVE) + part(3701,3704) + part(7077,7092) + part(7105,7114)
               + part(3732,3782) + part(3206,3214) + part(3216,3219) + part(3221,3221)
               + part(3243,3286) + part(3300,3300)
               + part(7121,7122) + part(7124,7130) + part(7142,7146))
    # The host performs movement and feedback itself. At the stock 50ms tick
    # this loop executes once, and the returned vector precedes MoveAlongFloor.
    methods += """
inline FVector Input::displacement(const FVector& InputVector, float deltaTime) {
    FVector displacementCm(0.f);
    int Iterations = 0;
""" + part(5567,5568) + part(4866,4866) + """
    while (remainingTime >= MIN_TICK_TIME && Iterations < MaxSimulationIterations) {
""" + part(4871,4871) + part(4873,4874) + part(4827,4827) + part(4887,4887) + part(4892,4892) + \
        part(4908,4910) + part(4913,4917) + """
        {
            displacementCm += Delta;
        }
    }
    return displacementCm;
}
"""
    header = constants + native(helpers + methods)
    require(header.count("{") == header.count("}") and not any(
        s in header for s in ("CharacterOwner", "GetClampedToMaxSize", "GetSafeNormal", "FVector::",
                              "GetMaxBrakingDeceleration", "UMovementComponent::", "#define")),
        "Review walker input adapter")
    return header, dict(commit=COMMIT, blobs=PINS, ranges=ranges, constants=list(numbers),
                        carla=CONTROL, header=hashlib.sha256(header.encode()).hexdigest())


def build(target):
    target = Path(target)
    header, meta = generate()
    target.parent.mkdir(exist_ok=True, parents=True)
    for path, raw in ((target, header.encode()), (target.with_suffix(".json"), json.dumps(meta, indent=2).encode())):
        if not path.exists() or path.read_bytes() != raw:
            path.write_bytes(raw)
    return meta


if __name__ == "__main__":
    build(sys.argv[1])
