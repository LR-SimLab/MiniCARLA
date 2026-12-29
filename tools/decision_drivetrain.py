"""Offline UE4.26 Drive4W settings from one model's cooked CDO.

Only --audit opens the measured runtime catalog. Extraction needs no UE
process, Python CARLA bindings, working PhysX scene or measured vehicle.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parents[1]
FLEET = ROOT / "data/fleet-vehicles"
UE = ROOT / ".sources/ue4-carla-physics/Engine/Plugins/Runtime/PhysXVehicles/Source/PhysXVehicles"
PX = ROOT / ".sources/pxue/PhysX_3.4/Include/vehicle/PxVehicleComponents.h"
FILES = {
    UE / "Private/WheeledVehicleMovementComponent4W.cpp":
        "a334dab741e245fcfcfd76d9474c716fb2c7ac0f4a71ce884dac7f0397b656a5",
    UE / "Private/WheeledVehicleMovementComponent.cpp":
        "e2f4c6c58bc1ba8f847af3101494d336d505c1c40e287a7a554f578cfa308b52",
    UE / "Public/WheeledVehicleMovementComponent.h":
        "022c46bfb86da2614d03e55e2415d6119a486ebfdce187a1e8539d7cb1f226d6",
    PX: "10b376fee14cd653d04c8248fad6fade9c25b7baf1836cf4d71f3b8af363a9cc",
    ROOT / ".sources/ue4-carla-physics/Engine/Source/Programs/UnrealBuildTool/Platform/Windows/VCToolChain.cs":
        "fcafc603ef90a66ad6c852083fa9fc461b4ad4b525cd878886875ba651f6dc8b",
}
_F = struct.Struct("<f")


def f32(x):
    v = _F.unpack(_F.pack(x))[0]
    if not math.isfinite(v):
        raise ValueError("Nonfinite drivetrain input")
    return v


def _cm2(x):
    # VCToolChain /fp:fast folds the two multipliers in UE's M2ToCm2.
    return f32(x * 10000.)


def _convert(x, factor, divisor):
    # Match Win64 RPMToOmega's reciprocal multiply and constant folding.
    # A direct double division changes the measured engine by up to two ULP.
    return f32(x * f32(f32(factor) * f32(1. / f32(divisor))))


def _clamp(v):
    return max(0., min(1., f32(v)))


def _overlay(parent, child):
    # Cooked Blueprint structs only serialize changed fields. Arrays replace
    # their parent, whereas an empty tagged struct retains inherited fields.
    result = dict(parent)
    for key, value in child.items():
        result[key] = _overlay(parent.get(key, {}), value) if isinstance(value, dict) else value
    return result


@lru_cache(1)
def _defaults():
    texts = []
    for path, expected in FILES.items():
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Unreviewed constructor source: " + path.name)
        texts.append(raw.decode("utf-8-sig"))
    four, movement, _, sdk, msvc = texts
    if 'Arguments.Add("/fp:fast")' not in msvc:
        raise ValueError("Unexpected floating point configuration")

    def number(source, pattern):
        match = re.search(pattern + r"\s*(-?[\d.]+)f?", source)
        if not match:
            raise ValueError("Missing constructor constant: " + pattern)
        return f32(float(match[1]))

    def px(key):
        return number(sdk, r"\bm" + key + r"\(")

    def base(key):
        return number(movement, r"\b" + re.escape(key) + r"\s*=")

    rpm = _convert(px("MaxOmega"), 30., math.pi)
    torque = [[f32(f32(float(x)) * rpm), f32(f32(float(y)) * px("PeakTorque"))]
              for x, y in re.findall(r"mTorqueCurve.addPair\(([\d.]+)f,\s*([\d.]+)f\)", sdk)]
    steer = [[f32(float(x)), f32(float(y))] for x, y in re.findall(
        r"SteeringCurveData->AddKey\(([\d.]+)f,\s*([\d.]+)f\)", four)]
    if len(torque) != 3 or len(steer) != 4:
        raise ValueError("Unexpected Drive4W constructor curves")
    engine = {k: px(k) for k in ("MOI", "DampingRateFullThrottle",
              "DampingRateZeroThrottleClutchEngaged", "DampingRateZeroThrottleClutchDisengaged")}
    engine["MaxRPM"] = rpm
    up = number(sdk, r"mUpRatios\[i\]=")
    down = number(sdk, r"mDownRatios\[i\]=")
    ratios = [number(sdk, r"mRatios\[PxVehicleGearsData::e" + gear + r"\]=")
              for gear in ("REVERSE", "NEUTRAL", "FIRST", "SECOND", "THIRD", "FOURTH", "FIFTH")]
    transmission = dict(GearSwitchTime=px("SwitchTime"), ReverseGearRatio=ratios[0],
        GearAutoBoxLatency=number(sdk, r"mDownRatios\[PxVehicleGearsData::eREVERSE\]="),
        NeutralGearUpRatio=number(sdk, r"mUpRatios\[PxVehicleGearsData::eNEUTRAL\]="),
        ForwardGears=[dict(Ratio=r, DownRatio=down, UpRatio=up) for r in ratios[2:]],
        FinalRatio=px("FinalRatio"), ClutchStrength=px("Strength"), bUseGearAutoBox=True)
    diff = {k: px(k) for k in ("FrontRearSplit", "FrontLeftRightSplit", "RearLeftRightSplit",
                                "CentreBias", "FrontBias", "RearBias")}
    diff["DifferentialType"] = "EVehicleDifferential4W::LimitedSlip_4W"
    defaults = {k: base(k) for k in ("Mass", "DragCoefficient", "ChassisHeight", "ChassisWidth",
                                      "IdleBrakeInput")}
    for field in ("SteeringInputRate", "BrakeInputRate", "HandbrakeInputRate", "ThrottleInputRate"):
        defaults[field] = {k: base(field + "." + k) for k in ("RiseRate", "FallRate")}
    defaults.update(EngineSetup=engine, TransmissionSetup=transmission,
                    DifferentialSetup=diff, AckermannAccuracy=px("Accuracy"))
    return defaults, torque, steer, up, down, ratios[1], int(px("EstimateIterations"))


def _keys(curve, default):
    if curve.get("ExternalCurve"):
        raise ValueError("An external curve must be loaded from its own asset")
    keys = curve.get("EditorCurveData", {}).get("Keys")
    if keys is None:
        return [list(k) for k in default]
    if not keys:
        raise ValueError("Explicitly empty curve")
    return [[f32(k["Time"]), f32(k["Value"])] for k in keys]


def extract(vehicle, *, centres_cm=None, bikes=False):
    """Return isolated Drive4W fields following tools/fleet_profiles.py layout.

    centres_cm optionally supplies the four finalized PhysX wheel center
    offsets, FL/FR/RL/RR. Without these, use same-asset mesh positions. A
    shared COM translation cancels except for single-precision rounding.
    """
    key = vehicle["blueprint"]
    if __package__:
        from .decision_bike_source import is_bike_4w
    else:
        from decision_bike_source import is_bike_4w
    if (vehicle["factory"]["NumberOfWheels"] != 4 and not (bikes and is_bike_4w(vehicle))) or vehicle["package"] != vehicle["factory"]["Class"]:
        raise ValueError(f"{key}: expected the matching four-wheel vehicle CDO")
    defaults, torque, steer, up, down, neutral, iterations = _defaults()
    cfg = _overlay(_overlay(defaults, vehicle["parent_movement"]), vehicle["movement"])
    e, t, d = cfg["EngineSetup"], cfg["TransmissionSetup"], cfg["DifferentialSetup"]
    torque = _keys(e["TorqueCurve"], torque)
    steer = _keys(cfg["SteeringCurve"], steer)
    peak = max(k[1] for k in torque)
    rpm = f32(e["MaxRPM"])
    if min(peak, rpm) <= 0 or not 1 <= len(t["ForwardGears"]) <= 30:
        raise ValueError(f"{key}: invalid torque range or forward gear count")
    if not isinstance(d, dict):
        raise ValueError("DriveNW is not a Drive4W differential")
    gears = [dict(ratio=f32(g["Ratio"]), up_ratio=f32(g["UpRatio"]),
                  down_ratio=f32(g["DownRatio"])) for g in t["ForwardGears"]]
    ctl = dict(torque_curve=torque, steering_curve=steer, max_rpm=rpm, moi=e["MOI"],
        damping_rate_full_throttle=e["DampingRateFullThrottle"],
        damping_rate_zero_throttle_clutch_engaged=e["DampingRateZeroThrottleClutchEngaged"],
        damping_rate_zero_throttle_clutch_disengaged=e["DampingRateZeroThrottleClutchDisengaged"],
        use_gear_autobox=t["bUseGearAutoBox"], gear_switch_time=t["GearSwitchTime"],
        clutch_strength=t["ClutchStrength"], final_ratio=t["FinalRatio"], forward_gears=gears,
        mass=cfg["Mass"], drag_coefficient=cfg["DragCoefficient"])
    engine = [_cm2(ctl["moi"]), _cm2(peak), _convert(rpm, math.pi, 30.),
              _cm2(ctl["damping_rate_full_throttle"]),
              _cm2(ctl["damping_rate_zero_throttle_clutch_engaged"]),
              _cm2(ctl["damping_rate_zero_throttle_clutch_disengaged"])]
    # FVehicleEngineData::FindPeakTorque considers all keys, before truncation.
    curve = [v for x, y in torque[:8] for v in (_clamp(x / rpm), _clamp(y / peak))]
    kinds = ("LimitedSlip_4W", "LimitedSlip_FrontDrive", "LimitedSlip_RearDrive",
             "Open_4W", "Open_FrontDrive", "Open_RearDrive")
    diff_type = kinds.index(d["DifferentialType"].removeprefix("EVehicleDifferential4W::"))
    diff = [f32(d[k]) for k in ("FrontRearSplit", "FrontLeftRightSplit", "RearLeftRightSplit",
                               "CentreBias", "FrontBias", "RearBias")]
    source = "physx_centres_cm" if centres_cm is not None else "mesh_plus_offset_cm"
    if centres_cm is None:
        centres_cm = [w[source] for w in vehicle["wheel_positions"]]
    if len(centres_cm) != 4 or any(len(v) != 3 for v in centres_cm):
        raise ValueError("Expected four wheel centers")
    ackermann = [cfg["AckermannAccuracy"]]
    for i, j, axis in ((1, 0, 1), (3, 2, 1), (0, 2, 0)):
        ackermann.append(abs(f32(f32(centres_cm[i][axis]) - f32(centres_cm[j][axis]))))
    latency = f32(t["GearAutoBoxLatency"])
    physx = dict(blueprint=key, engine=engine, curve_count=len(curve)//2, curve=curve,
        gears=[t["ReverseGearRatio"], neutral, *(g["ratio"] for g in gears)],
        final_ratio=t["FinalRatio"], switch_time=t["GearSwitchTime"],
        clutch=_cm2(t["ClutchStrength"]), clutch_mode=[1, iterations],
        up=[up, t["NeutralGearUpRatio"], *(g["up_ratio"] for g in gears)],
        # PxVehicleAutoBoxData::setLatency stores this in eREVERSE.
        down=[latency, down, *(g["down_ratio"] for g in gears)], latency=latency,
        diff=diff, diff_type=diff_type, ackermann=ackermann)
    return dict(blueprint=key, physics_control=ctl, physx=physx, ackermann_source=source,
                drag_size_cm=[cfg["ChassisWidth"], cfg["ChassisHeight"]],
                steering_cm_s=[[_convert(x, 100000., 3600.), _clamp(y)] for x,y in steer[:8]],
                input_rates={k: cfg[k].copy() for k in cfg if k.endswith("InputRate")},
                idle_brake_input=cfg["IdleBrakeInput"],
                source_sha256_lf={p.name: digest for p, digest in FILES.items()})


def load(key):
    if not re.fullmatch(r"vehicle\.[a-z0-9_-]+\.[a-z0-9_-]+", key):
        raise ValueError("Invalid vehicle ID")
    raw = (FLEET / key / "vehicle.json").read_bytes()
    vehicle = json.loads(raw)
    if vehicle["blueprint"] != key:
        raise ValueError("Mismatched vehicle ID")
    result = extract(vehicle)
    result["vehicle_json_sha256"] = hashlib.sha256(raw).hexdigest()
    return result


def audit():
    """Compare the derived fields with independent CARLA/PhysX captures."""
    models = json.loads((FLEET / "runtime.json").read_bytes())["models"]
    results = {}
    for key, ref in models.items():
        actual = load(key)
        errors = {}
        exact = 0
        for section in ("physics_control", "physx"):
            for name, value in actual[section].items():
                expected = ref[section][name]
                if value == expected:
                    exact += 1
                else:
                    errors[section + "." + name] = dict(derived=value, measured=expected)
        results[key] = dict(exact_fields=exact, differences=errors)
    return results


def main():
    if os.name == "nt":
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        p.cpu_affinity(p.cpu_affinity()[:1])
        if psutil.virtual_memory().available <= 6.5 * 1024**3:
            raise MemoryError("Below 6.5 GiB reserve")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model", nargs="?", default="vehicle.ford.crown")
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()
    print(json.dumps(audit() if args.audit else load(args.model), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
