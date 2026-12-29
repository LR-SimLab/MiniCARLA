"""Read selected tagged exports and reference poses of CARLA 0.9.15 Win64 MKZ.

Strictly scoped to these UE4 split packages. No loading of native code, no
assumptions about engine defaults, and no PhysX native blob deserialization.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

ROOT = Path(".sources/server/WindowsNoEditor/CarlaUE4/Content/Carla")
BP = Path("Blueprints/Vehicles")
MODEL = BP / "LincolnMKZ2020"
PHYS = Path("Static/Car/4Wheeled/LincolnMKZ2020")
RUNTIME = Path("data/vehicles/vehicle.lincoln.mkz_2020.json")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unpack(data, offset, fmt):
    require(offset >= 0, "negative offset")
    return struct.unpack_from("<" + fmt, data, offset)


class Package:
    def __init__(self, root, path):
        a, e = [(root / path).with_suffix(ext).read_bytes() for ext in (".uasset", ".uexp")]
        self.e = e
        self.base = len(a)
        self.result = dict(path=path.as_posix(), uasset_sha256=sha256(a).hexdigest(),
                           uexp_sha256=sha256(e).hexdigest(), exports={})
        require(a[:8].hex() == "c1832a9ef9ffffff" and unpack(a, 24, "i")[0] == len(a)
                and a[32:37] == b"None\0", f"Unsupported package layout {path}")
        count, offset, _, _, ne, oe, ni, oi, dep = unpack(a, 41, "9i")
        require(0 < count < len(a) and 0 <= oi <= oi + 28*ni <= oe <= oe + 104*ne <= dep <= len(a),
                f"Invalid tables {path}")
        self.names = []
        for _ in range(count):
            n, = unpack(a, offset, "i")
            offset += 4
            end = offset + abs(n) * (2 if n < 0 else 1)
            require(end + 4 <= oi, "bad name")
            self.names.append(a[offset:end].decode("utf-16-le" if n < 0 else "utf8").rstrip("\0"))
            offset = end + 4
        self.imports = [unpack(a, oi + i*28, "7i") for i in range(ni)]
        self.exports = [unpack(a, oe + i*104, "7i2q") for i in range(ne)]

    def name(self, i, number):
        require(0 <= i < len(self.names) and number >= 0, "bad FName")
        return self.names[i] + (f"_{number-1}" if number else "")

    def fname(self, pos):
        return self.name(*unpack(self.e, pos, "ii"))

    def obj(self, i):
        if i < 0:
            return self.name(*self.imports[-i-1][5:7])
        if i > 0:
            return self.name(*self.exports[i-1][4:6])
        return None

    def ancestry(self, index):
        chain = []
        while index:
            require(len(chain) < len(self.imports)+len(self.exports), "outer cycle")
            chain.append(self.obj(index))
            index = self.imports[-index-1][4] if index < 0 else self.exports[index-1][3]
        return list(reversed(chain))

    def tag(self, start, limit):
        key, typ = self.fname(start), self.fname(start + 8)
        size, index = unpack(self.e, start + 16, "ii")
        o, sub = start + 24, None
        if typ == "StructProperty":
            sub, o = self.fname(o), o + 24
        elif typ in ("ByteProperty", "EnumProperty", "ArrayProperty"):
            sub, o = self.fname(o), o + 8
        elif typ == "BoolProperty":
            require(self.e[o] in (0, 1) and size == 0, "bad inline bool")
            sub, o = bool(self.e[o]), o + 1
        require(self.e[o] in (0, 1), "bad property GUID flag")
        o += 1 + 16 * self.e[o]
        require(0 <= size <= limit-o and index >= 0, f"bad size at {key} {start}")
        return key + (f"[{index}]" if index else ""), typ, sub, o, o+size

    def array(self, path, sub, o, end):
        n, = unpack(self.e, o, "i")
        o += 4
        require(0 <= n <= end-o, f"bad array {path}")
        meta = self.audit[path]
        meta["count"] = n
        if sub in ("IntProperty", "ObjectProperty"):
            require(o + 4*n == end, path)
            values = unpack(self.e, o, f"{n}i")
            return list(map(self.obj, values)) if sub == "ObjectProperty" else list(values)
        require(sub == "StructProperty", path)
        _, typ, inner, o, stop = self.tag(o, end)
        require(typ == sub and stop == end, path)
        meta.update(element=inner, elements_offset=o)
        if inner == "Vector":
            require(o + 12*n == end, path)
            return dict(count=n, sha256=sha256(self.e[o:end]).hexdigest(),
                        bounds_cm=[[f(axis) for axis in zip(*struct.iter_unpack("<3f", self.e[o:end]))]
                                   for f in (min, max)])
        if inner == "RichCurveKey":
            require(o + 27*n == end, path)
            fields = ("InterpMode", "TangentMode", "TangentWeightMode", "Time", "Value",
                      "ArriveTangent", "ArriveTangentWeight", "LeaveTangent", "LeaveTangentWeight")
            return [dict(zip(fields, row)) for row in struct.iter_unpack("<3B6f", self.e[o:end])]
        result = []
        for i in range(n):
            item, o = self.props(f"{path}[{i}].", o, end)
            result.append(item)
        require(o == end, path)
        return result

    def props(self, prefix, o, limit):
        result = {}
        while o+8 <= limit:
            if self.fname(o) == "None":
                return result, o+8
            key, typ, sub, p, end = self.tag(o, limit)
            path = prefix + key
            require(key not in result, path)
            self.audit[path] = dict(tag=o, payload=p, size=end-p, type=typ, subtype=sub)
            if path in ("LODInfo", "SamplingInfo", "StaticMaterials"):
                value = {"skipped": True}
            elif typ == "BoolProperty":
                value = sub
            elif typ in ("FloatProperty", "IntProperty", "ObjectProperty"):
                require(end-p == 4, path)
                value, = unpack(self.e, p, "f" if typ == "FloatProperty" else "i")
                if typ == "ObjectProperty":
                    self.audit[path]["package_index"] = value
                    self.audit[path]["object_path"] = self.ancestry(value)
                    value = self.obj(value)
            elif typ in ("NameProperty", "ByteProperty", "EnumProperty"):
                require(end-p == 8, path)
                value = self.fname(p)
            elif typ == "ArrayProperty":
                value = self.array(path, sub, p, end)
            elif typ == "StructProperty":
                fmt = {"Quat":"4f", "Vector":"3f", "Rotator":"3f", "Box":"6fB"}.get(sub)
                if fmt:
                    value = list(struct.unpack("<"+fmt, self.e[p:end]))
                else:
                    value, stop = self.props(path+".", p, end)
                    require(stop == end, path)
            else:
                raise ValueError(f"unsupported {path} {typ}")
            result[key], o = value, end
        raise ValueError(f"missing None tag at {prefix}")

    def read(self, index):
        row = self.exports[index-1]
        start = row[-1]-self.base
        end = start + row[-2]
        require(0 <= start < end <= len(self.e), "bad export")
        self.audit = {}
        values, stop = self.props("", start, end)
        self.result["exports"][self.obj(index)] = dict(
            index=index, class_name=self.obj(row[0]), template=self.obj(row[2]),
            template_path=self.ancestry(row[2]),
            start=start, tagged_end=stop, end=end, values=values, tags=self.audit)
        return values

    def reference(self, count):
        row = self.result["exports"][self.obj(1)]
        sig = struct.pack("<4i", count, self.names.index("Vehicle_Base"), 0, -1)
        o = self.e.index(sig, row["tagged_end"], row["end"])
        require(self.e.find(sig, o+1, row["end"]) < 0, "ambiguous bone array")
        start = o+4+count*12
        require(unpack(self.e, start, "i") == (count,) and start+4+40*count <= row["end"], "poses")
        bones = {}
        for i in range(count):
            name, number, parent = unpack(self.e, o+4+i*12, "3i")
            name = self.name(name, number)
            pos = start+4+40*i
            t = unpack(self.e, pos, "10f")
            require(name not in bones and (-1 < parent < i if i else parent == -1)
                    and abs(sum(q*q for q in t[:4])-1) < 1e-5, "invalid reference bone")
            bones[name] = dict(index=i, parent=parent, pose_offset=pos, xyzw=t[:4],
                               xyz_cm=t[4:7], scale=t[7:])
        self.result.update(reference_offset=o, bones=bones)
        return bones


def extract(root):
    packages = {}

    def package(path, *indices):
        p = Package(root, path)
        packages[path.name] = p.result
        return [p.read(i) for i in indices]

    vehicle, sensor, motion = package(MODEL/"BP_Lincoln2020", 75, 90, 117)
    package(BP/"BaseVehiclePawn", 33, 34, 36)
    tire, = package(BP/"CommonTireConfig", 1)
    shape, _ = package(BP/"Wheel_Shape", 1, 3)
    wheels = []
    for setup in motion["WheelSetups"]:
        name = setup["WheelClass"]
        require(name.endswith("_C") and Path(name).name == name, "unexpected wheel blueprint")
        wheel, = package(MODEL/name[:-2], 2)
        require(wheel["TireConfig"] == "CommonTireConfig" and wheel["CollisionMesh"] == "Wheel_Shape",
                "unexpected wheel links")
        wheels.append(wheel)

    mesh = Package(root, PHYS/vehicle["SkeletalMesh"])
    packages[vehicle["SkeletalMesh"]] = mesh.result
    links = mesh.read(1)
    skeleton = Package(root, PHYS/links["Skeleton"])
    packages[links["Skeleton"]] = skeleton.result
    n = len(skeleton.read(1)["BoneTree"])
    ref, alt = mesh.reference(n), skeleton.reference(n)
    require(ref.keys() == alt.keys(), "mismatched bone names")
    asset = package(PHYS/links["PhysicsAsset"], *range(1, 11))
    for source in (shape, asset[5]):
        convex, = source["AggGeom"]["ConvexElems"]
        minimum, maximum = convex["VertexData"]["bounds_cm"]
        require(minimum + maximum + [1] == convex["ElemBox"], "invalid convex bounds")
    anchors = {item["DefaultInstance"]["JointName"]: item["DefaultInstance"]["Pos2"]
               for item in asset[1:5]}
    root_pose = ref["Vehicle_Base"]
    require(root_pose["xyzw"] == (0, 0, 0, 1) and root_pose["scale"] == (1, 1, 1), "root transform")
    poses = []
    for setup in motion["WheelSetups"]:
        bone = setup["BoneName"]
        require(ref[bone]["parent"] == alt[bone]["parent"] == 0, bone)
        xyz = [sum(coords) for coords in zip(root_pose["xyz_cm"], ref[bone]["xyz_cm"], setup["AdditionalOffset"])]
        poses.append(dict(bone=bone, mesh_plus_offset_cm=xyz, skeleton_parent_cm=alt[bone]["xyz_cm"],
                          constraint_pos2_cm=anchors[bone]))
    return dict(packages=packages, movement=motion, wheel_defaults=wheels, tire=tire,
                COMNudge_cm=vehicle["BodyInstance"]["COMNudge"], wheel_positions=poses,
                sensor_mesh=sensor["StaticMesh"], chassis=asset[5])


def compare(data, path):
    blob = path.read_bytes()
    record = json.loads(blob)
    require(record["blueprint"] == "vehicle.lincoln.mkz_2020", "wrong API vehicle")
    api, m = record["physics_control"], record["transform"]["inverse_matrix"]
    movement = data["movement"]
    keys = movement["EngineSetup"]["TorqueCurve"]["EditorCurveData"]["Keys"]
    transmission = movement["TransmissionSetup"]
    expected = dict(mass=movement["Mass"], max_rpm=movement["EngineSetup"]["MaxRPM"],
                    torque_curve=[[k["Time"], k["Value"]] for k in keys],
                    final_ratio=transmission["FinalRatio"], gear_switch_time=transmission["GearSwitchTime"],
                    damping_rate_full_throttle=movement["EngineSetup"]["DampingRateFullThrottle"],
                    forward_gears=[dict(ratio=g["Ratio"], up_ratio=g["UpRatio"], down_ratio=g["DownRatio"])
                                   for g in transmission["ForwardGears"]])
    checks = {key: value == api[key] for key, value in expected.items()}
    require(len(api["wheels"]) == len(data["wheel_defaults"]) == 4, "wheel count")
    results = []
    for i, (actual, wheel, pose) in enumerate(zip(api["wheels"], data["wheel_defaults"], data["wheel_positions"])):
        xyz = [sum(row[j]*actual["position"][j] for j in range(3)) + 100*row[3] for row in m[:3]]
        results.append(dict(bone=pose["bone"], api_local_cm=xyz,
                            api_minus_mesh_cm=[a-b for a, b in zip(xyz, pose["mesh_plus_offset_cm"])],
                            api_minus_skeleton_cm=[a-b for a, b in zip(xyz, pose["skeleton_parent_cm"])]))
        for field, key in [("ShapeRadius", "radius"), ("MaxBrakeTorque", "max_brake_torque"),
                           ("LatStiffMaxLoad", "lat_stiff_max_load"), ("LatStiffValue", "lat_stiff_value"),
                           ("LongStiffValue", "long_stiff_value"), ("SteerAngle", "max_steer_angle")]:
            if field in wheel:
                checks[f"{i}.{key}"] = actual[key] == wheel[field]
        checks[f"{i}.tire_friction"] = actual["tire_friction"] == data["tire"]["FrictionScale"]
    return dict(api_sha256=sha256(blob).hexdigest(), exact_match=checks, positions=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--api", type=Path, default=RUNTIME if RUNTIME.exists() else None)
    parser.add_argument("--output", type=Path, default=Path("logs/cooked-vehicle"))
    args = parser.parse_args()
    data = extract(args.root)
    packages = data.pop("packages")
    if args.api:
        data["comparison"] = compare(data, args.api)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, obj in [("vehicle", data), ("records", packages)]:
        target = args.output / (name+".json")
        target.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf8")
        print(target)
    print(len(packages), "packages,", sum(len(p["exports"]) for p in packages.values()), "exports")
    if args.api:
        checks = data["comparison"]["exact_match"]
        print(sum(checks.values()), "/", len(checks), "exact API matches")
        print("mismatches:", [k for k, v in checks.items() if not v])


if __name__ == "__main__":
    main()
