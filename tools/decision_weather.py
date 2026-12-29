"""Extract the static 0.0.4 route weather without a CARLA or UE dependency.

Run with --write to publish data/decision-weather.json. Without --write this
reparses the pinned inputs and checks every byte of the published manifest.
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import struct
from types import SimpleNamespace
import xml.etree.ElementTree as ET

if __package__:
    from .b2d_stock_plan import XML
else:
    from b2d_stock_plan import XML

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / ".sources/carla/LibCarla/source/carla/rpc/WeatherParameters.h"
PARSER = ROOT / ".sources/Bench2Drive/leaderboard/leaderboard/utils/route_parser.py"
OUTPUT = ROOT / "data/decision-weather.json"
PINS = {
    PARSER: "5445b69dc7078bd45734de169eee0fad98901da3f28a0f965bebc24a7bfd6659",
    HEADER: "2f680dd20d59695fadc97005aedd4effa4562b2d9a2e6ec7666142f2ba6b35b5",
    XML: "f9bce9fd9315a8c96e2df66cb4626438fc3f3a38e18a8de0f0fcf66d564497e3",
}
LIGHT_FIELDS = ("sun_altitude_angle", "precipitation", "fog_density")


def _read(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS[path]:
        raise ValueError(f"Weather source revision mismatch: {path}")
    return raw


def _float32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _original():
    """Isolate the stock staticmethod. Only substitute its RPC value object."""
    header = _read(HEADER).decode("utf8")
    decls = re.findall(r"^\s*float (\w+) = ([-\d.]+)f;", header, re.M)
    defaults = {key: _float32(float(value)) for key, value in decls}
    if len(defaults) != 14 or not set(LIGHT_FIELDS) <= defaults.keys():
        raise ValueError("Unexpected CARLA RPC weather fields")

    class Parameters:
        __slots__ = tuple(defaults)

        def __init__(self, **values):
            for key, value in (defaults | values).items():
                setattr(self, key, value)

    cls, = (n for n in ast.parse(_read(PARSER)).body
            if isinstance(n, ast.ClassDef) and n.name == "RouteParser")
    fn, = (n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "parse_weather")
    if [ast.unparse(d) for d in fn.decorator_list] != ["staticmethod"]:
        raise ValueError("Unexpected RouteParser.parse_weather method")
    fn.decorator_list = []
    env = {"carla": SimpleNamespace(WeatherParameters=Parameters)}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(PARSER), "exec"), env)
    return tuple(defaults), env["parse_weather"]


def _static_profile(route, fields, parse):
    rid = route.attrib["id"]
    samples = parse(route)
    absent = route.find("weathers") is None
    if [p for p, _ in samples] != ([0] if absent else [0, 100]):
        raise ValueError(f"Unexpected weather endpoints for {rid}")
    rows = [tuple(_float32(getattr(weather, key)) for key in fields) for _, weather in samples]
    if any(not math.isfinite(x) for row in rows for x in row):
        raise ValueError(f"Nonfinite weather for {rid}")
    changed = [key for i, key in enumerate(fields) if any(row[i] != rows[0][i] for row in rows)]
    if changed:
        raise ValueError(f"Dynamic weather for {rid}: {changed}")
    return rows[0], absent


def extract():
    fields, parse = _original()
    profiles, routes, default_ids = {}, {}, []
    for route in ET.fromstring(_read(XML)).iter("route"):
        rid = route.attrib["id"]
        if not rid.isdecimal() or rid in routes:
            raise ValueError(f"Invalid weather route ID {rid}")
        row, defaulted = _static_profile(route, fields, parse)
        routes[rid] = profiles.setdefault(row, len(profiles))
        if defaulted:
            default_ids.append(rid)
    if len(routes) != 220 or len(default_ids) != 5:
        raise ValueError("Expected 215 two-endpoint routes and five defaults")
    return {
        "schema": 1,
        "sha256": {p.relative_to(ROOT).as_posix(): digest for p, digest in PINS.items()},
        "fields": list(fields), "profiles": [list(row) for row in profiles],
        "routes": routes, "default_ids": default_ids,
    }


def encode(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = extract()
    raw = encode(data)
    if args.write:
        pending = OUTPUT.with_suffix(".json.tmp")
        with pending.open("xb") as f:
            f.write(raw)
        pending.replace(OUTPUT)
    if OUTPUT.read_bytes().replace(b"\r\n", b"\n") != raw:
        raise ValueError("Published weather differs from pinned sources")
    altitude = data["fields"].index("sun_altitude_angle")
    counts = Counter(data["profiles"][i][altitude] for i in data["routes"].values())
    print(len(data["routes"]), "routes,", len(data["profiles"]), "profiles, sun altitude", dict(counts))
    print("SHA256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
