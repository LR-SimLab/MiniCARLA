"""Export only effective Drive4W input rates differing from UE's constructor.

Run with --write to publish the tiny table. Without arguments this checks it
against the local cooked CDOs and UE source. No CARLA service or SDK call.
"""
import argparse
import hashlib
import json

if __package__:
    from . import decision_drivetrain as dt
else:
    import decision_drivetrain as dt

DATA = dt.FLEET.parent
TARGET = DATA / "decision-rates.json"
ORDER = ("ThrottleInputRate", "BrakeInputRate", "HandbrakeInputRate", "SteeringInputRate")


def pack(rates):
    values = [dt.f32(rates[key][side]) for key in ORDER for side in ("RiseRate", "FallRate")]
    if any(x < 0 for x in values):
        raise ValueError("Negative Drive4W input rate")
    return values


def extract():
    defaults = pack(dt._defaults()[0])
    manifest = dict(schema=1, order=ORDER, defaults=defaults, overrides={}, sources={}, models={})
    for filename in ("decision-spawn.json", "decision-bikes/derived.json"):
        src = (DATA/filename).read_bytes()
        manifest["sources"][filename] = hashlib.sha256(src).hexdigest()
        for key, model in json.loads(src)["models"].items():
            if key in manifest["models"] or not key.startswith("vehicle.") or "/" in key or "\\" in key:
                raise ValueError("Invalid model key")
            cdo = (dt.FLEET/key/"vehicle.json").read_bytes()
            sha = hashlib.sha256(cdo).hexdigest()
            v = json.loads(cdo)
            if sha != model["vehicle_json_sha256"] or v["blueprint"] != key:
                raise ValueError("Stale CDO " + key)
            values = pack(dt.extract(v, bikes=True)["input_rates"])
            manifest["models"][key] = sha
            if values != defaults:
                manifest["overrides"][key] = values
    return (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = extract()
    if args.write:
        temporary = TARGET.with_suffix(".json.tmp")
        temporary.write_bytes(data)
        temporary.replace(TARGET)
    if TARGET.read_bytes() != data:
        raise ValueError("Stale input rate export")
    print(hashlib.sha256(data).hexdigest(), json.loads(data)["overrides"])


if __name__ == "__main__":
    main()
