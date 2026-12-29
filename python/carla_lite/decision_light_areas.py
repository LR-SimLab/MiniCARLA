"""Read generated CARLA signal effects. All units are global metres and radians.

One output entry per GenerateTrafficLightBox call, including repeated boxes.
The immutable rows contain original LibCarla float-degree angles as well as
wrapped radians. They precede UE attachment, shifting and overlap dispatch.
"""
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
from types import MappingProxyType

from .decision_signal_defaults import generated_defaults

DATA = Path(__file__).resolve().parents[2]/"data/b2d-map-assets"
PATH = DATA/"light_areas.json"
PACK_SHA256 = "db365ac1aa99a72e6e985f4112461b602c685c3eb744278b8b5818c0cf52ff03"
DEFAULTS_SHA256 = "1c85a803e6f2d26a02881f99b44030c57c000cc48cb11a95cc1a262f252caa9e"
SOURCES = {
    "TrafficLightComponent":"42e113c95b417e53a7a7781a734a0cc7d4f74a63ae58a22ca5eabf20bdc69a80",
    "TrafficLightManager":"3dfa41701dc4b210d10dafadcf2fc45eadf4e4557ed94893942c990bab0740fb",
    "SignComponent":"094b520ce3b52714e5e9457965a294a96558ae716648ce2547242e53141e318e",
    "libcarla":"665cece0884e96eae66348d8ed72ae1fd9575d7f88be2001bdd7358ecac5910b",
    "defaults":DEFAULTS_SHA256,
}
SCHEMA = "carla-lite.generated-light-areas.1"


def canonical(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,separators=(",",":")).encode()


def validate(raw, expected_sha256=None):
    if expected_sha256 is not None and sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Unexpected light areas pack")
    doc = json.loads(raw)
    if (doc["schema"] != SCHEMA or doc["sources"] != SOURCES or not doc["towns"] or
            doc.pop("payload_sha256") != sha256(canonical(doc)).hexdigest()):
        raise ValueError("Invalid light geometry or source hashes")
    return doc


def _boxes(rows):
    output = []
    for i,b in enumerate(rows):
        values = (*b["xyz"],*b["rotation_deg"],*b["extent"],b["pitch"],b["yaw"],b["roll"],b["s"])
        if (b["occurrence"] != i or any(len(b[k]) != 3 for k in ("xyz","rotation_deg","extent"))
                or not all(map(math.isfinite,values)) or min(b["extent"]) <= 0
                or b["source_lane"] == 0 or b["lane"] == 0
                or any(math.radians((angle+180)%360-180) != b[field]
                       for angle,field in zip(b["rotation_deg"],("pitch","yaw","roll")))):
            raise ValueError("Invalid light component geometry")
        output.append(MappingProxyType({k:tuple(v) if isinstance(v,list) else v for k,v in b.items()}))
    return tuple(output)


def check_town(name, info):
    meta = json.loads((DATA/"towns"/name/"meta.json").read_bytes())
    record = generated_defaults(name,meta["xodr_sha256"])
    if (record is None or record["registration_source"] != "carla_generated"
            or info["status"] != record["status"] or info["town"] != name
            or info["xodr_sha256"] != meta["xodr_sha256"] or info["xml_sha256"] != meta["xml_sha256"]
            or set(record["actor_order"]) != info["signals"].keys()
            or set(info["junction_only"]) != record["junction_only"]
            or info["box_count"] != sum(map(len,info["signals"].values()))):
        raise ValueError("Generated light provenance mismatch: "+name)
    return record


@lru_cache(maxsize=1)
def _published():
    if not PATH.is_file():
        return {}
    if sha256((DATA/"signal_defaults.json").read_bytes()).hexdigest() != DEFAULTS_SHA256:
        raise ValueError("Unrecognized light registry")
    return validate(PATH.read_bytes(),expected_sha256=PACK_SHA256)["towns"]


@lru_cache(maxsize=4)
def _town(name):
    info = _published()[name]
    check_town(name,info)
    return MappingProxyType({sid:_boxes(rows) for sid,rows in info["signals"].items()})


def areas(assets, *, verified_only=False):
    """Town-wide boxes by signal ID. None means no trusted generated-town pack.

    Missing IDs are unbound. An empty tuple means InitializeSign emitted no box.
    verified_only requires measured actor order, not measurements of each box.
    """
    town = assets.town
    info = _published().get(town)
    if info is None:
        return None
    if info["xodr_sha256"] != assets.summary["xodr_sha256"]:
        raise ValueError("Wrong map for generated light geometry")
    if verified_only and generated_defaults(town,info["xodr_sha256"],verified_only=True) is None:
        return None
    return _town(town)
