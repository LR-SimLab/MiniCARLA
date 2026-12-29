"""Pinned CARLA hidden Road_Crosswalk actors. Never an OpenDRIVE override."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

_FILE = Path(__file__).resolve().parents[2]/"data/b2d-map-assets/crosswalk_zones.json"
_SHA = "54aaca5b18361df3f7b4540e426b56d5b2f8472797b8c8643fe0a48feb28164e"
_COUNTS = {"Town01":40, "Town02":20}


@lru_cache(maxsize=1)
def _read():
    raw = _FILE.read_bytes()
    if sha256(raw).hexdigest()!=_SHA:
        raise ValueError("Unverified CARLA crossing data. Review decision_speed_crossings.py --publish.")
    data = json.loads(raw)
    if data["schema"]!=1 or data["towns"].keys()!=_COUNTS.keys():
        raise ValueError("Invalid CARLA crossing schema")
    result = {}
    for town,n in _COUNTS.items():
        records = data["towns"][town]["zones"]
        rings = tuple(tuple(tuple(map(float,p)) for p in row["vertices_m"]) for row in records)
        if len(rings)!=n or any(len(r)!=5 or r[0]!=r[-1] or any(len(p)!=3 for p in r) for r in rings):
            raise ValueError("Invalid CARLA crossing geometry")
        result[town] = rings
    return result


def polygons(town: str) -> tuple[tuple[tuple[float,float,float], ...], ...]:
    """Closed XYZ rings in CARLA world metres. Empty means no published evidence."""
    if town not in _COUNTS:
        return ()
    try:
        return _read()[town]
    except FileNotFoundError:
        return ()
