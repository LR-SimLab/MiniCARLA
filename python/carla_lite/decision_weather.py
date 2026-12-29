"""Bench2Drive 0.0.4 weather commands, not measured atmospheric conditions.

All 14 CARLA RPC fields are constant along each of the 220 stock routes.
Five routes without a weather element use RouteParser's default. A raw -1
is preserved as an unspecified command. In particular seven routes have
sun_altitude_angle, precipitation and fog_density all equal to -1. Do not
interpret those as measured light-stage inputs. A sun altitude of -90 is
an explicit nighttime command. No weather interpolation or rendering occurs.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[2] / "data/decision-weather.json"
SHA256 = "a1e83121b9be74ff97ef1a9fefb3b13433a1dd94d21411e44248106c3f71307c"


@lru_cache(maxsize=1)
def _load():
    # The digest pins both the derived commands and the three source hashes.
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Weather manifest mismatch. Recheck tools/decision_weather.py")
    data = json.loads(raw)
    if data["schema"] != 1:
        raise ValueError("Unexpected weather schema")
    profiles = [dict(zip(data["fields"], row, strict=True)) for row in data["profiles"]]
    return {rid: profiles[index] for rid, index in data["routes"].items()}


def weather_for(route_id) -> dict[str, float] | None:
    """Return a fresh copy of the route's CARLA weather or None for unknown IDs."""
    profile = _load().get(str(route_id))
    return None if profile is None else profile.copy()
