"""Initial Bench2Drive vehicle light commands, no CARLA import or tick.

Only the explicit scenario creation commands are covered. Automatic lights,
weather and later manual changes remain the responsibility of the simulator.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path


MANIFEST = Path(__file__).resolve().parents[2] / "data/decision-actor-lights.json"
SHA256 = "5798155b6b253bcbe34ff0cc188e560e099fed6aec925bce53fdf92b50986898"


@lru_cache(maxsize=1)
def _load():
    raw = MANIFEST.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected Bench2Drive actor light manifest revision")
    data = json.loads(raw)
    if data["schema"] != 1:
        raise ValueError("Unsupported actor light manifest schema")
    return data


def initial_lights(route_id, actor_key, type_id, *, scenario=None, previous=0) -> int:
    """Return CARLA VehicleLightState bits at Host construction.

    actor_key is the integer world.actors key (0 for ego), not the simulator
    UID. Before blueprint resolution only the exact cached wildcard is valid.
    After resolution the model must match the source request and attributes.
    Preserve existing bits for source OR operations and unmodified actors.
    """
    data = _load()
    row = data["routes"].get(str(route_id))
    if row is None:
        return int(previous)
    if scenario is not None and scenario != row["scenario"]:
        raise ValueError(f"Unexpected scenario for route {route_id}")
    if actor_key != row["actor_key"]:
        return int(previous)
    rule = data["rules"][row["owner"]]
    if type_id != rule["model"] and type_id not in rule["models"]:
        raise ValueError(f"Unexpected light target {type_id} for {route_id} actor {actor_key}")
    if rule["operation"] == "or":
        return int(previous) | rule["value"]
    return rule["value"]
