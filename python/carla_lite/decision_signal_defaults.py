"""Read offline CARLA Win64 signal defaults, without opening capture logs.

The returned source associations describe newly registered traffic lights.
Their state, elapsed time and subsequent ScenarioRunner overrides stay live.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from types import MappingProxyType


_ROOT = Path(__file__).resolve().parents[2] / "data/b2d-map-assets"
_VERIFIED = "stock_order_and_sampled_defaults_verified"
_CANDIDATE = "source_candidate_no_stock_capture"
_PREPLACED_SHA = "f86543c09eb479b2ae53ea1410d2d9246a299ca604eb1cb007edc79562baab08"
_PREPLACED_TOWNS = ("Town03", "Town05", "Town07")


def generated_status(record):
    """Disclose the validation scope independently of measured actor IDs."""
    status = (record or {}).get("status")
    return "verified_by_stock" if status == _VERIFIED else status


@lru_cache(maxsize=1)
def _published():
    path = _ROOT / "signal_defaults.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_bytes())
    if data["schema"] != "carla-lite.generated-lights.1" or data["carla"] != "0.9.15":
        raise ValueError("Wrong generated traffic light dataset")
    return data["towns"]


@lru_cache(maxsize=1)
def _stock():
    path = _ROOT / "stock_signals.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_bytes())
    if data["schema"] != "carla-lite.stock-lights.1":
        raise ValueError("Wrong stock signal registry")
    return data["towns"]


def _cycle(values):
    values = tuple(values)
    if len(values) != 3 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Invalid light cycle")
    return values


@lru_cache(maxsize=1)
def _preplaced():
    path = _ROOT / "preplaced_signals.json"
    if not path.is_file():
        return {}
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _PREPLACED_SHA:
        raise ValueError("Revalidate preplaced signals against the cooked UE packages")
    doc = json.loads(raw)
    if doc["schema"] != "carla-lite.preplaced-lights.1" or doc["carla"] != "0.9.15":
        raise ValueError("Unsupported preplaced lights")
    levels = json.loads((_ROOT / "large_map.json").read_bytes())["towns"]
    for town, item in doc["towns"].items():
        if item["umap_sha256"] != levels[town]["umap_sha256"]:
            raise ValueError("Wrong UE level for preplaced signals")
    return doc["towns"]


@lru_cache(maxsize=4)
def preplaced_defaults(town, xodr_sha256, *, verified_only=False):
    """Original BP_TrafficLightGroup member arrays, not actor spawn order."""
    if verified_only or town not in _PREPLACED_TOWNS:
        return None
    item = _preplaced().get(town)
    if item is None:
        return None
    if (item["town"] != town or item["xodr_sha256"] != xodr_sha256 or item["status"] != _CANDIDATE):
        raise ValueError("Wrong preplaced traffic light town or XODR")
    groups = tuple(tuple(group) for group in item["groups"])
    members = [sid for group in groups for sid in group]
    owners = item["controller_by_id"]
    if (len(members) != len(set(members)) or set(members) != owners.keys()
            or len(set(owners.values())) != len(members)):
        raise ValueError("Ambiguous preplaced controller mapping")
    return MappingProxyType(dict(
        town=town, xodr_sha256=xodr_sha256, status=_CANDIDATE, groups=groups,
        registration_source="ue_preplaced", junction_only=frozenset(),
        durations=MappingProxyType(dict.fromkeys(members, _cycle(item["controlled_default_ryg_s"]))),
        controller_by_id=MappingProxyType(owners), verified=None))


@lru_cache(maxsize=16)
def generated_defaults(town, xodr_sha256, *, verified_only=False):
    """Return an immutable town record, or None for a preplaced/unsupported town.

    verified_only requires a town-wide creation order match and sampled
    controller checks. It does not make unmeasured signals observations.
    """
    item = _published().get(town)
    if item is None:
        return None
    if item["town"] != town or item["xodr_sha256"] != xodr_sha256:
        raise ValueError("Wrong generated signal town or XODR")
    status = item["status"]
    if status not in (_VERIFIED, _CANDIDATE):
        raise ValueError("Unknown signal provenance")
    if verified_only and status != _VERIFIED:
        return None
    order = tuple(item["actor_order"])
    groups = tuple(tuple(g) for g in item["groups"])
    controllers = item["controller_by_id"]
    ids = [sid for group in groups for sid in group]
    excluded = frozenset(item["junction_only"])
    if (not order or len(ids) != len(set(ids)) or set(ids) != set(order)
            or len(ids) != len(order) or set(ids) != controllers.keys()
            or not excluded.isdisjoint(ids) or not all(groups)):
        raise ValueError("Invalid generated light membership")
    proof = item["verified"]
    if status == _VERIFIED and (not proof or proof["ordered_actors"] != len(ids)
                               or not proof["measured_durations"] or not proof["groups"]
                               or not proof["captures"] or proof["captures"] != len(item["stock_meta_sha256"])):
        raise ValueError("Missing signal verification")
    duration = _cycle(item["controlled_default_ryg_s"])
    return MappingProxyType(dict(
        town=town, xodr_sha256=xodr_sha256, status=status, groups=groups,
        durations=MappingProxyType(dict.fromkeys(ids, duration)),
        registration_source="carla_generated", actor_order=order, controller_by_id=MappingProxyType(controllers),
        junction_only=excluded, verified=MappingProxyType(proof) if proof else None))


def merge_registry(town, xodr_sha256, registry=None, *, verified_only=False):
    """Merge a single-town stock record. Existing groups and timings win.

    When no record is supplied use the bundled stock record for covered
    towns. Unsupported towns pass through unchanged. Non-actor junction
    references stay queryable via junction_only and never create clocks.
    """
    if registry is not None and not registry:
        return registry
    lookup = preplaced_defaults if town in _PREPLACED_TOWNS else generated_defaults
    defaults = lookup(town, xodr_sha256, verified_only=verified_only)
    if defaults is None:
        return registry
    if registry is None:
        registry = _stock().get(town)
    if registry is not None and (registry["town"] != town or registry["xodr_sha256"] != xodr_sha256):
        raise ValueError("Wrong stock signal town or XODR")
    result = dict(registry or {})
    if "measured_order_ids" in result:
        # Already merged by another adapter. Keep the original source labels.
        return result
    groups = [list(group) for group in result.get("groups", ())]
    measured = {sid for g in groups for sid in g}
    if not all(groups) or len(measured) != sum(map(len, groups)):
        raise ValueError("Ambiguous stock signal membership")
    cycles = {sid: _cycle(v) for sid, v in result.get("durations", {}).items()}
    if cycles.keys() - measured:
        raise ValueError("Unregistered stock duration")
    measured_times = sorted(cycles)
    by_controller = {}
    owner = defaults["controller_by_id"]
    for sid, cycle in cycles.items():
        if sid in owner and by_controller.setdefault(owner[sid], cycle) != cycle:
            raise ValueError("Conflicting measured controller durations")
    stock_groups = {frozenset(g) for g in groups}
    for group in defaults["groups"]:
        if measured.isdisjoint(group):
            groups.append(list(group))
        elif frozenset(group) not in stock_groups:
            # A different measured topology invalidates inference for the
            # entire overlapping group, including its unmeasured members.
            continue
        for sid in group:
            cycles.setdefault(sid, by_controller.get(owner[sid], defaults["durations"][sid]))
    result.update(town=town, xodr_sha256=xodr_sha256, groups=groups,
                  durations={sid: list(v) for sid, v in cycles.items()},
                  status=defaults["status"], registration_source=defaults["registration_source"],
                  measured_order_ids=sorted(measured),
                  measured_duration_ids=measured_times,
                  junction_only=sorted(defaults["junction_only"] - measured))
    result.setdefault("binding", "ue_preplaced_xodr_sha256" if lookup is preplaced_defaults else "generated_xodr_sha256")
    return result
