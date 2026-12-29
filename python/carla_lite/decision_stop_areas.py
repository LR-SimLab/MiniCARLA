"""Read route-linked UStopSignComponent geometry without opening an ODR map."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path


PATH = Path(__file__).resolve().parents[2] / "data/b2d-map-assets/stop_areas.json"
SHA256 = "fdfd8ff9d4eccdbbb5527a192d340e497a3e13467871e24c841752f90292e126"


@lru_cache(1)
def _table():
    try:
        raw = PATH.read_bytes()
    except FileNotFoundError:
        return {}
    if sha256(raw).hexdigest() != SHA256:
        raise ValueError("Stop-area revision mismatch. Verify the native export before publishing.")
    pack = json.loads(raw)
    if (pack["schema"] != 1 or pack["counts"]["routes"] != 220 or
            pack["fields"] != "kind source_road conflict_road x y z pitch yaw roll ex ey ez"):
        raise ValueError("Invalid stop-area schema")
    for name, town in pack["towns"].items():
        allowed = {sid for ids in town["routes"].values() for sid in ids}
        allowed.difference_update(town["excluded_stencils"])
        if allowed != town["signals"].keys():
            raise ValueError("Incomplete stop-area coverage in " + name)
        if not allowed:
            continue
        counts = Counter(row[0] for boxes in town["signals"].values() for row in boxes)
        if dict(counts, signals=len(allowed)) != town["selected_counts"]:
            raise ValueError("Stop-area count mismatch in " + name)
    return pack["towns"]


@lru_cache(16)
def _meta(town):
    meta = json.loads((PATH.parent / "towns" / town / "meta.json").read_bytes())
    if meta["town"] != town:
        raise ValueError("Stop-area town mismatch")
    return meta["xml_sha256"], meta["xodr_sha256"]


@lru_cache(128)
def _decode(town, sid):
    stops, checks = [], []
    for row in _table()[town]["signals"][sid]:
        kind, source, conflict, x, y, z, pitch, yaw, roll, ex, ey, ez = row
        if (kind not in ("stop", "junction", "approach") or (kind == "stop") != (conflict is None)
                or not all(map(math.isfinite, row[3:])) or min(ex, ey, ez) <= 0):
            raise ValueError(f"Invalid stop area {town}/{sid}")
        target = stops if kind == "stop" else checks
        target.append(dict(xyz=(x,y,z), pitch=pitch, yaw=yaw, roll=roll, extent=(ex,ey,ez),
                           source_road=source, conflict_road=conflict, kind=kind,
                           applies_global_to_local=kind != "approach"))
    if not stops:
        raise ValueError(f"No stop effect {town}/{sid}")
    return stops, checks


def areas(assets):
    """Return complete stop/check lists keyed by OpenDRIVE signal ID.

    None denotes missing evidence or placed actors without confirmed IDs.
    {} denotes a known route without active generated stop signs. Coordinates
    are global metres at origin zero, radians, half-extents. Approach boxes
    omit the explicit GlobalToLocalTransform call during initialization.
    Each list entry represents a component, including repeated centres.
    """
    town, rid = assets.town, str(assets.id)
    record = _table().get(town)
    if record is None or rid not in record["routes"]:
        return None
    anchors = sorted({str(s["id"]) for s in assets.anchors["signs"] if str(s["kind"]) == "206"})
    expected = record["xml_sha256"], record["xodr_sha256"]
    if (_meta(town) != expected or assets.summary["xodr_sha256"] != expected[1]
            or anchors != record["routes"][rid]):
        raise ValueError(f"Stop-area route or map mismatch: {town}/{rid}")
    if record["unbound_placed_count"]:
        return None
    result = {}
    for sid in anchors:
        if sid in record["excluded_stencils"]:
            continue
        stops, checks = _decode(town, sid)
        # Keep cached geometry independent of per-episode callback bookkeeping.
        result[sid] = dict(stop_boxes=[b.copy() for b in stops], check_boxes=[b.copy() for b in checks])
    return result
