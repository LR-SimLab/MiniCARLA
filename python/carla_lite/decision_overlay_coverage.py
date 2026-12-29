"""Pinned offline proof that the cooked route tiles contain no extra mesh props."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

PUBLISHED = Path(__file__).resolve().parents[2] / "data/b2d-map-assets/overlay_coverage.json"
PUBLISHED_SHA256 = "84d6d955cf07cef9126a2a57674795dd1c0cbe4a4d982229536d8aa6c3983dc2"


class EmptyOverlayProof(NamedTuple):
    id: str
    town: str
    base_manifest_sha256: str
    unmatched_surfaces: tuple[str, ...]


@lru_cache(maxsize=2)
def _read(raw):
    if hashlib.sha256(raw).hexdigest() != PUBLISHED_SHA256:
        return {}
    doc = json.loads(raw)
    if doc["schema"] != 1:
        return {}
    return {(row["id"], row["town"], row["base_manifest_sha256"]):
            EmptyOverlayProof(row["id"], row["town"], row["base_manifest_sha256"],
                              tuple(row["unmatched_surfaces"])) for row in doc["routes"]}


def verified_empty(route_id, town, base_manifest_sha256):
    """Call only if no overlay file exists. Pass the actual loaded bundle digest."""
    if not isinstance(town, str) or not isinstance(base_manifest_sha256, str):
        return None
    try:
        with PUBLISHED.open("rb") as stream:
            raw = stream.read(65537)
    except OSError:
        return None
    # Windows Git checkouts may materialize CRLF. Pin LF bytes including all other whitespace.
    return _read(raw.replace(b"\r\n", b"\n")).get((str(route_id), town, base_manifest_sha256))


NEIGHBORS = PUBLISHED.with_name("neighbor_gutters.json")
NEIGHBORS_SHA256 = "405e48fb9b456df1b3b4e979aad2e5058026f1b3c266f7b6819e800944432f0e"


@lru_cache(1)
def _separation(raw):
    if hashlib.sha256(raw).hexdigest()!=NEIGHBORS_SHA256:
        return {}
    return json.loads(raw)["routes"]


def neighbor_distance(proof):
    """Conservative XY distance to the closest unmatched mesh, in metres."""
    if proof is None or not proof.unmatched_surfaces:return None
    try:
        with NEIGHBORS.open("rb") as f:
            records=_separation(f.read(65537).replace(b"\r\n",b"\n")).get(proof.id,())
    except OSError:
        return None
    if ({r["actor"] for r in records}!=set(proof.unmatched_surfaces) or
            any(r["status"]!="separated" or r["base_manifest_sha256"]!=proof.base_manifest_sha256
                for r in records)):
        return None
    return min(r["xy_distance_lower_bound_m"] for r in records)
