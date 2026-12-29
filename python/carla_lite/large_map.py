"""CARLA 0.9.15 LargeMapManager coordinate origin, in UE integer centimetres.

Call with the global location in metres **after** the spawn offsets have been
applied. A new world starts at zero. A reused world retains its own origin.
No recorded positions or route IDs are needed at runtime.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


_CONFIG = Path(__file__).resolve().parents[2]/"data/b2d-map-assets/large_map.json"
_DIGEST = "ed9e0d6df15081dd742a79cd3c93b84c7f071957b50988419d5551fad37a22fe"


@lru_cache(1)
def _towns():
    raw = _CONFIG.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=_DIGEST:
        raise ValueError("Unexpected LargeMapManager asset digest")
    return json.loads(raw)["towns"]


def has_manager(town):
    """Check the cooked map before consulting any preceding spawn history."""
    return bool(_towns()[town]["manager"])


def initial_origin(town,xyz_m,previous_cm=(0,0,0)):
    """Apply the hero's check once. Return (X,Y,Z) integer centimetres.

    This is not a global tile lookup. CheckIfRebaseIsNeeded uses 3D *local*
    distance, even when the actor has crossed the previous tile boundary.
    """
    info = _towns().get(town)
    if info is None:
        raise ValueError("Unknown CARLA town")
    pos = np.asarray(xyz_m,dtype=np.float64)
    prev = np.asarray(previous_cm,dtype=np.float64)
    if (pos.shape!=(3,) or prev.shape!=(3,) or not np.isfinite(pos).all() or
            not np.isfinite(prev).all() or np.any(np.abs(pos)>1.e7) or
            np.any(np.abs(prev)>2**31-1) or not np.array_equal(prev,np.trunc(prev))):
        raise ValueError("Expected finite XYZ metres and integral origin centimetres")
    if not info["manager"]:
        return (0,0,0)
    # Location::operator FVector and LargeMapManager::GlobalToLocalLocation.
    actor = pos.astype(np.float32)*np.float32(100.) - prev.astype(np.float32)
    d = actor*actor
    threshold = np.float32(info["rebase_distance_cm"])
    if d[0]+d[1]+d[2] <= threshold*threshold:
        return tuple(map(int,prev))
    # GetTileVectorID(FDVector) constructs a double from CurrentOriginD +
    # FVector. FDVector::operator/ multiplies by a *float* reciprocal before
    # ToFIntVector truncates toward zero. The two Y negations cancel.
    side = np.float32(info["tile_side_cm"])
    zero = np.asarray(info["tile0_cm"],np.float32)
    half = side*np.array([.5,-.5,0.],np.float32)
    base = zero-half+np.asarray(info["local_tile_offset_cm"],np.float32)
    q = (prev+actor-base)*float(np.float32(1.)/side)
    tile = np.trunc(q).astype(np.float32)
    tile[2] = 0.  # GetTileID packs X and Y only
    return tuple(map(int,tile*side+zero))
