"""Optional Win64 C++ packing for the unchanged CARLA DLL call interfaces."""
import os
from importlib.util import find_spec

pack = None
mode = os.environ.get("CARLA_LITE_TRAFFIC_PACK", "auto")
if mode not in ("0", "1", "auto"):
    raise ValueError("CARLA_LITE_TRAFFIC_PACK must be 0, 1 or auto")
if mode == "1" or mode == "auto" and find_spec(__package__ + "._traffic_pack"):
    from . import _traffic_pack as pack
    if pack.ABI != 1:
        raise ImportError("Rebuild the traffic packing extension")
