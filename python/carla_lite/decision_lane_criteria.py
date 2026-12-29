"""Original LibCarla projections for Bench2Drive's OutsideRouteLanesTest."""
from . import road_sdk


class NativeLaneMap:
    """Per-episode lookup cache over the process-local, immutable town.

    The criterion uses world metres, lane widths, road/lane IDs, junction
    membership and transform.rotation.yaw in degrees. It does not consume
    the sampled signal adapter's is_intersection alias or its next() method.
    """
    _types = {"Driving": road_sdk.LaneType.Driving, "Parking": road_sdk.LaneType.Parking}

    def __init__(self, assets):
        # Keep a strong reference for the whole episode. The town cache in
        # road_sdk is weak so unused towns can be released between batches.
        self.native = road_sdk.road_map(assets.town)
        meta = assets.map.meta
        if (self.native.town != assets.town or meta["town"] != assets.town
                or self.native.xodr_sha256 != meta["xodr_sha256"]
                or self.native.xodr_sha256 != assets.map.cache.meta["xodr_sha256"]):
            raise ValueError("Lane criteria and native map use different OpenDRIVE sources")
        kinds = meta["kinds"]
        # Filtering a full R-tree for a nonexistent type can visit every
        # lane. Only skip it for a complete, resolved whole-town census.
        self.no_parking = (meta.get("sections", 0) > 0
                           and sum(kinds.values()) == meta["sections"]
                           and not kinds.get("Unresolved") and not kinds.get("Parking"))
        self._last = {}

    def get_waypoint(self, location, lane_type="Driving"):
        try:
            mask = self._types[lane_type]
        except KeyError:
            raise ValueError(f"Unexpected lane criterion type: {lane_type}") from None
        if lane_type == "Parking" and self.no_parking:
            return None
        # The upstream node asks Driving, Parking, Driving at the same
        # position. Never merge masks, quantize a position or ignore height.
        xyz = (location.x, location.y, location.z)
        last = self._last.get(mask)
        if last is not None and last[0] == xyz:
            return last[1]
        wp = self.native.get_waypoint(xyz, project_to_road=True, lane_type=mask)
        if wp is None and lane_type == "Driving":
            raise LookupError(f"No native driving lane at {xyz} in {self.native.town}")
        self._last[mask] = xyz, wp
        return wp
