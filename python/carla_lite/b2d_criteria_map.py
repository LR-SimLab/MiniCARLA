"""Join route criteria with verified map assets and per-frame signal observations."""
from collections.abc import Mapping
from functools import cached_property
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from .b2d_criteria import B2DCriteria, Point, Pose
from .maps import MapCache

_DATA = Path(__file__).resolve().parents[2] / "data"
_PHASES = ("Red", "Yellow", "Green")


def _xyz(p):
    return p.x, p.y, p.z


class _Road:
    """Projection onto sampled LibCarla driving lanes; do not join nearby decks."""
    def __init__(self, assets):
        self.assets = assets
        self.cache = assets.map.cache
        self._has_parking = bool(assets.map.meta["kinds"].get("Parking", 0))
        self._last = None
        summary = getattr(assets, "summary", {})
        if summary.get("xodr_sha256", self.cache.meta["xodr_sha256"]) != self.cache.meta["xodr_sha256"]:
            raise ValueError("Route and lane cache use different maps")

    @cached_property
    def _driving(self):
        # Keep file-backed storage but drop memmap's subclass machinery on
        # each scalar/row lookup. Parking-only providers need no lane tables.
        m = self.cache
        points = np.asarray(m.points).view()
        sections = np.asarray(m.sections).view()
        points.setflags(write=False)
        sections.setflags(write=False)
        ends = sections[:, 5]
        if isinstance(m, MapCache) and not m.sections.flags.writeable:
            # A single compact search column per town, owned by that map.
            # No permanent registry holds old towns after a route switch.
            if not hasattr(m, "_criteria_ends"):
                column = np.ascontiguousarray(ends)
                column.setflags(write=False)
                m._criteria_ends = column
            ends = m._criteria_ends
        return points, sections, ends

    def waypoint(self, index, xyz=None, depth=0):
        m = self.cache
        points, sections, ends = self._driving
        section = int(ends.searchsorted(index, side="right"))
        road, sid, lane, jid, _, end = map(int, sections[section])
        r = points[index]
        pose = Pose(r[:3] if xyz is None else xyz, r[3], r[8])
        def successors(distance):
            # Bound upstream traffic-light search on incomplete/cyclic topology.
            if depth >= 512:
                raise LookupError("No intersection reached on this sampled lane")
            remaining, i, p = distance, index, pose.location
            for _ in range(64):
                targets = ([i+1] if i+1 < end else
                           [int(sections[k, 4]) for k in m._out.get(section, ())])
                if not targets:
                    return []
                if i+1 >= end:
                    return [self.waypoint(j, depth=depth+1) for j in targets if
                            p.distance(Point(*points[j, :3])) <= 2*m.meta["step"]+.5]
                q = Point(*points[i+1, :3])
                gap = p.distance(q)
                if remaining < gap - 1e-5:
                    t = remaining / gap
                    point = tuple(a + t*(b-a) for a, b in zip(_xyz(p), _xyz(q)))
                    return [self.waypoint(i, point, depth+1)]
                i += 1
                remaining -= gap
                if remaining <= 1e-5:
                    return [self.waypoint(i, depth=depth+1)]
                p = q
            raise LookupError("Waypoint successor search exceeded observed lane samples")
        return NS(transform=pose, lane_width=float(r[4]), road_id=road, section_id=sid, lane_id=lane,
                  is_junction=jid != -1, is_intersection=jid != -1, next=successors)

    def get_waypoint(self, location, lane_type="Driving"):
        xyz = _xyz(location)
        if lane_type == "Parking":
            return self._parking(xyz)
        if lane_type != "Driving":
            raise ValueError(lane_type)
        if self._last and self._last[0] == xyz:
            return self._last[1]
        m = self.cache
        for radius, z in ((8., 3.), (40., 8.)):
            try:
                i = m.nearest(xyz, radius, z)
                break
            except LookupError:
                continue
        else:
            raise LookupError(f"No mapped driving lane near {xyz}; check pose and map coverage")
        # Avoid charging the longitudinal sample spacing as lateral departure.
        points, sections, ends = self._driving
        section = int(ends.searchsorted(i, side="right"))
        begin, end = sections[section, 4:6]
        p = points[i, :3].astype(float)
        best, segment = p, i
        for j in (i - 1, i + 1):
            if begin <= j < end:
                d = points[j, :3] - p
                t = max(0., min(1., float((xyz-p) @ d) / max(float(d @ d), 1e-12)))
                q = p + t*d
                if math.dist(q, xyz) < math.dist(best, xyz):
                    best, segment = q, min(i, j)
        wp = self.waypoint(segment, best)
        self._last = xyz, wp
        return wp

    def _parking(self, xyz):
        if not self._has_parking:
            return None
        parking = getattr(self.assets.map, "_parking_spatial", None)
        if parking is not None:
            ids = parking.nearby(xyz, radius=8., z_tol=3.)
            if not len(ids):
                return None
            candidates = parking.points[ids]
        else:
            # External route providers may implement only the general query.
            nearby = self.assets.nearby(xyz, radius=8., z_tol=3.)
            lanes = self.assets.map.lanes
            candidates = (row for row, key in zip(nearby["extra"], nearby["extra_lanes"])
                          if lanes[tuple(key)]["kind"] == "Parking")
        point = min(candidates, key=lambda p: math.dist(p[:3], xyz), default=None)
        if point is None:
            return None
        return NS(transform=Pose(point[:3], point[3], point[5]), lane_width=float(point[4]))


def _lights(assets, road):
    refs = assets.anchors["lights"]
    measured = [r for r in refs if r["source"] == "world_snapshot"]
    if not measured:
        return {}
    snapshot = json.loads((_DATA / "exports" / assets.town / "world.json").read_text(encoding="utf8"))
    if snapshot["xodr_sha256"] != road.cache.meta["xodr_sha256"]:
        raise ValueError("Traffic signals and lane cache use different maps")
    ids = {str(x["signal"]): int(x["actor"]) for x in snapshot["lights"]}
    actors = {}
    for ref in measured:
        sid = str(ref["id"])
        if sid not in actors:
            trigger = ref["trigger_local"]
            transform = Pose(ref["xyz"], ref["yaw"])
            actors[sid] = NS(type_id="traffic.traffic_light", id=ids[sid], state=None,
                             snapshot_phase=ref["phase"], get_transform=lambda t=transform: t,
                             trigger_volume=NS(location=Point(*trigger[:3]), extent=Point(*trigger[3:6])),
                             stop_waypoints=[])
        rid, section, lane = ref["lane"]
        actors[sid].stop_waypoints.append(NS(
            transform=Pose(ref["stop_xyz"], ref["stop_yaw"]), lane_width=2*ref["half_width"],
            road_id=rid, section_id=section, lane_id=lane))
    return actors


def _component_actor(ref, box):
    """UE returns the combined centre in actor coordinates, preserving extents."""
    pose = Pose(ref["xyz"], ref["yaw"])
    off = Point(*box["xyz"]) - pose.location
    c, s = math.cos(ref["yaw"]), math.sin(ref["yaw"])
    local = Point(c*off.x + s*off.y, c*off.y - s*off.x, off.z)
    return NS(id=int(ref["id"]), state=None, snapshot_phase=None, get_transform=lambda: pose,
              type_id="traffic.stop" if ref["kind"] == "206" else "traffic.traffic_light",
              trigger_volume=NS(location=local, extent=Point(*box["extent"])))


class _MappedCriteria(B2DCriteria):
    def step(self, *args, **kwargs):
        if not self._has_update:
            for actor in self.lights.values():
                actor.state = actor.snapshot_phase if self._frozen else None
        self._has_update = False
        self.map_evidence["frames"] += 1
        self.map_evidence["unknown_light_frames"] += sum(
            a.state is None for a in self.lights.values())
        return super().step(*args, **kwargs)

    def result(self, **kwargs):
        result = super().result(**kwargs)
        result["map_evidence"] = self.map_evidence.copy()
        return result


def build_criteria(assets, *, dt=.05, minimum_speed=False, ego_half_length=2.4,
                   use_snapshot_phase=False, stop_signs=(), use_component_boxes=False, light_bounds=None,
                   placed_stops=(),painted_stops=(),native_lane_criteria=False):
    """Use measured signal geometry only. Frozen phases require explicit opt-in.

    stop_signs may contain measured traffic.stop actors with a trigger_volume.
    A 206 landmark alone is not a CARLA stop-sign trigger. Source-derived
    component boxes are opt-in and never take precedence over measured actors.
    native_lane_criteria loads the verified LibCarla town only for the
    outside-lane and wrong-direction checks in OutsideRouteLanesTest.
    """
    if not isinstance(native_lane_criteria, bool):
        raise ValueError("Expected a boolean native_lane_criteria")
    road = _Road(assets)
    lights = _lights(assets, road)
    if light_bounds:
        for ref in assets.anchors['lights']:
            sid=str(ref['id'])
            if sid in lights or sid not in light_bounds:continue
            b=light_bounds[sid]
            actor=dict(ref,xyz=b['actor_xyz'],yaw=b['actor_yaw'])
            lights[sid]=_component_actor(actor,b)
    stops = tuple(stop_signs)+tuple(
        _component_actor(dict(xyz=b['actor_xyz'],yaw=b['actor_yaw'],kind='206',id=-(j+1)),b)
        for j,b in enumerate(placed_stops))
    if any("traffic.stop" not in s.type_id or not hasattr(s, "trigger_volume") for s in stops):
        raise ValueError("Expected measured traffic.stop actors with trigger volumes")
    measured = sorted(lights)
    derived_stops = {}
    if use_component_boxes:
        for row in assets.anchors["lights"] + assets.anchors["signs"]:
            sid = str(row["id"])
            if row.get("kind") == "1000001" and sid not in lights:
                group = lights
            elif row.get("kind") == "206" and not stops and sid not in derived_stops and sid not in painted_stops:
                group = derived_stops
            else:
                continue
            box = assets.map.effect_box(row)
            if box is not None and box["source"] == "carla_component_derived":
                group[sid] = _component_actor(row, box)
    lane_map = None
    if native_lane_criteria:
        from .decision_lane_criteria import NativeLaneMap
        lane_map = NativeLaneMap(assets)
    criteria = _MappedCriteria(
        assets.route, dt=dt, minimum_speed=minimum_speed, ego_half_length=ego_half_length,
        map_api=road, lane_map=lane_map,
        signals=(*lights.values(), *stops, *derived_stops.values()), scenario_name=assets.scenario)
    criteria.lights = lights
    criteria._lines = [(str(x["id"]), x["stop_xyz"]) for x in assets.anchors["lights"]
                       if str(x["id"]) in lights]
    criteria._has_update = False
    criteria._frozen = bool(use_snapshot_phase)
    criteria.map_evidence = dict(
        town=assets.town, lane_step_m=road.cache.meta["step"], frames=0,
        measured_light_ids=measured, stop_actors=len(stops),
        derived_light_ids=sorted(set(lights)-set(measured)), derived_stop_ids=sorted(derived_stops),
        reference_only_lights=sorted({str(x["id"]) for x in assets.anchors["lights"]
                                      if str(x["id"]) not in lights}),
        stop_landmarks=sorted({str(x["id"]) for x in assets.anchors["signs"] if x.get("kind") == "206"}),
        frozen_phase_fallback=criteria._frozen, unknown_light_frames=0, unmatched_phase_rows=0)
    if lane_map is not None:
        criteria.map_evidence["outside_route_lanes"] = dict(
            source="LibCarla", xodr_sha256=lane_map.native.xodr_sha256,
            no_parking=lane_map.no_parking)
    return criteria


def _phase(value):
    if value in _PHASES:
        return value
    if value in (0, 1, 2):
        return _PHASES[int(value)]
    raise ValueError(f"Expected 0/1/2 or Red/Yellow/Green, got {value!r}")


def update_signals(criteria, rows):
    """Set phases for the next step. Return matched OpenDRIVE signal IDs.

    Accept {signal_id: phase}, {'actor:<actor_id>': phase} or [N,10] kind 6
    stop lines with phase at column 9. No group extrapolation or stale phases.
    """
    if criteria._result is not None:
        raise RuntimeError("Episode was finalized")
    lights = criteria.lights
    pending = {}
    unmatched = 0

    def set_one(sid, value):
        state = _phase(value)
        if sid in pending and pending[sid] != state:
            raise ValueError(f"Conflicting phases for signal {sid}")
        pending[sid] = state

    if isinstance(rows, Mapping):
        aliases = {f"actor:{lights[sid].id}": sid for sid in criteria.map_evidence["measured_light_ids"]}
        for key, value in rows.items():
            sid = aliases.get(str(key), str(key))
            if sid not in lights:
                unmatched += 1
                continue
            set_one(sid, value)
    else:
        data = np.asarray(rows)
        if data.size and (data.ndim != 2 or data.shape[1] != 10):
            raise ValueError("Expected [N,10] semantic actor rows")
        for r in data:
            if r[8] != 6:
                continue
            matches = {sid for sid, xyz in criteria._lines if math.dist(r[:3], xyz) <= .25}
            if len(matches) != 1:
                unmatched += 1
                continue
            set_one(matches.pop(), r[9])
    for sid, actor in lights.items():
        actor.state = pending.get(sid)
    criteria._has_update = True
    criteria.map_evidence["unmatched_phase_rows"] += unmatched
    return sorted(pending)
