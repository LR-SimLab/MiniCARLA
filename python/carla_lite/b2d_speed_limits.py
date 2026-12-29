"""Per-controller CARLA speed limit. Units are metres, radians and km/h.

Call update(q) at birth and after each frame. The limit persists on exit.
No world clock, road speed profile or recorded limits enter this component.
"""
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
_CARLA = _ROOT / ".sources/carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla"


@lru_cache(maxsize=1)
def _rules():
    """Extract the pinned controller default and speed box constants."""
    paths = ("Vehicle/WheeledVehicleAIController.h", "Traffic/SpeedLimitComponent.cpp",
             "Traffic/SignComponent.cpp", "Traffic/TrafficLightManager.cpp")
    texts = {name:(_CARLA/name).read_text(encoding="utf-8-sig") for name in paths}
    ai, speed, sign, manager = ("".join(v.split()) for v in texts.values())
    def number(source, pattern):
        matches = re.findall(pattern, source)
        if len(matches) != 1:
            raise ValueError(f"Unexpected CARLA expression: {pattern}")
        return float(matches[0])
    default = number(ai, r"floatSpeedLimit=([\d.]+)f;")
    epsilon = number(speed, r"constdoubleepsilon=([\d.]+);")
    factor = number(speed, r"static_cast<float>\(([\d.]+)f\*Map.GetLaneWidth\(signal_waypoint\)\*0.5\)")
    minimum = number(speed, r"std::max\(([\d.]+)f,BoxSize\)")
    if ("SetSpeedLimit(Signal->GetValue());" not in speed
            or "Controller->SetSpeedLimit(SpeedLimit);" not in speed
            or "OnComponentBeginOverlap.AddDynamic" not in speed
            or "OnComponentEndOverlap" in speed
            or "if(lane<0){signal_waypoint.s=FMath::Clamp(signal_waypoint.s-BoxSize," not in speed
            or "FMath::Clamp(signal_waypoint.s+BoxSize," not in speed
            or "SetBoxExtent(FVector(BoxSize,BoxSize,BoxSize),true)" not in sign):
        raise ValueError("CARLA speed-limit overlap logic changed")
    models = {float(v) for v in re.findall(r'SpeedLimitModels.Add\("(\d+)"', manager)}
    if not models:
        raise ValueError("No CARLA speed limit classes")
    hashes = {k:hashlib.sha256(v.encode()).hexdigest() for k,v in texts.items()}
    return default, epsilon, float(np.float32(factor)), float(np.float32(minimum)), models, hashes


@lru_cache(maxsize=1)
def _ego_box():
    data = json.loads((_ROOT/"data/cooked-mkz-town01/vehicle.json").read_bytes())
    box = data["bounding_box"]
    if data["blueprint"] != "vehicle.lincoln.mkz_2020" or any(box["rotation"]):
        raise ValueError("Expected measured MKZ 2020 local bounding box")
    return np.array(box["location"]), np.array(box["extent"])


def _axes(yaw, pitch=0., roll=0.):
    c, s = math.cos(yaw), math.sin(yaw)
    u, v = math.cos(pitch), math.sin(pitch)
    a, b = math.cos(roll), math.sin(roll)
    return np.array(((c*u, s*u, v), (c*v*b-s*a, s*v*b+c*a, -u*b),
                     (-c*v*a-s*b, -s*v*a+c*b, u*a)))


def _overlaps(delta, a, half, b, extent):
    # OBB separating axes. This is sampled host geometry, not UE contact dispatch.
    r, t = a @ b.T, a @ delta
    z = np.abs(r)
    if (np.any(np.abs(t) > half + z @ extent)
            or np.any(np.abs(b @ delta) > extent + z.T @ half)):
        return False
    for i in range(3):
        j, k = (i+1)%3, (i+2)%3
        for l in range(3):
            n, m = (l+1)%3, (l+2)%3
            if abs(t[k]*r[j,l]-t[j]*r[k,l]) > (
                    half[j]*z[k,l]+half[k]*z[j,l]+extent[n]*z[i,m]+extent[m]*z[i,n]):
                return False
    return True


def _placement(world, row, s, native_map):
    key = tuple(row["lane"])
    if native_map is not None:
        wp = native_map.get_waypoint_xodr(key[0], key[2], s)
        if not wp or (wp.road_id, wp.section_id, wp.lane_id) != key:
            return None
        p, r = wp.transform.location, wp.transform.rotation
        return np.array([p.x,p.y,p.z]), _axes(*map(math.radians,(r.yaw,r.pitch,r.roll)))
    _, points = world.strip(*key)
    station = points[:,6]
    if len(points) < 2:
        return None
    if station[-1] < station[0]:
        points, station = points[::-1], station[::-1]
    if not station[0] <= s <= station[-1]:
        return None
    i = max(1, int(np.searchsorted(station, s)))
    gap = float(station[i])-float(station[i-1])
    if gap <= 0:
        return None
    w = (s-float(station[i-1]))/gap
    a, b = points[i-1].astype(float), points[i].astype(float)
    yaw = a[3]+w*math.remainder(b[3]-a[3], 2*math.pi)
    return a[:3]+w*(b[:3]-a[:3]), _axes(yaw, a[5]+w*(b[5]-a[5]))


class SpeedLimits:
    """One MKZ controller. Optional native_map is an offline same-town carla.Map."""
    def __init__(self, assets, *, native_map=None):
        self._default, epsilon, factor, minimum, models, hashes = _rules()
        self._offset, self._half = _ego_box()
        rows = [r for r in assets.anchors["signs"] if str(r["kind"]) == "274"]
        world = assets.map
        stations = getattr(world,"speed_stations",None) if rows else {}
        if stations is None:
            stations = {}
            for signal in world.cache.signals:
                if str(signal["kind"]) == "274":
                    stations.setdefault((str(signal["id"]), int(signal["road"])), []).append(float(signal["s"]))
        missing, boxes = [], []
        for row in rows:
            sid, key = str(row["id"]), tuple(row["lane"])
            # ObjectParser.cpp labels Speed_ objects "mph". The controller
            # uses GetValue() directly and never performs a unit conversion.
            value = float(row["value"])
            lane = world.lanes.get(key)
            refs = stations.get((sid,key[0]), ())
            if not lane or lane["kind"] != "Driving" or not key[2] or value not in models:
                missing.append([sid, list(key), "unresolved driving lane or speed model"])
                continue
            valid = {s for s in refs if lane["start"] <= s <= lane["end"]}
            if len(valid) != 1:
                missing.append([sid, list(key), "missing or ambiguous signal station"])
                continue
            size = max(minimum, float(np.float32(factor*row["half_width"])))
            target = min(lane["end"]-epsilon, max(lane["start"]+epsilon,
                         valid.pop()+(-size if key[2] < 0 else size)))
            result = _placement(world, row, target, native_map)
            if result is None:
                missing.append([sid, list(key), "no bracketing lane geometry"])
                continue
            center, axes = result
            boxes.append((sid, value, center, axes, np.full(3, size)))
        self._boxes = boxes
        self._centers = np.array([box[2] for box in boxes]).reshape(-1,3)
        self._radius2 = np.array([(np.linalg.norm(self._half)+np.linalg.norm(b[4]))**2 for b in boxes])
        self.evidence = dict(default_kmh=self._default, source_sha256_lf=hashes.copy(),
                             route_references=len(rows), trigger_boxes=len(boxes),
                             missing_geometry=missing, scope="route speed sign anchors",
                             geometry="LibCarla XODR" if native_map is not None else "interpolated LibCarla lane samples",
                             overlap="sampled MKZ bounding box; UE actor collision enablement unverified")
        self.reset()

    def reset(self):
        self.kmh = self._default
        self.last_sign = None
        self._inside = set()
        self._clear_from = None
        # The three entries in each rotated axis have absolute values <= 2.
        # Four times the L1 offset therefore exceeds the length of *any*
        # rotated centre offset, independently of pitch, roll and yaw.
        self._margin = (math.sqrt(float(self._radius2.max())) + 4.*sum(map(abs, self._offset))
                        if self._boxes else 0.)
        self.evidence.update(enter_count=0, conflicting_entries=0)
        return self.kmh

    def for_actor(self,actor):
        """Share the map, with a separate controller and overlap set per car."""
        from copy import copy
        other=copy(self)
        box=actor.bounding_box
        other._offset,other._half=(np.array([p.x,p.y,p.z],float) for p in (box.location,box.extent))
        other._radius2=np.array([(np.linalg.norm(other._half)+np.linalg.norm(b[4]))**2
                                for b in self._boxes])
        other.evidence=self.evidence.copy()
        other.reset()
        return other

    def update(self, q, *, pitch=0., roll=0.):
        """Consume x,y,z,yaw_rad,... and optional pitch/roll in radians."""
        if not self._boxes:
            return self.kmh
        # Only an empty broad phase can be reused. If the previous nearest
        # centre was D away, distance moved + rotated offset + max enclosing
        # radius < D/2 proves separation by the triangle inequality. Leave
        # the other half unused for numerical headroom. Test the actual XYZ
        # on every call, including explicit teleports and deck changes.
        if self._clear_from is not None:
            center, safe = self._clear_from
            if (math.dist(q[:3], center) < safe and math.isfinite(float(q[3]))
                    and math.isfinite(pitch) and math.isfinite(roll)):
                return self.kmh
            self._clear_from = None
        axes = _axes(float(q[3]),pitch,roll)
        position = np.asarray(q[:3],float)+self._offset @ axes
        if not np.isfinite(position).all():
            raise ValueError("Invalid MKZ pose")
        delta = self._centers-position
        distance2 = np.einsum("ij,ij->i",delta,delta)
        candidates = np.flatnonzero(distance2 <= self._radius2)
        if not candidates.size:
            self._inside.clear()
            safe = .5 * math.sqrt(float(distance2.min())) - self._margin
            if safe > 0. and math.isfinite(safe):
                self._clear_from = (tuple(position), safe)
            return self.kmh
        current = {i for i in candidates if _overlaps(delta[i],axes,self._half,*self._boxes[i][3:])}
        entered = current-self._inside
        self._inside = current
        if entered:
            if len({self._boxes[i][1] for i in entered}) > 1:
                self.evidence["conflicting_entries"] += 1
            # Stable anchor order when multiple components begin together.
            self.last_sign, self.kmh = self._boxes[max(entered)][:2]
            self.evidence["enter_count"] += len(entered)
        return self.kmh
