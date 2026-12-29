"""Build immutable CARLA-Lite maps offline via the official LibCarla Python binding."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from carla_lite.maps import FIELDS, ROOT, VERSION, make_tiles

UNITS = {"mph": 0.44704, "km/h": 1/3.6, "m/s": 1.}
TILE = [32., 32., 4.]


def speed(element):
    value = element.get("max")
    if value in (None, "no limit", "undefined"):
        return None
    return float(value) * UNITS[element.get("unit", "m/s")]


def profiles(data):
    roads, lanes, frictions = {}, {}, {}
    for _, road in ET.iterparse(io.BytesIO(data)):
        if road.tag != "road":
            continue
        rid = int(road.get("id"))
        roads[rid] = [(float(t.get("s")), speed(t.find("speed")))
                      for t in road.findall("type") if t.find("speed") is not None]
        for sid, sec in enumerate(road.findall("lanes/laneSection")):
            start = float(sec.get("s"))
            for lane in sec.findall("*/lane"):
                key = (rid, sid, int(lane.get("id")))
                if lane.find("speed") is not None:
                    lanes[key] = [(start+float(el.get("sOffset")), speed(el)) for el in lane.findall("speed")]
                if lane.find("material") is not None:
                    frictions[key] = [(start+float(el.get("sOffset")), float(el.get("friction")))
                                      for el in lane.findall("material") if el.get("friction")]
        road.clear()
    return roads, lanes, frictions


def lookup(profile, s):
    for offset, value in reversed(profile):
        if offset <= s:
            return value


def crosswalk_type(data):
    # CARLA 0.9.15 ObjectParser accepts only type="crosswalk". Preserve the input file.
    count = 0
    def fix(match):
        nonlocal count
        tag = match.group()
        if b'name="CContinentalCrosswalk"' in tag and b'type="-1"' in tag:
            count += 1
            return tag.replace(b'type="-1"', b'type="crosswalk"')
        return tag
    return re.sub(rb"<object\s[^>]*>", fix, data), count


def key(w):
    return w.road_id, w.section_id, w.lane_id


def radians(deg):
    return math.radians((deg + 180) % 360 - 180)


def mark(m):
    return (int(m.type), int(m.color), m.width) if m is not None else (-1, -1, 0.)


def build(path, root=ROOT, step=1., fallback=30/3.6):
    import carla
    if version("carla") != "0.9.15":
        raise RuntimeError("Use a dedicated offline environment with carla==0.9.15")
    if not (0.05 <= step <= 5. and math.isfinite(fallback) and fallback > 0):
        raise ValueError("Require step within [0.05,5] m and positive finite fallback speed")
    t = time.perf_counter()
    path, root = Path(path), Path(root)
    dest = root / path.stem
    if dest.exists():
        raise FileExistsError(f"{dest} already exists. Use a different --out directory")
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    print(path, "SHA256", sha, flush=True)
    roads, lanes, frictions = profiles(data)
    data, fixed = crosswalk_type(data)
    m = carla.Map(path.stem, data.decode("utf-8-sig"))
    del data
    samples = defaultdict(list)
    for point in m.generate_waypoints(step):
        samples[key(point)].append(point)
    links = set()
    for a, b in m.get_topology():
        if a.lane_type != carla.LaneType.Driving:
            continue
        samples[key(a)].append(a)
        if b.lane_type == carla.LaneType.Driving:
            samples[key(b)].append(b)
            if key(a) != key(b):
                links.add((key(a), key(b)))
    if not samples:
        raise ValueError("No driving lanes found")
    ids = {k: i for i, k in enumerate(sorted(samples))}
    edges = np.asarray(sorted((ids[a], ids[b]) for a,b in links), dtype="<i4").reshape(-1, 2)
    count = sum(map(len, samples.values()))
    points = np.empty((count, len(FIELDS)), "<f4")
    attrs = np.empty((count, 4), "<f4")
    markings = np.empty((count, 6), "<f4")
    sections = np.empty((len(ids), 6), "<i8")
    n = 0
    for k, i in ids.items():
        rid, sid, lid = k
        group = sorted(samples.pop(k), key=lambda w: w.s, reverse=lid > 0)
        start = n
        prev = None
        for w in group:
            s = w.s
            if prev is not None and abs(prev - s) < 1e-4:
                continue
            prev = s
            pose = w.transform
            p, r = pose.location, pose.rotation
            limit = lookup(lanes.get(k, ()), s)
            if limit is None:
                limit = lookup(roads[rid], s)
            mu = lookup(frictions.get(k, ()), s)
            lw, rw = w.get_left_lane(), w.get_right_lane()
            def width(adj):
                if adj is not None and adj.lane_id * lid > 0 and adj.lane_type == carla.LaneType.Driving:
                    return adj.lane_width
                return 0.
            points[n] = (p.x, p.y, p.z, radians(r.yaw), w.lane_width,
                         fallback if limit is None else limit, width(lw), width(rw), radians(r.pitch))
            attrs[n] = (s, int(w.lane_change), np.nan if mu is None else mu, limit is not None)
            markings[n] = (*mark(w.left_lane_marking), *mark(w.right_lane_marking))
            n += 1
        sections[i] = (*k, group[0].junction_id if group[0].is_junction else -1, start, n)
    points, attrs, markings = points[:n], attrs[:n], markings[:n]
    if not np.isfinite(points).all():
        raise ValueError("Non-finite LibCarla geometry")
    right = np.stack((-np.sin(points[:,3]), np.cos(points[:,3]), np.zeros(n, np.float32)), axis=1)
    offset = right * (points[:, 4:5]*0.5)
    bounds = np.stack((points[:, :3]-offset, points[:, :3]+offset), axis=1)
    tiles, indices = make_tiles(points, TILE)
    crosswalks = np.array([(p.x,p.y,p.z) for p in m.get_crosswalks()], "<f4").reshape(-1,3)
    signals = []
    for s in m.get_all_landmarks():
        p = s.transform.location
        signals.append((s.id, s.type, s.road_id, s.s, s.t, p.x, p.y, p.z, radians(s.transform.rotation.yaw),
                        s.is_dynamic, s.value, s.unit, json.dumps(list(s.get_lane_validities()))))
    signals = np.array(signals, dtype=[("id","U64"),("kind","U24"),("road","<u4"),("s","<f8"),
                       ("t","<f4"),("x","<f4"),("y","<f4"),("z","<f4"),("yaw","<f4"),
                       ("dynamic","?"),("value","<f4"),("unit","U16"),("validity","U256")])
    meta = dict(schema=VERSION, town=path.stem, xodr_sha256=sha, carla=version("carla"), fields=FIELDS,
                step=step, tile_size=TILE, fallback_mps=fallback, fallback_samples=int((attrs[:,3]==0).sum()),
                points=n, lane_sections=len(sections), edges=len(edges), crosswalk_relabels=fixed,
                crosswalk_vertices=len(crosswalks), signals=len(signals), tiles=len(tiles))
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp) / path.stem
        stage.mkdir()
        for name in ("points", "attrs", "sections", "edges", "markings", "bounds", "tiles", "indices",
                     "crosswalks", "signals"):
            np.save(stage / (name+".npy"), locals()[name], allow_pickle=False)
        (stage / "map.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        stage.rename(dest)
    print(json.dumps(meta), "elapsed_s", round(time.perf_counter()-t,3), flush=True)
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--step", type=float, default=1.)
    ap.add_argument("--out", type=Path, default=ROOT)
    ap.add_argument("--fallback-kmh", type=float, default=30.)
    args = ap.parse_args()
    for path in args.files:
        build(path, args.out, args.step, args.fallback_kmh/3.6)
