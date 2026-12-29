"""Audit the first BackgroundActivity road batch in a capped offline map worker.

Entry point: b2d_sources_export.py --road-start-only. Never creates a client.
Only the route transform is elevated by RouteScenario. The CDP actor spawn
offset and BackgroundActivity vehicle vertical shift are not route geometry.
"""
import gzip
import hashlib
from importlib.metadata import version
import json
from math import degrees
import sys
from types import SimpleNamespace as NS

import b2d_map_assets as assets
import b2d_sources_export as sources


ROUTE = "682d4f33ffdead3e6693ed98670060520dc2edb719d3db6c28e161fdc64c37e5"
HELPER = "fc0ff93be9bc5743ee697d4bfdac91a5abef9cbed8346538603e5ea3d5019d7b"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


class _Query:
    """Delegate every query to LibCarla, retaining multiple-result and dead ends."""
    def __init__(self, point, trace, pack):
        self.point, self.trace, self.pack = point, trace, pack

    def __getattr__(self, name):
        return getattr(self.point, name)

    def _ask(self, method, distance):
        result = getattr(self.point, method)(distance)
        self.trace.append(dict(method=method, distance=distance, origin=self.pack(self.point),
                               results=[self.pack(w) for w in result]))
        return [_Query(w, self.trace, self.pack) for w in result]

    def next(self, distance):
        return self._ask("next", distance)

    def previous(self, distance):
        return self._ask("previous", distance)


class _Cached:
    """The integer metre lookup used by RoadWaypoint, for the same BA method."""
    def __init__(self, path, index, row=None):
        self.path, self.index = path, index
        self.row = path[index] if row is None else row
        self.road_id, self.lane_id, self.junction_id = self.row[6], self.row[7], self.row[10]
        self.is_junction = self.junction_id != -1

    def next(self, distance):
        i = self.index + round(distance)
        return [_Cached(self.path, i)] if 0 <= i < len(self.path) else []

    def previous(self, distance):
        return self.next(-distance)


def _probe(ba, points, pack):
    batches = []
    ba._road_dict.clear()
    ba._spawn_actors = lambda wps: batches.append([pack(w) for w in wps]) or []
    ba._initialise_road_behavior(points)
    if len(batches) != len(points):
        raise ValueError("BackgroundBehavior changed the lane batch protocol")
    return batches


def _cached(ba, graph, skip_junction):
    ego, refs = graph["sections"][0]
    points = [_Cached(graph["paths"][p], i, row) for row, p, i in refs]
    skipped = skip_junction and ba._is_junction(points[ego])
    return dict(ego=points[ego].row, lanes=[p.row for p in points], skipped=skipped,
                batches=[] if skipped else _probe(ba, points, lambda p: p.row))


def _direct(ns, ba, route, pack):
    ba._get_route_data(route)
    start = ba._route[0]
    lanes = ns["get_same_dir_lanes"](start)
    traces = [[] for _ in lanes]
    wrapped = [_Query(w, trace, pack) for w, trace in zip(lanes, traces)]
    return dict(ego=pack(start), lanes=[pack(w) for w in lanes],
                batches=_probe(ba, wrapped, pack), queries=traces)


def _topology(row):
    return ([p[6:8] for p in row["lanes"]],
            [[p[6:8] for p in batch] for batch in row["batches"]])


def _pin_initial(graph, direct, fake, lanes, pack):
    """Share no overridden slot with a later section. Use exact BA endpoints.

    A direct previous(15) can cross a junction even though the cached path
    terminates at the first junction metre. Recover every intervening point
    from the same original waypoint, without interpolating across that cut.
    """
    _, refs = graph["sections"][0]
    if len(refs) != len(direct["lanes"]):
        raise ValueError("Reprojected lane count changed unexpectedly")
    for ref, lane, queries, origin in zip(refs, direct["lanes"], direct["queries"], lanes, strict=True):
        row, old, anchor = ref
        if row != lane:
            raise ValueError("Reprojected lane changed unexpectedly")
        path = graph["paths"][old]
        legs = {"next": path[anchor+1:], "previous": path[:anchor][::-1]}
        cursors = {"next": 0, "previous": 0}
        origins = {"next": origin, "previous": origin}
        for query in queries:
            direction, distance = query["method"], query["distance"]
            if distance != round(distance):
                raise ValueError("Nonintegral initial road spacing")
            leg = legs[direction]
            i = cursors[direction]
            j = i + round(distance)
            results = query["results"]
            if len(results) != 1 or (results[0][-1] != -1 and results[0][-1] not in fake):
                if j <= len(leg) and (leg[j-1][-1] == -1 or leg[j-1][-1] in fake):
                    del leg[j-1:]  # branch ambiguity, no uniquely directed continuation
                continue
            ask = getattr(origins[direction], direction)
            segment = []
            for length in range(1, round(distance)+1):
                candidates = ask(float(length))
                if len(candidates) != 1:
                    raise ValueError(f"Ambiguous {direction}({length}) at {query['origin']}")
                segment.append(pack(candidates[0]))
            if segment[-1] != results[0]:
                raise ValueError("LibCarla initial query endpoint changed")
            origins[direction] = candidates[0]
            leg[i:j] = segment
            cursors[direction] = j
        path = legs["previous"][::-1] + [lane] + legs["next"]
        ref[2] = len(legs["previous"])
        ref[1] = len(graph["paths"])
        graph["paths"].append(path)
        graph["multi"].append(graph["multi"][old])


def _one(town, rid, road, digest, ns):
    import carla
    import numpy as np
    from agents.navigation.local_planner import RoadOption
    from b2d_behavior_export import wp
    filename = rid + ".json.gz"
    raw = (sources.OUT / filename).read_bytes()
    base = json.loads(gzip.decompress(raw))
    handoff = (assets.OUT / "junction_handoff" / filename).read_bytes()
    hand = json.loads(gzip.decompress(handoff))
    if (any(row["schema"] != 1 or row["digest"] != sources.DIGEST or row["route_id"] != rid
            for row in (base, hand)) or hand["base_sha256"] != _sha(raw)
            or hand["xodr_sha256"] != digest or hand["town"] != town):
        raise ValueError("Wrong input for " + rid)
    cache = assets.OUT / "routes" / (rid + ".npz")
    with np.load(cache, allow_pickle=False) as data:
        if (str(data["xodr_sha256"]) != digest or str(data["town"]) != town
                or str(data["xml_sha256"]) != assets.XML_DIGEST):
            raise ValueError("Different raw route " + rid)
        route = [(carla.Transform(carla.Location(*map(float, p[:3])),
                                  carla.Rotation(pitch=degrees(p[8]), yaw=degrees(p[3]))),
                  RoadOption(int(command))) for p, command in zip(data["raw"], data["raw_command"], strict=True)]
    if len(route) != len(base["road"]["sections"]):
        raise ValueError("Wrong route sample count " + rid)
    ba = ns["BackgroundBehavior"](None, route)
    ba._fake_junction_ids = base["fake"]
    before = _direct(ns, ba, route, wp)
    cached = _cached(ba, base["road"], True)
    route[0][0].location.z += sources.ego_lift()
    ba._fake_junction_ids = hand["fake"]
    after = _direct(ns, ba, route, wp)
    changed = before != after or cached["skipped"] or _topology(cached) != _topology(after)
    doc = dict(schema=1, route_id=rid, town=town, digest=sources.DIGEST, xodr_sha256=digest,
               xml_sha256=assets.XML_DIGEST, base_sha256=_sha(raw), handoff_sha256=_sha(handoff),
               route_sha256=_sha(cache.read_bytes()), route_scenario_sha256=ROUTE,
               scenario_helper_sha256=HELPER, lift_m=sources.ego_lift(), initialise_road=True,
               before=before, after=after, cached=cached, changed=changed)
    if changed:
        output = dict(fake=hand["fake"])
        rec = dict(nodes=[(NS(transform=t), cmd) for t, cmd in route])
        sources.road_paths(road, rec, output)
        graph = output["road"]
        _pin_initial(graph, after, hand["fake"], ns["get_same_dir_lanes"](ba._route[0]), wp)
        if _cached(ba, graph, False)["batches"] != after["batches"]:
            raise ValueError("Road cache cannot reproduce the original BA batches for " + rid)
        doc["road"] = graph
    return doc


def worker(town, ids=None):
    """Use the caller's one-town memory/CPU job. No CARLA server or GRP build."""
    if version("carla") != "0.9.15" or sys.version_info[:2] != (3, 10):
        raise RuntimeError("Use the project's capped .mapenv worker")
    rows = [row["id"] for row in sources.junction_plan(True) if row["town"] == town]
    if not rows:
        raise ValueError("Unknown town")
    if ids is not None:
        requested = set(map(str, ids))
        if not requested or not requested.issubset(rows):
            raise ValueError("Route not in this town")
        rows = [rid for rid in rows if rid in requested]
    assets.check_ram()
    scenario = assets.PROJECT / ".sources/Bench2Drive/leaderboard/leaderboard/scenarios/route_scenario.py"
    if _sha(scenario.read_bytes()) != ROUTE:
        raise ValueError("Unexpected RouteScenario source")
    meta = json.loads((assets.OUT / "towns" / town / "meta.json").read_bytes())
    xodr = (assets.XODR / (town + ".xodr")).read_bytes()
    digest = _sha(xodr)
    if (meta["town"] != town or meta["xml_sha256"] != assets.XML_DIGEST or meta["xodr_sha256"] != digest):
        raise ValueError("Unexpected Town XML or OpenDRIVE")
    import carla
    sys.path[:0] = [str(assets.PROJECT / "python"), str(assets.SRC)]
    ns = sources.original()
    road = carla.Map(town, xodr.decode("utf-8-sig"))
    del xodr
    ns["CarlaDataProvider"] = NS(get_map=lambda: road, get_world=lambda: None,
        get_traffic_manager_port=lambda: 0, get_random_seed=lambda: None,
        get_client=lambda: NS(get_trafficmanager=lambda port: NS(global_percentage_speed_difference=lambda x: None)))
    out = assets.OUT / "road_starts"
    out.mkdir(exist_ok=True)
    for rid in rows:
        assets.check_ram()
        doc = _one(town, rid, road, digest, ns)
        assets.check_ram()
        assets.save_json(out / (rid + ".json.gz"), doc)
        print(town, rid, "changed" if doc["changed"] else "unchanged",
              "batches", [len(batch) for batch in doc["after"]["batches"]], flush=True)
        del doc
