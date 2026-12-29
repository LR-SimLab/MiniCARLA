"""Offline CARLA static geometry for the pinned Bench2Drive 0.0.4 validation set.

Coordinates in CARLA metres, angles in radians. No RPC, renderer or carla import.
"""
from __future__ import annotations

from functools import cached_property, lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re
from threading import RLock
from weakref import WeakValueDictionary

import numpy as np

from .maps import MapCache, make_tiles, ROOT as MAPS

PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT / "data/b2d-map-assets"
XML = PROJECT / "logs/b2d-coverage/official-c10a3a91/bench2drive_0.0.4_val.xml"


def _read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
        return json.load(f)


def _check(meta):
    if meta["schema"] != 1 or hashlib.sha256(XML.read_bytes()).hexdigest() != meta["xml_sha256"]:
        raise ValueError("Regenerate assets using the pinned Bench2Drive XML")


def coverage():
    index = _read(ROOT / "index.json")
    _check(index)
    return index


class _Points:
    """Use the same XY disk and hard floor filter as MapCache for sparse layers."""
    nearby = MapCache.nearby

    def __init__(self, points, size):
        self.points, self.tile_size = points, size
        self._cells = {}
        if len(points):
            tiles, self.indices = make_tiles(points, size)
            self._cells = {tuple(k[:3]): slice(*k[3:]) for k in tiles}


class TownAssets:
    def __init__(self, town):
        if not re.fullmatch(r"Town[0-9]{2}(?:HD)?", town):
            raise ValueError("Invalid town")
        self.town = town
        self.path = ROOT / "towns" / town
        self.meta = _read(self.path / "meta.json")
        _check(self.meta)
        self.cache = MapCache(MAPS / town)
        if self.meta["town"] != town or self.cache.meta["xodr_sha256"] != self.meta["xodr_sha256"]:
            raise ValueError("Map and extracted layers have different XODRs")

    @cached_property
    def lanes(self):
        return {tuple(x["lane"]): x for x in _read(self.path / "lanes.json.gz")}

    @cached_property
    def nodes(self):
        return _read(self.path / "nodes.json.gz")

    @cached_property
    def controls(self):
        return _read(self.path / "controls.json.gz")

    @cached_property
    def light_ids(self):
        # One original OpenDRIVE list per town. Current phases remain per scene.
        result={str(r["id"]) for r in self.controls["lights"]}
        result.update(str(r["id"]) for r in self.cache.signals if r["kind"]=="1000001")
        return frozenset(result)

    @cached_property
    def speed_stations(self):
        stations={}
        for r in self.cache.signals:
            if str(r["kind"])=="274":
                stations.setdefault((str(r["id"]),int(r["road"])),[]).append(float(r["s"]))
        return {key:tuple(values) for key,values in stations.items()}

    @cached_property
    def effects(self):
        return _read(self.path / "effects.json.gz")

    def effect_box(self, row):
        """Derived world-space merged box, distinct from a measured actor trigger."""
        return self.effects.get(str(row.get("kind", "1000001")) + "/" + str(row["id"]))

    @cached_property
    def objects(self):
        return _read(self.path / "objects.json.gz")

    @cached_property
    def extra(self):
        with np.load(self.path / "extra.npz", allow_pickle=False) as data:
            return data["samples"]

    @cached_property
    def snapshot(self):
        if not self.meta["snapshot"]:
            return None
        path = PROJECT / "data/exports" / self.town
        world = _read(path / "world.json")
        if world["xodr_sha256"] != self.meta["xodr_sha256"]:
            raise ValueError("Snapshot from different XODR")
        with (path / "objects.jsonl").open(encoding="utf8") as f:
            labels = [json.loads(row) for row in f]
        return dict(labels=labels, boxes=np.load(path / "boxes.npy", mmap_mode="r", allow_pickle=False),
                    world=world)

    def strip(self, road, section, lane):
        """Return metadata and [x, y, z, yaw, width, pitch, road_s] in native sample order."""
        item = self.lanes[(road, section, lane)]
        if "cache_section" in item:
            lo, hi = self.cache.sections[item["cache_section"], 4:6]
            return item, np.column_stack((self.cache.points[lo:hi, [0, 1, 2, 3, 4, 8]],
                                          self.cache.attrs[lo:hi, 0]))
        return item, self.extra[slice(*item["sample_range"])]

    @cached_property
    def _parking_spatial(self):
        """Only Parking lane samples, never parking objects or driving lanes.

        make_tiles is a stable lexsort. Concatenating the strips in their native
        sample order preserves the old full-index order even for distance ties.
        Do not mutate extra, which also backs strip() and the general map query.
        """
        ranges = sorted(row["sample_range"] for row in self.lanes.values()
                        if row["kind"] == "Parking" and "sample_range" in row)
        samples = (np.concatenate([self.extra[lo:hi] for lo, hi in ranges])
                   if ranges else np.empty((0, 7), dtype=np.float32))
        samples.flags.writeable = False
        index = _Points(samples, self.cache.tile_size)
        if len(samples):
            index.indices.flags.writeable = False
        return index

    @cached_property
    def _spatial(self):
        size = self.cache.tile_size
        parts = sorted((row["sample_range"][1], key) for key, row in self.lanes.items()
                       if "sample_range" in row and row["sample_range"][1] > row["sample_range"][0])
        indices = dict(extra=_Points(self.extra, size),
                       ends=np.array([k for k, _ in parts]),
                       keys=np.array([v for _, v in parts], np.int32).reshape(-1, 3),
                       crosswalks=_Points(self.cache.crosswalks, size))
        for name, rows in dict(objects=self.objects, **self.controls).items():
            field = "xyz" if name == "objects" else "stop_xyz"
            indices[name] = _Points(np.array([v[field] for v in rows]).reshape(-1, 3), size)
        return indices

    def nearby(self, xyz, radius=32., z_tol=2.):
        """Sample centres within the disk, including same-height references on other lanes."""
        cache = self.cache
        ids = cache.nearby(xyz, radius, z_tol)
        spatial = self._spatial

        def lookup(layer):
            return spatial[layer].nearby(xyz, radius, z_tol)

        extra_ids = lookup("extra")
        objects = [self.objects[i] for i in lookup("objects")]
        return dict(indices=ids, points=cache.points[ids], attrs=cache.attrs[ids],
                    markings=cache.markings[ids], bounds=cache.bounds[ids],
                    lanes=cache.sections[np.searchsorted(cache.sections[:, 5], ids, side="right"), :4],
                    extra=self.extra[extra_ids],
                    extra_lanes=spatial["keys"][np.searchsorted(spatial["ends"], extra_ids, side="right")],
                    crosswalks=cache.crosswalks[lookup("crosswalks")], objects=objects,
                    parking=[v for v in objects if v["attrs"]["type"] == "parking"],
                    lights=[self.controls["lights"][i] for i in lookup("lights")],
                    signs=[self.controls["signs"][i] for i in lookup("signs")])


_active_towns = WeakValueDictionary()
_town_lock = RLock()


@lru_cache(maxsize=1)
def _hot_town(town):
    assets = _active_towns.get(town)
    if assets is None:
        _active_towns[town] = assets = TownAssets(town)
    return assets


def load_town_assets(town):
    """Reuse live town maps across routes and retain just one idle map."""
    with _town_lock:
        return _hot_town(town)


def _clear_towns():
    with _town_lock:
        _hot_town.cache_clear()
        _active_towns.clear()


load_town_assets.cache_clear = _clear_towns
load_town_assets.cache_info = _hot_town.cache_info


class RouteAssets:
    def __init__(self, route_id):
        self.id = rid = str(route_id)
        if not re.fullmatch("[0-9]+", rid):
            raise ValueError("Expected decimal Bench2Drive ID")
        path = ROOT / "routes" / rid
        attrs = _read(path.with_suffix(".json.gz"))
        self.summary, self.anchors = attrs["summary"], attrs["anchors"]
        self.town, self.scenario = self.summary["town"], self.summary["scenario"]
        self.trigger_xyz = self.anchors["trigger_point"]["requested_xyz"]
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            if (rid != self.summary["id"] or self.town != str(data["town"])
                    or self.summary["xodr_sha256"] != str(data["xodr_sha256"])
                    or self.map.meta["xodr_sha256"] != str(data["xodr_sha256"])
                    or self.map.meta["xml_sha256"] != str(data["xml_sha256"])):
                raise ValueError("Mismatched map and route versions")
            self.route = data["route"]
            self.command = data["command"]
            self.raw = data["raw"]
            self.raw_command = data["raw_command"]
            self.raw_lane = data["raw_lane"]
            self.raw_s = data["raw_s"]
            self.raw_sample = data["raw_sample"]
            self.source_index = data["source_index"]
            self.lanes = self.raw_lane[self.source_index]
            self.sample = self.raw_sample[self.source_index]
            if self.sample.min()<0 or self.sample.max()>=len(self.map.cache.points):
                raise ValueError("Route sample outside of the original lane table")

    @cached_property
    def map(self):
        return load_town_assets(self.town)

    def nearby(self, xyz, radius=32., z_tol=2.):
        return self.map.nearby(xyz, radius, z_tol)

    def environment(self):
        return dict(town=self.town, route=self.route, map_detail="lanes")

    @property
    def cooked_folder(self):
        """Path for load_scene, or None. Only a partial road corridor is certified here."""
        folder = ROOT / "cooked" / self.id
        if (folder.parent / (self.town + ".upgrading")).exists():
            raise RuntimeError(f"Physical assets are being updated for {self.town}")
        if not folder.exists():
            return None
        info = _read(folder / "manifest.json")["b2d"]
        if (info["id"] != self.id or info["town"] != self.town
                or info["route_sha256"] != hashlib.sha256(self.route.tobytes()).hexdigest()
                or info["xodr_sha256"] != self.summary["xodr_sha256"]
                or info["native_sha256"] != hashlib.sha256((folder / "ue_static.npz").read_bytes()).hexdigest()):
            raise ValueError("Wrong native route bundle")
        return folder


def load_route_assets(route_id):
    return RouteAssets(route_id)
