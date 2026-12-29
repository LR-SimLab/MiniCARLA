"""Immutable, mmap-ready CARLA route maps. Only prepare() reads original assets.

The JSON manifest is the commit point. Content-named NPY files never need
overwriting while another process holds a view of the preceding generation.
A cache is a data format, not a trusted signature or executable package.
"""
from functools import lru_cache
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import numpy as np

from . import decision_map as dm
from .b2d_map_assets import MAPS, PROJECT, ROOT
from .decision_signal_defaults import generated_status, merge_registry

_FORMAT = "mini-carla.route-map.1"
_LAYOUT = {"starts":("<i4", None, 8_000_001), "spans":("<i4",4,8_000_000),
           "lanes":("<f4",len(dm.LANE_FIELDS),4_000_000),
           "path":("<f4",len(dm.ROUTE_FIELDS),1_000_000)}
_CODE = ("python/carla_lite/decision_map.py","core/decision/atlas.hpp",
         "python/carla_lite/decision_signal_defaults.py",
         "python/carla_lite/decision_crosswalk_zones.py","python/carla_lite/decision_overlay_coverage.py",
         "python/carla_lite/decision_static.py","python/carla_lite/b2d_map_assets.py",
         "python/carla_lite/atlas.py","python/carla_lite/b2d_speed_limits.py")
_HEX = re.compile("[a-f0-9]{64}")


def _json(x):
    return json.dumps(x,allow_nan=False,sort_keys=True,separators=(",",":")).encode()


def _sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


@lru_cache(maxsize=4096)
def _source_hash(path,size,mtime,ctime):
    return _sha(path)


def _stamp(path):
    s = path.stat()
    return dict(bytes=s.st_size,sha256=_source_hash(path,s.st_size,s.st_mtime_ns,s.st_ctime_ns))


def _code():
    # A deployed wheel need not have the original C++ source alongside it.
    return {key:_stamp(PROJECT/key)["sha256"] for key in _CODE if (PROJECT/key).is_file()}


def _spec(route_id,margin,cell):
    rid = str(route_id)
    if not re.fullmatch("[0-9]{1,20}",rid):
        raise ValueError("Expected a decimal route ID")
    margin,cell = float(margin),float(cell)
    if not 0 < margin <= 512 or not .05 <= cell <= 1:
        raise ValueError("Invalid map margin or cell")
    return dict(id=rid,margin=margin,cell=cell)


def _child(root,name):
    path = root/name
    if path.resolve() != path:
        raise ValueError("Cache entry must not redirect to another path")
    return path


def _folder(cache_dir,spec):
    root = Path(cache_dir).resolve()
    return _child(_child(root,spec["id"]),hashlib.sha256(_json(spec)).hexdigest()[:16])


def _signal_coverage(town, digest, lights, document):
    """Audit distinct physical lights separately from junction annotations."""
    ids = {str(r["id"]) for r in lights}
    groups = {}
    if document and document["towns"]:
        if document["schema"] != "carla-lite.stock-lights.1":
            raise ValueError("Wrong signal registry schema")
        groups = merge_registry(town, digest, document["towns"].get(town)) or {}
        if groups and groups["xodr_sha256"] != digest:
            raise ValueError("Wrong signal registry XODR")
    order = {v for g in groups.get("groups",[]) for v in g}
    timing = set(groups.get("durations",{}))
    observed_order = set(groups.get("measured_order_ids", order))
    observed_times = set(groups.get("measured_duration_ids", timing))
    for ref in lights:
        if ref.get("source") == "world_snapshot":
            sid = str(ref["id"])
            if ref.get("group"):
                observed_order.add(sid)
            if ref.get("cycle_s"):
                observed_times.add(sid)
    static = ids.intersection(groups.get("junction_only", ()))
    actors = ids - static
    registration = groups.get("registration_source")
    preplaced = registration == "ue_preplaced"
    inferred_order = len((actors & order) - observed_order)
    inferred_times = len((actors & timing) - observed_times)
    return dict(light_ids=len(ids), junction_only=len(static), light_actors=len(actors),
                signal_registration=registration if ids else None,
                signal_status=generated_status(groups) if ids else None,
                measured_order=len(actors & observed_order), measured_durations=len(actors & observed_times),
                generated_order=0 if preplaced else inferred_order,
                generated_durations=0 if preplaced else inferred_times,
                preplaced_order=inferred_order if preplaced else 0,
                preplaced_durations=inferred_times if preplaced else 0,
                unknown_order=len(actors-order-observed_order), unknown_durations=len(actors-timing-observed_times))


def _sources(rid):
    with gzip.open(ROOT/"routes"/(rid+".json.gz"),"rt",encoding="utf8") as f:
        record = json.load(f)
    summary = record["summary"]
    town = summary["town"]
    if summary["id"] != rid or not re.fullmatch(r"Town[0-9]{2}(?:HD)?",town):
        raise ValueError("Wrong route in asset metadata")
    local = ROOT/"towns"/town
    files = [ROOT/"routes"/(rid+s) for s in (".npz",".json.gz")]
    files += [MAPS/town/(k+".npy") for k in
              ("points","sections","attrs","markings","indices","tiles","crosswalks")]
    files += [MAPS/town/"map.json"]
    files += [local/k for k in ("meta.json","extra.npz","controls.json.gz","lanes.json.gz","objects.json.gz")]
    base = ROOT/"cooked"/rid/"manifest.json"
    if base.is_file():
        files += [base,base.parent/"scene.npz",dm.decision_static._TAGGER]
    for layer in ("overlays",*dm.decision_static.SURFACE_LAYERS):
        overlay = ROOT/layer/(rid+".json")
        if not overlay.is_file():
            continue
        files.append(overlay)
        shapes = json.loads(overlay.read_bytes())["shapes"]
        keys = {s["sha256"] for s in shapes if s["sha256"] and
                (layer=="overlays" or dm.decision_static.surface_class(s))}
        for key in sorted(keys):
            if not _HEX.fullmatch(key):
                raise ValueError("Invalid asset digest")
            stream = ROOT/layer/"streams"/(key+".bin")
            if _stamp(stream)["sha256"] != key:
                raise ValueError("Wrong overlay stream")
            files.append(stream)
    registry = ROOT/"stock_signals.json"
    extra = [registry,ROOT/"signal_defaults.json",local/"tm_graph.meta.json",ROOT/"junction_handoff"/(rid+".json.gz")]
    if town in ("Town03", "Town05", "Town07"):
        extra.extend((ROOT/"preplaced_signals.json", ROOT/"large_map.json"))
    if town in ("Town01","Town02"):extra.append(ROOT/"crosswalk_zones.json")
    if town=="Town11":extra.extend([ROOT/"overlay_coverage.json",ROOT/"neighbor_gutters.json"])
    files.extend(p for p in extra if p.is_file())
    lights = record["anchors"]["lights"]
    registry_data = json.loads(registry.read_bytes()) if registry.is_file() else None
    return dict(town=town,scenario=summary["scenario"],xodr_sha256=summary["xodr_sha256"],
                **_signal_coverage(town, summary["xodr_sha256"], lights, registry_data),
                sign_refs=len(record["anchors"]["signs"]),
                tm_graph=(local/"tm_graph.npy").is_file(),
                landmarks=(local/"tm_graph.landmarks.npz").is_file(),
                files={path.relative_to(PROJECT).as_posix():_stamp(path) for path in files})


def _read(folder,spec):
    file = _child(folder,"manifest.json")
    if file.stat().st_size > 4*1024**2:
        raise ValueError("Oversized map manifest")
    envelope = json.loads(file.read_bytes())
    m = envelope["map"]
    if (hashlib.sha256(_json(m)).hexdigest()!=envelope["sha256"] or
            m["format"]!=_FORMAT or m["spec"]!=spec or
            m["fields"]!=[list(dm.BITS),list(dm.LANE_FIELDS),list(dm.ROUTE_FIELDS)]):
        raise ValueError("Map identity, layout or manifest checksum mismatch")
    return m


def metadata(route_id, *, margin=56., cell=.25, cache_dir):
    """Read cache metadata only. Use load() to check and map the arrays."""
    spec = _spec(route_id,margin,cell)
    return _read(_folder(cache_dir,spec),spec)


def _array(folder,name,row):
    dtype,width,limit = _LAYOUT[name]
    digest = row["sha256"]
    if not isinstance(digest,str) or not _HEX.fullmatch(digest):
        raise ValueError("Invalid binary digest")
    file = _child(folder,name+"-"+digest+".npy")
    size = file.stat().st_size
    if size != row["bytes"] or size > limit*(width or 1)*4+4096:
        raise ValueError("Unexpected map file size")
    with file.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest() != digest:
            raise ValueError("Corrupt map array "+name)
        f.seek(0)
        if np.lib.format.read_magic(f) != (1,0):
            raise ValueError("Unsupported NPY header")
        shape,fortran,dt = np.lib.format.read_array_header_1_0(f,max_header_size=4096)
        if (fortran or dt.str!=dtype or dt.fields or list(shape)!=row["shape"] or
                len(shape)!=(1 if width is None else 2) or
                (width is not None and shape[1]!=width) or not 0<=shape[0]<=limit or
                size != f.tell()+math.prod(shape)*4):
            raise ValueError("Invalid map array layout "+name)
        return np.memmap(f,dtype=dt,shape=shape,mode="r",offset=f.tell())


def _validate(view):
    """Check all native offsets and signed lane/navigation references before exposure."""
    w,h = view.size
    refs,spans,lanes,path = view.starts,view.spans,view.lanes,view.path
    if (not 0<w*h<=8_000_000 or min(w,h)<=0 or len(refs)!=w*h+1 or
            refs[0]!=0 or refs[-1]!=len(spans) or np.any(refs[1:]<refs[:-1]) or
            len(path)<2 or len(path)!=view.evidence["route_points"] or
            len(lanes)!=view.evidence["lanes"]):
        raise ValueError("Invalid cell offsets, lane or route counts")
    for k in range(0,len(spans),65536):
        rows = spans[k:k+65536]
        z,b,i = rows.view(np.float32)[:,:2],rows[:,2],rows[:,3]
        if (not np.isfinite(z).all() or (z[:,0]>z[:,1]).any() or
                (i < -len(path)).any() or (i>=len(lanes)).any() or
                (b<0).any() or (b >= (1<<len(dm.BITS))).any() or
                ((i>=0)!=((b & dm.BIT["road"])!=0)).any() or ((i<=-2)&(b!=0)).any()):
            raise ValueError("Invalid height, layer or lane/route reference")
    for array in (lanes,path):
        for start in range(0,len(array),65536):
            rows = array[start:start+65536]
            if not np.isfinite(rows).all() or (np.abs(rows)>1.e8).any() or (rows[:,4]<=0).any():
                raise ValueError("Invalid lane or route attributes")
    if path[0,12]!=0 or (path[1:,12]<path[:-1,12]).any():
        raise ValueError("Invalid route station order")


def _restore(folder,m):
    spec,town,info = m["spec"],m["sources"]["town"],m["evidence"]
    if (not re.fullmatch(r"Town[0-9]{2}(?:HD)?",town) or info["id"]!=spec["id"] or
            info["town"]!=town or info["xodr_sha256"]!=m["sources"]["xodr_sha256"] or
            set(m["arrays"])!=set(_LAYOUT) or len(m["origin"])!=2 or len(m["size"])!=2 or
            any(type(x) is not int or abs(x)>100_000_000 for x in m["origin"]+m["size"])):
        raise ValueError("Inconsistent map coordinates or metadata")
    if any(m["code"].get(p)!=h for p,h in _code().items()):
        raise ValueError("Stale map algorithm. Run prepare() to rebuild")
    arrays = {name:_array(folder,name,row) for name,row in m["arrays"].items()}
    result = dm.RouteMap(spec["id"],town,tuple(m["origin"]),tuple(m["size"]),
                         spec["cell"],evidence=info,**arrays)
    _validate(result)
    return result


def _save(folder,name,array):
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as tmp:
        temp = Path(tmp.name)
        np.save(tmp,np.ascontiguousarray(array),allow_pickle=False)
    try:
        digest = _sha(temp)
        dest = _child(folder,name+"-"+digest+".npy")
        if dest.exists():
            if _sha(dest)!=digest:
                raise ValueError("Unexpected existing map binary")
        else:
            temp.rename(dest)
        return dict(sha256=digest,bytes=dest.stat().st_size,shape=list(array.shape))
    finally:
        temp.unlink(missing_ok=True)


def prepare(route_id, *, margin=56., cell=.25, cache_dir):
    """Build or reuse a verified map. Explicit preparation rechecks source assets."""
    spec = _spec(route_id,margin,cell)
    folder = _folder(cache_dir,spec)
    manifest = _child(folder,"manifest.json")
    code,sources = _code(),_sources(spec["id"])
    if manifest.exists():
        old = _read(folder,spec)
        if old["code"]==code and old["sources"]==sources:
            return _restore(folder,old)
    view = dm.bake(spec["id"],margin=spec["margin"],cell=spec["cell"])
    if view.evidence["overlay_errors"]:
        raise ValueError("Refusing to cache partial geometry due to stream read errors")
    _validate(view)
    folder.mkdir(parents=True,exist_ok=True)
    arrays = {name:_save(folder,name,getattr(view,name)) for name in _LAYOUT}
    m = dict(format=_FORMAT,spec=spec,code=code,sources=sources,origin=list(view.origin),
             size=list(view.size),evidence=view.evidence,arrays=arrays,
             fields=[list(dm.BITS),list(dm.LANE_FIELDS),list(dm.ROUTE_FIELDS)])
    del view
    result = _restore(folder,m)
    envelope = _json(dict(map=m,sha256=hashlib.sha256(_json(m)).hexdigest()))
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write(envelope)
    try:
        temp.replace(manifest)
    finally:
        temp.unlink(missing_ok=True)
    return result


def load(route_id, *, margin=56., cell=.25, cache_dir=None):
    """Use immutable offline data on a hit, without importing the SDK or opening source maps."""
    spec = _spec(route_id,margin,cell)
    if cache_dir is None:
        return dm.bake(spec["id"],margin=spec["margin"],cell=spec["cell"])
    folder = _folder(cache_dir,spec)
    if _child(folder,"manifest.json").exists():
        return _restore(folder,_read(folder,spec))
    return prepare(spec["id"],margin=spec["margin"],cell=spec["cell"],cache_dir=cache_dir)
