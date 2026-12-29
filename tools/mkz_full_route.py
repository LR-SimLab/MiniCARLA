"""Offline static route 2 expansion from the Win64 Town01 map and cooked assets."""
import json
import os
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from cooked_geometry import ASSETS, ROOT, describe, read_asset, sha
from cooked_town import Package, actor_mesh, body, i32, vector
sys.path.insert(0, str(ROOT/"python"))
from carla_lite.cooked import load_scene, digest
from carla_lite.maps import load_map

SOURCE = ROOT/"data/mkz-route2-corridor"
OUT = ROOT/"data/mkz-route2-full"
ROUTE_SHA = "b73fde31d53695f9ec8e287b1a7e2b494f7be1e9843282c4c4e7628a7c7a1359"
# Actor suffixes identify cooked level exports, not idealized placements.
ROAD = [3, 7, 39, *range(235,241), *range(276,279), *range(384,388),
        *range(478,484), *range(519,522), *range(627,631),
        *range(46,155,12), *range(53,162,12)]
WALK = [488,489,490,*range(145,157),*range(227,233),*range(443,451),
        *range(519,523),*range(547,551)]


def cross_body(asset):
    """TCross uses BodySetup_1. Verify unmirrored source vertices by export class."""
    p = Package(asset.with_suffix(".uasset"))
    j, = [i for i,e in p.exports.items() if p.name(e[0]) == "BodySetup"]
    props = p.properties(p.data(j))[0]
    if "CollisionTraceFlag" in props:
        trace = p.names[i32(props["CollisionTraceFlag"],0)]
        if trace != "CTF_UseComplexAsSimple":
            raise ValueError(trace)
        return p, trace, [], []
    agg = p.properties(props["AggGeom"])[0]
    if "BoxElems" in agg:
        raise ValueError("Unexpected additional TCross boxes")
    data = agg["ConvexElems"]
    name, kind, pos, end = p.tag(data,4)
    if name != "ConvexElems" or kind != "StructProperty":
        raise ValueError("Unexpected hull array")
    hulls = []
    for _ in range(i32(data,0)):
        element, pos = p.properties(data,pos)
        tr = p.properties(element["Transform"])[0]
        if (np.any(vector(tr,"Translation")) or np.any(vector(tr,"Scale3D",(1,1,1)) != 1)
                or struct.unpack("<4f",tr["Rotation"]) != (0,0,0,1)):
            raise ValueError("Nonidentity hull transform")
        v = element["VertexData"]
        _, _, first, last = p.tag(v,4)
        hulls.append(np.frombuffer(v[first:last],"<f4").reshape(i32(v,0),3))
    if pos != end:
        raise ValueError("Truncated convex array")
    return p, "not_serialized", [], hulls


def support(route, arrays):
    """Clip each metre segment against projected road triangles. Keep real gaps."""
    tris = arrays["vertices"][arrays["triangles"]].astype(float)
    # The final two native instances are the two complex-as-simple sidewalks.
    tris = tris[~np.isin(arrays["road_row"], arrays["cross_walk_rows"])]
    lo, hi = tris[:,:,:2].min(1), tris[:,:,:2].max(1)
    def cross(a,b):
        return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    result = {}
    for offset in (0., -.8, .8):
        xy = route[:,:2].astype(float) + offset*np.stack([-np.sin(route[:,3]),np.cos(route[:,3])],1)
        gaps = []
        uncovered = 0.
        for i,(start,finish) in enumerate(zip(xy[:-1],xy[1:])):
            lower, upper = np.minimum(start,finish), np.maximum(start,finish)
            select = ((hi[:,0]>=lower[0]) & (lo[:,0]<=upper[0]) &
                      (hi[:,1]>=lower[1]) & (lo[:,1]<=upper[1]))
            tri = tris[select,:,:2]
            edges = np.roll(tri,-1,axis=1)-tri
            sign = np.sign(cross(edges[:,0],edges[:,1]))[:,None]
            a = cross(edges,start-tri)*sign
            b = cross(edges,finish-start)*sign
            roots = np.divide(-a,b,out=np.zeros_like(a),where=b!=0)
            low = np.maximum(0.,np.where(b>0,roots,0.).max(axis=1))
            high = np.minimum(1.,np.where(b<0,roots,1.).min(axis=1))
            valid = (low<=high) & (sign[:,0]!=0) & ~np.any((b==0)&(a<0),axis=1)
            cursor = 0.
            for left,right in sorted(zip(low[valid],high[valid])) + [(1.,1.)]:
                if left > cursor+1.e-9:
                    length = float((left-cursor)*np.linalg.norm(finish-start))
                    gaps.append(dict(grid_s_m=float(i+cursor), length_m=length))
                    uncovered += length
                cursor = max(cursor,right)
        result[str(offset)] = dict(total_gap_m=uncovered, max_gap_m=max((x["length_m"] for x in gaps),default=0.),
                                   gaps=gaps)
    return result


def build(out):
    _, _, src = load_scene(SOURCE)
    meta = json.loads((SOURCE/"manifest.json").read_text())
    with np.load(SOURCE/"scene.npz",allow_pickle=False) as f:
        arrays = dict(f)
    with np.load(SOURCE/"ue_static.npz",allow_pickle=False) as f:
        native = dict(f)
    town = Package(ASSETS/"Maps/Town01.umap")
    index = ROOT/"data/exports/Town01/objects.jsonl"
    if town.hashes != meta["corridor"]["map_hashes"] or digest(index) != meta["corridor"]["objects_sha256"]:
        raise ValueError("Source map differs from the existing corridor")
    route = load_map("Town01").route(2)[20:]
    if sha(route.tobytes()) != ROUTE_SHA:
        raise ValueError("Route mismatch")
    objects = {r["name"]:r for r in map(json.loads,index.read_text(encoding="utf8").splitlines())}
    old_rows = {t["row"] for t in meta["mesh"]}
    old_q = len(arrays["query_triangles"])
    old_h = len(meta["hulls"])
    old_b = len(arrays["curb_boxes"])
    cache, hashes, parts, errors, complex_walks = {}, {}, [], [], []

    def streams(path):
        if path not in cache:
            package, trace, boxes, hulls = (cross_body if "_TCross_SideWalk" in path.name else body)(path)
            hashes[path.relative_to(ASSETS).as_posix()] = package.hashes
            raw = read_asset(path.with_suffix(".uexp"))
            mesh, = [r for r in raw if r["kind"]=="MESH"]
            shapes = []
            if trace=="CTF_UseComplexAsSimple":
                lo = mesh["offset"]
                data = path.with_suffix(".uexp").read_bytes()[lo:lo+mesh["length"]]
                if sha(data)!=mesh["sha256"]:
                    raise ValueError("Native stream mismatch")
                native[mesh["sha256"]] = np.frombuffer(data,np.uint8)
            elif trace=="not_serialized" and meta["physics"]["DefaultShapeComplexity"]=="CTF_UseSimpleAndComplex":
                for points in hulls:
                    hull, = [r for r in raw if r["kind"]=="CVXM" and
                             np.linalg.norm(points[:,None]-r["vertices"][None],axis=2).min(0).max()<.01]
                    shapes.append(hull)
                if not (boxes or shapes):
                    raise ValueError("Missing simple collision")
            else:
                raise ValueError(trace)
            cache[path] = trace, mesh, shapes, boxes
        return cache[path]

    def append(query, mesh, vertices, row):
        prefix = "query_" if query else ""
        v, t = prefix+"vertices", prefix+"triangles"
        start, face = len(arrays[v]), len(arrays[t])
        arrays[v] = np.vstack([arrays[v],vertices])
        arrays[t] = np.vstack([arrays[t],mesh["triangles"]+start])
        rows, source = ("query_row","query_source") if query else ("road_row","source_faces")
        arrays[rows] = np.concatenate([arrays[rows],np.full(len(mesh["triangles"]),row,np.int32)])
        arrays[source] = np.concatenate([arrays[source],mesh["source"]])
        if not query:
            arrays["material_indices"] = np.concatenate([arrays["material_indices"],mesh["material"]])
        return dict(vertices=[start,len(arrays[v])], faces=[face,len(arrays[t])],first_face=face,
                    triangles=len(mesh["triangles"]), min_m=vertices.min(0).tolist(),max_m=vertices.max(0).tolist())

    for category, numbers in (("Road",ROAD),("Sidewalk",WALK)):
        for n in numbers:
            actor = f"Road_{category}_Town01_{n}"
            obj = objects[actor+"_SM_0"]
            row = obj["row"]
            path, info, (m,yaw) = actor_mesh(town,actor)
            errors.append(float(np.abs(m[:3,3]-obj["pose"][:3]).max()))
            if (row in old_rows or errors[-1]>3.1e-5 or abs(np.sin(yaw-obj["pose"][4]))>1.e-5
                    or np.cos(yaw-obj["pose"][4])<=0 or obj["label"] != category+"s"):
                raise ValueError("Unexpected instance "+actor)
            old_rows.add(row)
            trace, mesh, hulls, boxes = streams(path)
            def world(r):
                return (r["vertices"]@m[:3,:3].T+m[:3,3]).astype(np.float32)
            vertices = world(mesh)
            key = dict(actor=actor,row=row,matrix=m.tolist(),collision_trace=trace,**info)
            descriptor = {k:mesh[k] for k in ("asset","offset","sha256")}
            if trace=="CTF_UseComplexAsSimple":
                if category=="Sidewalk":
                    complex_walks.append(row)
                meta["mesh"].append(dict(**key,**descriptor,**append(False,mesh,vertices,row)))
                continue
            if category!="Sidewalk":
                raise ValueError("Unexpected simple road")
            for idx,(pos,rot,ext) in enumerate(boxes):
                if abs(rot[0])+abs(rot[2])>1.e-5:
                    raise ValueError("Tilted box")
                box = [*(m@np.r_[pos,1])[:3],float(yaw+np.radians(rot[1])),*ext]
                arrays["curb_boxes"] = np.vstack([arrays["curb_boxes"],np.asarray(box,np.float32)])
                parent = {k:obj[k] for k in ("row","name","id","label")}
                meta["boxes"].append(dict(parent=parent,asset=mesh["asset"],element=idx,box=box))
            for hull in hulls:
                j = len(meta["hulls"])
                meta["hulls"].append(dict(**key,**describe(hull),semantic="sidewalk"))
                arrays[f"hull_{j}"] = world(hull)
                arrays[f"hull_faces_{j}"] = hull["triangles"]
            existing = np.flatnonzero(arrays["query_row"]==row)
            if len(existing):
                old = arrays["query_vertices"][arrays["query_triangles"][existing]]
                np.testing.assert_allclose(old, vertices[mesh["triangles"]], atol=3.1e-5,rtol=0)
            else:
                parts.append(dict(**key,**descriptor,**append(True,mesh,vertices,row)))

    if (len(ROAD),len(WALK),len(complex_walks),len(meta["hulls"])-old_h,len(arrays["curb_boxes"])-old_b) != (49,37,2,40,11):
        raise ValueError("Unexpected scene coverage")
    meta["suspension_queries"].append(dict(file="scene.npz",faces=len(arrays["query_triangles"])-old_q,
                                          instances=parts))
    coverage = support(route,dict(arrays,cross_walk_rows=complex_walks))
    print("Projected gaps",[(k,len(v["gaps"]),v["max_gap_m"],v["total_gap_m"]) for k,v in coverage.items()])
    meta["scope"] = "Town01 Route 2 static roadway, both lanes, incident bend and T-junctions"
    meta["full_route"] = dict(source_manifest_sha256=src["asset_manifest"], map_hashes=town.hashes,
        assets=hashes, route_sha256=ROUTE_SHA, max_location_error_m=max(errors),
        preserved_native_faces=src["counts"]["road_faces"], added_road_instances=len(ROAD),
        added_walk_instances=len(WALK), native_complex_sidewalk_rows=complex_walks,
        added_sidewalk_hulls=len(meta["hulls"])-old_h, added_curb_boxes=len(arrays["curb_boxes"])-old_b,
        projected_support=coverage, support_scope="XY projection of road triangles only. Nominal centreline and "
        "lateral offsets in metres. No claims about dynamic tyre support, lane changes or roadside collisions.",
        limitations="Local road and sidewalk assets only. No full-map props or new traffic records. "
        "Simple sidewalks retain the existing adapter's convex-face and box representation. "
        "The two CTF_UseComplexAsSimple sidewalks are native triangle streams. No fallback plane.")
    for name in ("vehicle.json","filters.json"):
        (out/name).write_bytes((SOURCE/name).read_bytes())
    np.savez_compressed(out/"scene.npz",**arrays)
    np.savez_compressed(out/"ue_static.npz",**native)
    meta["files"]["scene.npz"] = digest(out/"scene.npz")
    (out/"manifest.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf8")
    _, sdk, report = load_scene(out)
    for v,t in [(sdk["vertices"],sdk["triangles"]),sdk["query_mesh"]]:
        a,b,c = v[t].transpose(1,0,2)
        if not np.cross(b-a,c-a).any(axis=1).all():
            raise ValueError("Degenerate face")
    print(len(meta["mesh"]),report["counts"],digest(out/"ue_static.npz"),report["asset_manifest"])


if __name__=="__main__":
    import psutil
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity(proc.cpu_affinity()[-1:])
    if psutil.virtual_memory().available<6500*2**20:
        raise RuntimeError("Wait for free memory")
    if OUT.exists():
        raise FileExistsError(OUT)
    with TemporaryDirectory(dir=OUT.parent) as tmp:
        pack = Path(tmp)/"pack"
        pack.mkdir()
        build(pack)
        pack.rename(OUT)
