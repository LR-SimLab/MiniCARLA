"""Bounded offline extraction of actual Windows CARLA cooked road corridors."""
import csv
import gc
import json
import os
import shutil
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from b2d_traffic_anchors import check_ram
from mkz_full_route import ASSETS, ROOT, SOURCE, cross_body, support
from cooked_town import Package, actor_mesh, body
from cooked_geometry import describe, read_asset, sha
from carla_lite.cooked import load_scene, digest
from carla_lite.b2d_map_assets import coverage as coverage_index, load_route_assets, ROOT as OUTPUT
import numpy as np


class Town(Package):
    """Index level exports once. Keep the base reader's uniqueness check."""
    def named(self, text):
        if not hasattr(self, "unique"):
            self.unique = {}
            for k in self.exports:
                n = self.name(k)
                self.unique[n] = None if n in self.unique else k
        return self.unique.get(text) or super().named(text)


def corridor(route, records, boxes):
    """Coarse cull using measured per-instance bounding boxes in metres."""
    rows = [o["row"] for o in records if o["label"] in ("Roads", "Sidewalks", "Poles")]
    box = boxes[rows]
    dx, dy = (route[:, :2, None] - box[:, :2].T[None]).transpose(1, 0, 2)
    c, s = np.cos(box[:, 7]), np.sin(box[:, 7])
    x = np.maximum(0., abs(dx*c+dy*s)-box[:, 3])
    y = np.maximum(0., abs(dy*c-dx*s)-box[:, 4])
    selected = ((x*x+y*y).min(axis=0) <= 64.) & (box[:,2]-box[:,5] <= 2.25) & (box[:,2]+box[:,5] >= -.5)
    for idx in np.flatnonzero(selected):
        row = records[rows[idx]]
        if row["row"] != rows[idx]:
            raise ValueError("Town01 world export has shifted row IDs")
        yield row


def corridor_levels(town, town_id, routes):
    """Prefilter by original MESH vertex AABB; selected streams use the SDK reader."""
    import struct
    from collections import Counter
    from cooked_town import i32
    selected = {rid: [] for rid in routes}
    rejected, found = [], Counter()
    paths = set()
    for j, e in town.exports.items():
        actor = town.name(j)
        marking = actor.startswith("Road_Marking_")
        if not marking and not actor.startswith(("Road_Road_", "Road_Sidewalk_", "Road_SideWalk_", "Road_Gutter_", "Road_Curb_", "SM_Road_SideWalk_", "SM_RoadTown")):
            continue
        if town.name(e[0]) != "StaticMeshActor":
            continue
        try:
            props = town.properties(town.data(j))[0]
            root = i32(props["RootComponent"],0)
            attrs = town.properties(town.data(root))[0]
            asset = town.asset(i32(attrs["StaticMesh"],0))
            path = asset.with_suffix(".uexp")
            raw = source_bytes(ADDITIONAL/path.relative_to(ASSETS)) if isinstance(town,Extra) else path.read_bytes()
            offset = raw.find(b"NXS\x01MESH")
            if offset < 0 or raw.find(b"NXS\x01MESH",offset+1) >= 0 or struct.unpack_from("<I", raw, offset+8)[0]!=14:
                raise ValueError("Missing or unsupported native mesh")
            n = struct.unpack_from("<I",raw,offset+20)[0]
            v = np.frombuffer(raw,dtype="<f4",count=n*3,offset=offset+28).reshape(-1,3)
            if not n or not np.isfinite(v).all():
                raise ValueError("Invalid vertices")
            p,info,(matrix,yaw) = actor_mesh(town,actor)
            if p != asset:
                raise ValueError("Asset mismatch")
            world = v @ matrix[:3,:3].T + matrix[:3,3]
            lo, hi = world.min(0), world.max(0)
            # These actors carry cut-out road polygons in Town04/05/10HD.
            # Ignore decorative planes and query-only rendering geometry.
            if marking:
                if isinstance(town,Extra):
                    package=Extra(ADDITIONAL/asset.with_suffix(".uasset").relative_to(ASSETS))
                    idx,=[i for i,e in package.exports.items() if package.name(e[0])=="BodySetup"]
                    props=package.properties(package.data(idx))[0]
                    trace=package.names[i32(props["CollisionTraceFlag"],0)] if "CollisionTraceFlag" in props else "default"
                else:
                    trace=body(asset)[1]
                if trace!="CTF_UseComplexAsSimple" and not (town_id=="Town06" and trace=="default"):
                    raise ValueError("No complex-as-simple marking collision")
            label = "Roads" if marking or actor.startswith(("Road_Road_","SM_RoadTown")) else "Sidewalks"
            found[label] += 1
            paths.add(str(p))
            for rid, a in routes.items():
                delta = np.maximum(0., np.maximum(lo-a.route[:,:3], a.route[:,:3]-hi))
                if np.any((np.square(delta[:,:2]).sum(1)<=64.) & (delta[:,2]<=3.)):
                    selected[rid].append(dict(row=j,name=actor,label=label,pose=[*matrix[:3,3],0.,yaw,0.]))
        except (ValueError,KeyError,FileNotFoundError,struct.error) as e:
            rejected.append(dict(actor=actor,error=str(e)))
    for rows in selected.values():
        # Append the missing triangles without changing existing face IDs.
        rows.sort(key=lambda r:r["name"].startswith("Road_Marking_"))
    return selected, rejected, dict(counts=dict(found), assets=len(paths))


def extract(rid, folder, level=None, ground=None):
    check_ram()
    a = load_route_assets(rid)
    route = a.route
    town = level if level is not None else Town(ASSETS/"Maps/Town01.umap")
    if town.path.stem != a.town:
        raise ValueError("Unexpected town")
    src = json.loads((SOURCE/"manifest.json").read_text())
    objs = ROOT/"data/exports/Town01/objects.jsonl"
    boxes = objs.with_name("boxes.npy")
    if ((level is None and (town.hashes != src["corridor"]["map_hashes"] or digest(objs) != src["corridor"]["objects_sha256"]))
            or digest(SOURCE/"scene.npz") != src["files"]["scene.npz"]):
        raise ValueError("Town01 or MKZ source mismatch")
    vehicle_keys = ("format", "map", "vehicle_source_hash", "engine_ini", "physics", "wheel", "chassis",
                    "mirror", "body", "files", "spawn", "calibration", "diagnostic_sha256")
    meta = {k: src[k] for k in vehicle_keys}
    meta.update(scope="Town01 physical road and sidewalk corridor, selected lamp hulls, no fallback plane",
                mesh=[], boxes=[], hulls=[], suspension_queries=[])
    if level is None:
        records = list(map(json.loads, objs.read_text(encoding="utf8").splitlines()))
        ground = list(corridor(route, records, np.load(boxes, allow_pickle=False)))
    else:
        meta.update(map=town.hashes, scope=a.town+" cooked road and sidewalk actor subset")
    arrays = {}
    with np.load(SOURCE/"scene.npz", allow_pickle=False) as data:
        for k in data.files:
            if k.startswith(("wheel_", "chassis_")) or k == "com_nudge_m":
                arrays[k] = data[k]
            elif not k.startswith("hull_") and k != "bounds":
                arrays[k] = data[k][:0]
    arrays["bounds"] = np.r_[route[:, :2].min(0)-8., route[:, :2].max(0)+8.]
    with np.load(SOURCE/"ue_static.npz", allow_pickle=False) as data:
        native = {"static_cm": data["static_cm"]}
    query, excluded, complex_walks, errors = [], [], [], []
    assets, streams = {}, {}

    def stream(asset):
        if asset in streams:
            return streams[asset]
        if isinstance(level,Extra):
            default_query=a.town=="Town06" and asset.name.startswith("Michigan_Left_MarkingNode")
            mesh,data,hashes=read_additional_mesh(ADDITIONAL/asset.relative_to(ASSETS),default_query)
            assets[mesh["asset"]]=hashes
            if default_query:
                if meta["physics"]["DefaultShapeComplexity"]!="CTF_UseSimpleAndComplex":
                    raise ValueError("Unexpected default complexity")
                streams[asset]="CTF_UseSimpleAndComplex",mesh,[],[]
                return streams[asset]
            native[mesh["sha256"]]=np.frombuffer(data,np.uint8)
            streams[asset]="CTF_UseComplexAsSimple",mesh,[],[]
            return streams[asset]
        reader = cross_body if ("_TCross_SideWalk" in asset.name or "Town10HD_Road_Curb" in asset.name) else body
        pkg, trace, boxes, hulls = reader(asset)
        assets[asset.relative_to(ASSETS).as_posix()] = pkg.hashes
        file = asset.with_suffix(".uexp")
        raw = read_asset(file)
        mesh, = [r for r in raw if r["kind"] == "MESH"]
        if trace == "CTF_UseComplexAsSimple":
            start = mesh["offset"]
            data = file.read_bytes()[start:start+mesh["length"]]
            if sha(data) != mesh["sha256"] or not data.startswith(b"NXS\x01MESH"):
                raise ValueError("Invalid native stream")
            native[mesh["sha256"]] = np.frombuffer(data, np.uint8)
            solids = []
        elif trace == "not_serialized" and meta["physics"]["DefaultShapeComplexity"] == "CTF_UseSimpleAndComplex":
            # cooked_town.build uses the first, unmirrored CVXM group.
            solids = [r for r in raw if r["kind"] == "CVXM"][:len(hulls)]
            if len(solids) != len(hulls) or not (boxes or solids):
                raise ValueError(f"Missing simple collision {asset}")
            for cvx, hull in zip(solids, hulls):
                if np.linalg.norm(hull[:,None]-cvx["vertices"][None], axis=2).min(0).max() > .01:
                    raise ValueError(f"Convex group mismatch {asset}")
        else:
            raise ValueError(f"Unsupported trace flag {asset}")
        streams[asset] = trace, mesh, solids, boxes
        return streams[asset]

    def append(query_only, mesh, verts, row):
        prefix = "query_" if query_only else ""
        v, t = prefix+"vertices", prefix+"triangles"
        start, face = len(arrays[v]), len(arrays[t])
        arrays[v] = np.vstack((arrays[v], verts))
        arrays[t] = np.vstack((arrays[t], mesh["triangles"]+start))
        rows, source = ("query_row", "query_source") if query_only else ("road_row", "source_faces")
        arrays[rows] = np.r_[arrays[rows], np.full(len(mesh["triangles"]), row, np.int32)]
        arrays[source] = np.r_[arrays[source], mesh["source"]]
        if not query_only:
            arrays["material_indices"] = np.r_[arrays["material_indices"], mesh["material"]]
        return dict(first_face=face, triangles=len(mesh["triangles"]), vertices=[start, len(arrays[v])],
                    faces=[face, len(arrays[t])], min_m=verts.min(0).tolist(), max_m=verts.max(0).tolist())

    for obj in ground:
        check_ram()
        actor = obj["name"].rsplit("_SM_", 1)[0]
        if actor.startswith(("ManholeCover", "TrafficLight")):
            excluded.append(obj["name"])
            continue
        path, info, (matrix, yaw) = actor_mesh(town, actor)
        if level is not None and path.name=="SM_RoadTown03_0675":
            # No serialized simple collision under CTF_UseSimpleAndComplex.
            excluded.append(actor)
            continue
        errors.append(float(np.max(abs(matrix[:3,3]-obj["pose"][:3]))))
        if errors[-1] > 3.1e-5 or np.cos(yaw-obj["pose"][4]) < .999999999:
            raise ValueError(f"Transform mismatch {actor}")
        trace, mesh, hulls, shapes = stream(path)
        row = obj["row"]
        key = dict(actor=actor, row=row, matrix=matrix.tolist(), collision_trace=trace, **info)
        desc = {k: mesh[k] for k in ("asset", "sha256", "offset")}
        def world(geom):
            return (geom["vertices"] @ matrix[:3,:3].T + matrix[:3,3]).astype(np.float32)
        vertices = world(mesh)
        if trace=="CTF_UseSimpleAndComplex" and actor.startswith("Road_Marking_"):
            query.append(dict(**key,**desc,**append(True,mesh,vertices,row)))
            continue
        if trace == "CTF_UseComplexAsSimple":
            if obj["label"] == "Sidewalks":
                complex_walks.append(row)
            elif obj["label"] != "Roads":
                raise ValueError("Unexpected native obstacle")
            meta["mesh"].append(dict(**key, **desc, **append(False, mesh, vertices, row)))
            continue
        if obj["label"] not in ("Poles", "Sidewalks"):
            raise ValueError("Simple road not supported")
        for j, (pos, rot, extent) in enumerate(shapes):
            if abs(rot[0])+abs(rot[2]) > 1.e-5 or obj["label"] != "Sidewalks":
                raise ValueError("Unexpected box geometry")
            box = [*(matrix@np.r_[pos,1])[:3], float(yaw+np.radians(rot[1])), *extent]
            arrays["curb_boxes"] = np.vstack((arrays["curb_boxes"], np.asarray(box, np.float32)))
            meta["boxes"].append(dict(parent=obj, element=j, asset=mesh["asset"], box=box))
        for hull in hulls:
            idx = len(meta["hulls"])
            kind = "pole" if obj["label"] == "Poles" else "sidewalk"
            meta["hulls"].append(dict(**key, **describe(hull), semantic=kind))
            arrays[f"hull_{idx}"] = world(hull)
            arrays[f"hull_faces_{idx}"] = hull["triangles"]
        query.append(dict(**key, **desc, **append(True, mesh, vertices, row)))
    meta["suspension_queries"].append(dict(file="scene.npz", faces=len(arrays["query_triangles"]), instances=query))
    coverage = support(route, dict(arrays, cross_walk_rows=complex_walks))
    start = dict(id=str(rid), town=a.town, xyz=route[0,:3].tolist(), yaw=float(route[0,3]),
                 pitch=float(route[0,8]), spawn=meta["spawn"], route_sha256=sha(route.tobytes()))
    meta["b2d"] = dict(**start, xodr_sha256=a.map.meta["xodr_sha256"], assets=assets, map_hashes=town.hashes,
                      objects_sha256=digest(objs), boxes_sha256=digest(boxes), excluded=excluded,
                      support_xy=coverage, native_complex_sidewalk_rows=complex_walks,
                      max_location_error_m=max(errors), source_manifest=digest(SOURCE/"manifest.json"),
                      limits="8 m XY distance to sample points, z in [-0.5,2.25]. Only Roads, Sidewalks and "
                             "street lamp pole roots. No traffic light poles, manholes, foliage or buildings. "
                             "Support is XY projection only; not a driving or tyre-contact test.")
    if level is not None:
        detail=meta["b2d"]
        if a.town=="Town06" and query:
            # Static wheel raycasts see the query layer. Rigid bodies still
            # use only the complex-as-simple roads, with no infill.
            detail["rigid_support_xy"]=coverage
            detail["support_xy"]=support(route,dict(
                vertices=np.vstack((arrays["vertices"],arrays["query_vertices"])),
                triangles=np.vstack((arrays["triangles"],arrays["query_triangles"]+len(arrays["vertices"]))),
                road_row=np.r_[arrays["road_row"],arrays["query_row"]],cross_walk_rows=complex_walks))
        for key in ("objects_sha256", "boxes_sha256", "max_location_error_m"):
            detail.pop(key)
        detail.update(scope="native_corridor", limits="Road, complex-as-simple marking, curb and sidewalk StaticMeshActor candidates "
                      "from level and native vertex bounds, xy 8 m, z 3 m. No props, traffic, poles or "
                      "actor snapshot. Rows identify actor exports. Gaps are XY projections only.")
    for file in ("vehicle.json", "filters.json"):
        (folder/file).write_bytes((SOURCE/file).read_bytes())
    np.savez_compressed(folder/"scene.npz", **arrays)
    np.savez_compressed(folder/"ue_static.npz", **native)
    meta["files"]["scene.npz"] = digest(folder/"scene.npz")
    meta["b2d"]["native_sha256"] = digest(folder/"ue_static.npz")
    for name, data in (("manifest", meta), ("start", start)):
        (folder/(name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    _, sdk, report = load_scene(folder)
    for v, t in [(sdk["vertices"], sdk["triangles"]), (arrays["query_vertices"],arrays["query_triangles"])]:
        x, y, z = v[t].transpose(1,0,2)
        if not np.cross(y-x,z-x).any(axis=1).all():
            raise ValueError("Degenerate face")
    print(rid, start, report["counts"], "native", len(meta["mesh"]), "excluded", excluded,
          "gaps", {k: (x["total_gap_m"], x["max_gap_m"]) for k,x in meta["b2d"]["support_xy"].items()}, flush=True)


def inventory(target):
    rows = []
    cache = {}
    for record in coverage_index()["routes"]:
        folder = target/record["id"]
        if not folder.is_dir():
            continue
        a = load_route_assets(folder.name)
        meta = json.loads((folder/"manifest.json").read_text())
        params = meta["b2d"]
        key = tuple((folder/n).stat().st_ino for n in ("scene.npz","ue_static.npz"))
        if key not in cache:
            if a.cooked_folder != folder:
                raise ValueError("Cooked corridor and route mismatch")
            cache[key] = load_scene(folder)[2]["counts"]
        if params["route_sha256"]!=sha(a.route.tobytes()) or params["xodr_sha256"]!=a.summary["xodr_sha256"]:
            raise ValueError("Stale route registration")
        tiled = "tile" in meta["mesh"][0]
        rows.append(dict(id=folder.name, town=a.town, scenario=a.scenario, scope="road_tiles" if tiled else "partial_corridor_8m",
                         native_instances=len(meta["mesh"]), **cache[key],
                         sidewalk_hulls=sum(s["semantic"]=="sidewalk" for s in meta["hulls"]),
                         native_curb_or_sidewalk=sum(any(s in x["actor"].lower() for s in ("sidewalk","curb","pathwalk","gutter")) for x in meta["mesh"]),
                         native_markings=sum("marking" in x["actor"].lower() for x in meta["mesh"]),
                         query_markings=sum("marking" in x.get("actor","").lower() for query in meta["suspension_queries"] for x in query["instances"]),
                         center_gap_m=params["support_xy"]["0.0"]["total_gap_m"],
                         max_xy_gap_m=max(v["max_gap_m"] for v in params["support_xy"].values()),
                         max_rigid_xy_gap_m=max(v["max_gap_m"] for v in params.get("rigid_support_xy",params["support_xy"]).values()),
                         excluded="|".join(params["excluded"]), manifest_sha256=digest(folder/"manifest.json")))
    path = ROOT/"docs/b2d_semantics/map_assets_cooked.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


ADDITIONAL = OUTPUT/"levels/additional"


def disk_bytes():
    unique = {}
    for folder,_,names in os.walk(OUTPUT):
        for name in names:
            try:
                st = os.stat(os.path.join(folder,name))
            except FileNotFoundError:  # A sibling stage atomically committed its directory.
                continue
            unique[(st.st_dev,st.st_ino)] = st.st_size
    return sum(unique.values())


def archived(path):
    return path.with_suffix(path.suffix+".deflate")


def source_bytes(path):
    if path.is_file():
        return path.read_bytes()
    return zlib.decompress(archived(path).read_bytes(),-15)


def tile_routes(town):
    from cooked_town import vector
    from collections import defaultdict
    folder = ADDITIONAL/"Maps"/town
    manager = Extra(folder/(town+".umap"))
    origin = np.zeros(3)
    side = 2000.
    if town != "Town15":
        cfg = manager.properties(manager.data(manager.named("LargeMapManager_0")))[0]
        origin = vector(cfg,"Tile0Offset")*.01
        if "TileSide" in cfg:
            import struct
            side = struct.unpack("<f",cfg["TileSide"])[0]*.01
    groups = defaultdict(list)
    for r in coverage_index()["routes"]:
        if r["town"]!=town:
            continue
        a = load_route_assets(r["id"])
        keys=set()
        if town!="Town15":
            # ALargeMapManager::GetTileLocation, including tiles within 8 m.
            for dx in (-8,8):
                for dy in (-8,8):
                    ij=np.floor((a.route[:,:2]-origin[:2]+[dx,dy])*[1,-1]/side+.5).astype(int)
                    keys.update(map(tuple,ij))
        groups[tuple(sorted(keys))].append(a)
    return groups,origin,side,manager.hashes


def fetch_roads(town, types=("Road",)):
    import re
    groups,_,_,_ = tile_routes(town)
    want=[]
    for keys in groups:
        for i,j in keys:
            prefix=f"{town}_Tile_{i}_{j}"
            want.append(fr"Maps/{town}/{prefix}\.(uexp|umap)")
            for kind in types:
                part={"Road":"Road","Marking":"RoadLine"}.get(kind,"SideWalk")
                want.append(fr"Static/{part}/{town}/{prefix}_Roads_{kind}[^/]*\.(uexp|uasset)")
    if town=="Town15":
        for kind in types:
            part={"Road":"Road","Marking":"RoadLine"}.get(kind,"SideWalk")
            want.append(fr"Static/{part}/CampusUAB_Roads_{kind}Node\.(uexp|uasset)" if kind in ("Road","Marking")
                        else fr"Static/{part}/{town}/CampusUAB_Roads_{kind}Node\.(uexp|uasset)")
    extra_entries(want)

class Extra(Town):
    """AdditionalMaps serializes variable custom-version and package-name tables."""
    def __init__(self,path):
        import struct
        from cooked_town import i32
        h = source_bytes(path)
        self.path = path
        self.d = source_bytes(path.with_suffix(".uexp"))
        self.hsize = len(h)
        n = i32(h,20)*20
        if h[:4]!=b"\xc1\x83*\x9e" or i32(h,n+24)!=len(h):
            raise ValueError("Unexpected additional package")
        base = n+36+i32(h,n+28)
        p = i32(h,base+4)
        self.names=[]
        for _ in range(i32(h,base)):
            size=i32(h,p)
            p+=4
            if size<=0:
                raise ValueError("Expected narrow names")
            self.names.append(h[p:p+size-1].decode())
            p+=size+4
        first=i32(h,base+20)
        if p!=i32(h,base+28) or i32(h,base+32)-first!=104*i32(h,base+16):
            raise ValueError("Unexpected name/export table")
        self.imports={-j-1:struct.unpack_from("<7i",h,p+j*28) for j in range(i32(h,base+24))}
        self.exports={j+1:struct.unpack_from("<7iqq",h,first+j*104) for j in range(i32(h,base+16))}
        self.hashes={path.name:sha(h),path.with_suffix(".uexp").name:sha(self.d)}


def extra_entries(patterns, *, max_download_bytes=None):
    """Only exact additional-map members. Store outside server to keep install unchanged."""
    import gzip, re, struct, urllib.request
    from fetch_maps import BASE
    url = BASE+"AdditionalMaps_0.9.15.zip"
    directory = OUTPUT/"levels"
    root = directory/"additional"
    prefix = "CarlaUE4/Content/Carla/"
    rows = json.load(gzip.open(directory/"additional_ranges.json.gz","rt"))
    paths = []
    groups = []
    for i, row in enumerate(rows):
        name, begin, compressed, length, method, crc = row
        if not name.startswith(prefix) or not any(re.fullmatch(p,name[len(prefix):]) for p in patterns):
            continue
        if not name.endswith((".uasset",".umap",".uexp")) or ".." in name or "\\" in name or ":" in name:
            raise ValueError("Unexpected additional file "+name)
        rel = name[len(prefix):]
        dest = root/rel
        if (ASSETS/rel).exists():
            dest = ASSETS/rel
        paths.append(dest)
        if dest.is_file() or archived(dest).is_file():
            if zlib.crc32(source_bytes(dest)) != crc:
                raise ValueError("Existing CRC mismatch "+name)
            continue
        end = rows[i+1][1]
        if not groups or groups[-1][1] != begin or end-groups[-1][0] > 16_000_000:
            groups.append([begin,end,[]])
        groups[-1][1] = end
        groups[-1][2].append((row,dest))
    need = sum(r[2] for _,_,items in groups for r,_ in items)
    used = disk_bytes()
    print("Additional",len(paths),"entries",len(groups),"ranges",sum(e-s for s,e,_ in groups),"compressed",need,"output",used,"existing",flush=True)
    if max_download_bytes is None and used+need > 1_900_000_000:
        raise OSError("Additional map budget")
    if max_download_bytes is not None and not 0 <= need <= max_download_bytes:
        raise OSError("Requested ZIP members exceed this export's download limit")
    for start,end,items in groups:
        check_ram()
        if shutil.disk_usage(directory).free < 10*2**30 + need:
            raise OSError("Disk reserve")
        req = urllib.request.Request(url,headers={"Range":f"bytes={start}-{end-1}"})
        with urllib.request.urlopen(req,timeout=120) as response:
            if response.status != 206 or response.headers.get("Content-Range","") != f"bytes {start}-{end-1}/7211521479":
                raise ValueError("Wrong ZIP range")
            payload = response.read(end-start)
        if len(payload)!=end-start:
            raise OSError("Truncated ZIP range")
        for (name,offset,size,length,kind,crc),target in items:
            pos = offset-start
            n,extra = struct.unpack_from("<HH",payload,pos+26)
            if payload[pos:pos+4]!=b"PK\x03\x04" or payload[pos+30:pos+30+n].decode()!=name:
                raise ValueError("Invalid ZIP local header")
            first = pos+30+n+extra
            raw = payload[first:first+size]
            if kind==8:
                raw = zlib.decompress(raw,-15)
            if len(raw)!=length or zlib.crc32(raw)!=crc:
                raise ValueError("Bad member CRC "+name)
            target.parent.mkdir(exist_ok=True,parents=True)
            if kind==8:
                archived(target).write_bytes(payload[first:first+size])
            else:
                target.write_bytes(raw)
            del raw
        with (directory/"ranges.jsonl").open("a") as f:
            print(json.dumps(dict(url=url,start=start,size=end-start,first=items[0][0][0],count=len(items))),file=f)
        print("CRC OK",items[0][0][0],len(items),flush=True)
    return paths


def read_additional_mesh(base,default_query=False):
    """Feed the exact additional-map export to the prebuilt local SDK reader."""
    from cooked_town import i32
    import cooked_geometry
    package=Extra(base.with_suffix(".uasset"))
    j,=[i for i,e in package.exports.items() if package.name(e[0])=="BodySetup"]
    props=package.properties(package.data(j))[0]
    if default_query:
        instance=package.properties(props["DefaultInstance"])[0]
        if ("CollisionTraceFlag" in props or "AggGeom" in props or
            package.names[i32(instance["CollisionProfileName"],0)]!="BlockAll"):
            raise ValueError("Expected query-only marking")
    elif not "CollisionTraceFlag" in props or package.names[i32(props["CollisionTraceFlag"],0)]!="CTF_UseComplexAsSimple":
        raise ValueError(f"Expected complex collision on {base.name}")
    previous=cooked_geometry.ASSETS
    try:
        with TemporaryDirectory(dir=OUTPUT/"levels") as tmp:
            cooked_geometry.ASSETS=Path(tmp)
            path=Path(tmp)/base.with_suffix(".uexp").relative_to(ADDITIONAL)
            path.parent.mkdir(parents=True)
            path.write_bytes(package.d)
            mesh,=[r for r in read_asset(path) if r["kind"]=="MESH"]
    finally:
        cooked_geometry.ASSETS=previous
    data=package.d[mesh["offset"]:mesh["offset"]+mesh["length"]]
    if not data.startswith(b"NXS\x01MESH") or sha(data)!=mesh["sha256"]:
        raise ValueError("Unexpected native asset bytes")
    return mesh,data,package.hashes


def tile_pack(town,keys,origin,side,hashes,groups,folder,kinds,budget):
    check_ram()
    from cooked_town import i32
    src=json.loads((SOURCE/"manifest.json").read_text())
    shared={key:src[key] for key in ("format","vehicle_source_hash","engine_ini","physics","wheel","chassis",
                            "mirror","body","files","spawn","calibration","diagnostic_sha256")}
    shared.update(map=dict(hashes),scope=town+" original native road tiles, partial scene",
                  mesh=[],boxes=[],hulls=[],suspension_queries=[])
    arrays={}
    with np.load(SOURCE/"scene.npz",allow_pickle=False) as data:
        for k in data.files:
            if k.startswith(("wheel_","chassis_")) or k=="com_nudge_m":
                arrays[k]=data[k]
            elif not k.startswith("hull_") and k!="bounds":
                arrays[k]=data[k][:0]
    with np.load(SOURCE/"ue_static.npz",allow_pickle=False) as data:
        native={"static_cm":data["static_cm"]}
    assets={}
    extra_rows=[]
    for idx,key in enumerate(keys or [None]):
        tile=town if key is None else f"{town}_Tile_{key[0]}_{key[1]}"
        delta=origin if key is None else origin+np.array([key[0]*side,-key[1]*side,0.])
        level=Extra(ADDITIONAL/"Maps"/town/(tile+".umap"))
        shared["map"].update(level.hashes)
        candidates=[]
        for j,e in level.exports.items():
            name=level.name(j)
            if level.name(e[0])=="StaticMeshActor" and any("_Roads_"+k in name for k in kinds):
                props=level.properties(level.data(j))[0]
                component=level.properties(level.data(i32(props["RootComponent"],0)))[0]
                if "StaticMesh" not in component:
                    continue
                candidates.append((j,name))
        candidates.sort(key=lambda entry: next(i for i,k in enumerate(kinds) if "_Roads_"+k in entry[1]))
        if not any("_Roads_Road" in n for j,n in candidates):
            raise ValueError(f"No road in {tile}")
        for j,actor in candidates:
            check_ram()
            path,info,(m,yaw)=actor_mesh(level,actor)
            m[:3,3]+=delta
            base=ADDITIONAL/path.relative_to(ASSETS)
            if not (base.with_suffix(".uasset").is_file() or archived(base.with_suffix(".uasset")).is_file()):
                if "_Roads_Road" in actor:
                    raise FileNotFoundError(path)
                continue
            mesh,raw,asset_hash=read_additional_mesh(base)
            assets[mesh["asset"]]=asset_hash
            row=idx*1000000+j
            if "_Roads_Road" not in actor and "_Roads_Marking" not in actor:
                extra_rows.append(row)
            native[mesh["sha256"]]=np.frombuffer(raw,dtype=np.uint8)
            v=(mesh["vertices"]@m[:3,:3].T+m[:3,3]).astype(np.float32)
            start=len(arrays["vertices"])
            first=len(arrays["triangles"])
            count=len(mesh["triangles"])
            arrays["vertices"]=np.vstack((arrays["vertices"],v))
            arrays["triangles"]=np.vstack((arrays["triangles"],mesh["triangles"]+start))
            arrays["road_row"]=np.r_[arrays["road_row"],np.full(count,row,np.int32)]
            arrays["source_faces"]=np.r_[arrays["source_faces"],mesh["source"]]
            arrays["material_indices"]=np.r_[arrays["material_indices"],mesh["material"]]
            shared["mesh"].append(dict(row=row,actor=actor,tile=tile,asset=mesh["asset"],offset=mesh["offset"],
                                    sha256=mesh["sha256"],first_face=first,triangles=count,matrix=m.tolist(),
                                    collision_trace="CTF_UseComplexAsSimple",**info))
        del level
    v=arrays["vertices"]
    arrays["bounds"]=np.r_[v[:,:2].min(0),v[:,:2].max(0)]
    np.savez_compressed(folder/"scene.npz",**arrays)
    np.savez_compressed(folder/"ue_static.npz",**native)
    shared["files"]["scene.npz"]=digest(folder/"scene.npz")
    native_digest=digest(folder/"ue_static.npz")
    for filename in ("vehicle.json","filters.json"):
        (folder/filename).write_bytes((SOURCE/filename).read_bytes())
    # Compute support from the native triangles near each route only. Elevation
    # gating rejects bridges with more than 2m vertical separation.
    road=arrays["triangles"][~np.isin(arrays["road_row"],extra_rows)]
    lo,hi=v[road].min(1),v[road].max(1)
    for a in groups:
        check_ram()
        dest=folder.parent/a.id
        dest.mkdir()
        for name in ("scene.npz","ue_static.npz","vehicle.json","filters.json"):
            os.link(folder/name,dest/name)
        route=a.route
        select=np.all((hi>=route[:,:3].min(0)-2.) & (lo<=route[:,:3].max(0)+2.),axis=1)
        nearby=road[select]
        result=support(route,dict(vertices=v,triangles=nearby,road_row=np.zeros(len(nearby),np.int32),cross_walk_rows=[]))
        start=dict(id=a.id,town=town,xyz=route[0,:3].tolist(),yaw=float(route[0,3]),
                   pitch=float(route[0,8]),spawn=shared["spawn"],route_sha256=sha(route.tobytes()))
        meta=dict(shared)
        meta["b2d"]=dict(**start,scope="native_corridor",xodr_sha256=a.summary["xodr_sha256"],assets=assets,
                          native_sha256=native_digest,excluded=[],support_xy=result,
                          limits="Original road tiles. Only components in mesh are present. XY support is not wheel validation.")
        for name,data in (("manifest",meta),("start",start)):
            (dest/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    # All routes share an identical scene. Validate one registration per binary.
    sample=folder.parent/groups[0].id
    _,_,report=load_scene(sample)
    cost=sum(path.stat().st_size for path in folder.iterdir())+len(groups)*100000
    if cost>budget:
        raise OSError("Native tile budget exceeded")
    for a in groups:
        pending=folder.parent/a.id
        dest=OUTPUT/"cooked"/a.id
        if not dest.exists():
            pending.rename(dest)
            continue
        # Only replace our own staged, validated tile bundles. Never drop a
        # previously registered native mesh during a layer upgrade.
        old=json.loads((dest/"manifest.json").read_text())
        if old["b2d"]["route_sha256"]!=sha(a.route.tobytes()) or not all(
            any(m["sha256"]==n["sha256"] and m["matrix"]==n["matrix"] for n in meta["mesh"])
            for m in old["mesh"]):
            raise ValueError("Unrelated existing scene")
        if len(old["mesh"])==len(meta["mesh"]):
            continue
        backup=folder.parent/("prior-"+a.id)
        dest.rename(backup)
        try:
            pending.rename(dest)
        except Exception:
            backup.rename(dest)
            raise
    print(town,keys,len(groups),groups[0].id,report["counts"]["road_faces"],"faces",flush=True)
    return cost


def build_tiles(town,kinds=("Road",),only=None,upgrade=False):
    marker=OUTPUT/"cooked"/(town+".upgrading")
    with marker.open("x") as f:
        print(os.getpid(),*kinds,file=f)
    try:
        _build_tiles(town,kinds,only,upgrade)
    finally:
        marker.unlink()


def _build_tiles(town,kinds,only,upgrade):
    groups,origin,side,hashes=tile_routes(town)
    budget=1_840_000_000-disk_bytes()
    for keys,routes in sorted(groups.items(),key=lambda kv:-len(kv[1])):
        if only is not None and keys not in only:
            continue
        missing=[a for a in routes if upgrade or not (OUTPUT/"cooked"/a.id).exists()]
        if not missing:
            continue
        with TemporaryDirectory(dir=OUTPUT/"cooked") as tmp:
            folder=Path(tmp)/"base"
            folder.mkdir()
            try:
                budget-=tile_pack(town,keys,origin,side,hashes,missing,folder,kinds,budget)
            except (FileNotFoundError,ValueError) as e:
                print("Unavailable",town,keys,e,flush=True)
        gc.collect()


def fetch_levels():
    """Fetch and validate the five main CARLA ZIP level pairs with bounded ranges."""
    import struct
    import urllib.request
    from fetch_maps import BASE
    out = OUTPUT/"levels"
    out.mkdir(exist_ok=True)
    ledger = out/"ranges.jsonl"
    url = BASE+"CARLA_0.9.15.zip"
    history = ledger.read_text().splitlines() if ledger.exists() else []
    used = sum(row["size"] for row in map(json.loads,history) if row["url"]==url)
    index = sorted(json.loads((ROOT/".sources/dist.json").read_text()), key=lambda r:r[1])
    for town in ("Town02","Town03","Town04","Town05","Town10HD"):
        check_ram()
        prefix = "WindowsNoEditor/CarlaUE4/Content/Carla/Maps/"+town
        files = [(row,index[j+1][1]) for j,row in enumerate(index)
                 if row[0] in (prefix+".uexp",prefix+".umap")]
        if len(files)!=2 or files[0][1]!=files[1][0][1]:
            raise ValueError("Missing/nonadjacent level members "+town)
        if all((out/Path(row[0]).name).exists() and
               zlib.crc32((out/Path(row[0]).name).read_bytes())==row[5] for row,_ in files):
            continue
        start,end = files[0][0][1],files[-1][1]
        if used+end-start > 80_000_000 or shutil.disk_usage(out).free < 10*2**30:
            raise OSError("Level transfer or disk budget exceeded")
        req = urllib.request.Request(url,headers={"Range":f"bytes={start}-{end-1}"})
        with urllib.request.urlopen(req,timeout=60) as response:
            if (response.status!=206 or
                    response.headers.get("Content-Range","").partition("/")[0]!=f"bytes {start}-{end-1}"):
                raise ValueError("Wrong ZIP range")
            with ledger.open("a") as f:
                print(json.dumps(dict(town=town,size=end-start,start=start,url=url)),file=f)
            used += end-start
            payload = response.read(end-start)
        for (name,offset,size,length,kind,crc),hi in files:
            block = payload[offset-start:hi-start]
            n,extra = struct.unpack_from("<HH",block,26)
            if block[:4]!=b"PK\x03\x04" or block[30:30+n].decode()!=name or kind!=8:
                raise ValueError("Unexpected ZIP member "+name)
            data = zlib.decompress(block[30+n+extra:30+n+extra+size],-15)
            if len(data)!=length or zlib.crc32(data)!=crc:
                raise ValueError("CRC error "+name)
            (out/Path(name).name).write_bytes(data)
            del data
        print(town,"CRC OK",used,flush=True)


def extract_level(target, level_path, archive,additional=False):
    check_ram()
    town = level_path.stem
    for path in (level_path, level_path.with_suffix(".uexp")):
        prefix="" if additional else "WindowsNoEditor/"
        row = archive[prefix+"CarlaUE4/Content/Carla/Maps/"+path.name]
        if zlib.crc32(source_bytes(path)) != row[5]:
            raise ValueError("Bad CRC for "+path.name)
    level = (Extra if additional else Town)(level_path)
    routes = {r["id"]:load_route_assets(r["id"]) for r in coverage_index()["routes"] if r["town"] == town}
    nearby, rejects, stats = corridor_levels(level,town,routes)
    stats.update(town=town, skipped=rejects, route_candidates={k:len(v) for k,v in nearby.items()},
                 hashes=level.hashes, failures={})
    for rid, rows in nearby.items():
        dest = target/rid
        if dest.is_dir():
            load_scene(dest)
            continue
        if shutil.disk_usage(target).free < 2**31:
            raise OSError("Insufficient disk reserve")
        with TemporaryDirectory(dir=target) as tmp:
            folder = Path(tmp)/"pack"
            folder.mkdir()
            try:
                extract(rid, folder, level, rows)
                folder.rename(dest)
            except (RuntimeError, ValueError) as exc:
                stats["failures"][rid]=str(exc)
                print("Failed", rid, str(exc), flush=True)
    (level_path.parent/(town+".json")).write_text(json.dumps(stats,indent=2),encoding="utf8")
    print("Level",town,stats["counts"],len(stats["failures"]),"failed",flush=True)
    return len(stats["failures"])


def additional_index(fetch=False):
    """Read the central directory. Sizes and offsets pin the Windows 0.9.15 ZIP64 build."""
    import gzip, io, zipfile, urllib.request
    from fetch_maps import BASE
    directory = OUTPUT/"levels"
    index = directory/"additional_ranges.json.gz"
    if not index.is_file():
        if not fetch:
            return {}
        directory.mkdir(exist_ok=True)
        offset, size = 7207566735, 7211521479
        request=urllib.request.Request(BASE+"AdditionalMaps_0.9.15.zip",
                                      headers={"Range":f"bytes={offset}-{size-1}"})
        with urllib.request.urlopen(request,timeout=60) as response:
            if response.status!=206 or response.headers.get("Content-Range")!=f"bytes {offset}-{size-1}/{size}":
                raise OSError("Unexpected archive identity")
            tail=response.read(size-offset)
        with zipfile.ZipFile(io.BytesIO(tail)) as z:
            rows=[[f.filename,offset+f.header_offset,f.compress_size,f.file_size,f.compress_type,f.CRC]
                  for f in z.infolist()]
        if rows[0][1]!=0 or rows[-1][1]!=7207273867:
            raise ValueError("Unexpected AdditionalMaps directory")
        with gzip.open(index,"wt",encoding="utf8") as f:
            json.dump(rows,f)
    with gzip.open(index,"rt",encoding="utf8") as f:
        return {x[0]:x for x in json.load(f)}


def additional_levels(target,fetch=False,upgrade=False):
    archive=additional_index(fetch)
    if not archive:
        return 0
    if fetch:
        extra_entries([r"Maps/(Town1[1235])/\1\.(uexp|umap)",
                       r"Maps/Town0[67]\.(uexp|umap)",
                       r"Static/(Road|RoadLine|SideWalk|Ground)/[^.]*Town0[67][^.]*/(Michigan_Left_|Town07_Road_).*Node[^.]*\.(uasset|uexp)"])
    errors=0
    for town in ("Town06","Town07"):
        level=ADDITIONAL/"Maps"/(town+".umap")
        if level.is_file() or archived(level).is_file():
            errors+=extract_level(target,level,archive,additional=True)
            gc.collect()
    for town in ("Town15","Town12","Town13","Town11"):
        level=ADDITIONAL/"Maps"/town/(town+".umap")
        if level.is_file() or archived(level).is_file():
            kinds=("Road","Marking","Curb")
            if fetch:
                fetch_roads(town,kinds)
            build_tiles(town,kinds,upgrade=upgrade)
    return errors


if __name__ == "__main__":
    import ctypes as ct
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-levels", action="store_true", help="Fetch only the five main-release level pairs")
    parser.add_argument("--fetch-additional",action="store_true",help="Request missing selected AdditionalMaps members")
    parser.add_argument("--upgrade-tiles",action="store_true",help="Register newly acquired native layers")
    args=parser.parse_args()
    win = ct.windll.kernel32
    handle = ct.c_void_p(-1)
    mask, system = ct.c_size_t(), ct.c_size_t()
    if not (win.GetProcessAffinityMask(handle, ct.byref(mask), ct.byref(system))
            and win.SetProcessAffinityMask(handle, ct.c_size_t(mask.value & -mask.value))
            and win.SetPriorityClass(handle, 0x4000)):
        raise OSError("Failed to constrain process")
    check_ram()
    target = OUTPUT/"cooked"
    target.mkdir(exist_ok=True)
    if args.fetch_levels:
        fetch_levels()
    for rid in (24721, 25051):
        dest = target/str(rid)
        if dest.exists():
            load_scene(dest)
            print("Already present", dest)
            continue
        with TemporaryDirectory(dir=target) as tmp:
            folder = Path(tmp)/"pack"
            folder.mkdir()
            extract(rid, folder)
            folder.rename(dest)
    archive={r[0]:r for r in json.loads((ROOT/".sources/dist.json").read_text()) if "/Carla/Maps/" in r[0]}
    errors=0
    for file in sorted((OUTPUT/"levels").glob("Town*.umap")):
        errors+=extract_level(target,file,archive)
        gc.collect()
    errors+=additional_levels(target,args.fetch_additional,args.upgrade_tiles)
    inventory(target)
    if errors:
        raise SystemExit(f"{errors} incomplete corridors")
