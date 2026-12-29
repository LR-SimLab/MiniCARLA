"""Cooked drivable road pieces absent from Bench2Drive ego corridors."""
import argparse
import gc
import json
import numpy as np
from b2d_map_overlay import (ASSETS, OUTPUT, ROOT, Level, Town, constrain, digest,
                             emit, guard, i32, root_name, sha, world_shapes)

OUT = OUTPUT/"road_extensions"


def town01():
    town = Town(ASSETS/"Maps/Town01.umap")
    level = Level(town)
    snapshot = ROOT/"data/exports/Town01/objects.jsonl"
    roads = {}
    streams = {}
    for row in map(json.loads, snapshot.read_text(encoding="utf8").splitlines()):
        if row["label"] != "Roads" or row["name"].startswith("ManholeCover"):
            continue
        guard()
        name = root_name(row["name"])
        if name in roads:
            raise ValueError(f"Duplicate actor {name}")
        (fields, world, path, override), = level.parts(name)
        if np.max(abs(world[0]*.01-row["pose"][:3])) > 3.1e-5:
            raise ValueError(f"Actor origin mismatch {name}")
        if np.dot(world[1][:2,0],[np.cos(row["pose"][4]),np.sin(row["pose"][4])]) < .999999999:
            raise ValueError(f"Actor rotation mismatch {name}")
        # Four curve sections serialize Custom with zero channel overrides.
        if override == "Custom":
            attrs = town.properties(town.data(fields["component_export"]))[0]
            body = town.properties(attrs["BodyInstance"])[0]
            responses = town.properties(body["CollisionResponses"])[0]
            if set(body) != {"CollisionProfileName","CollisionResponses"} or i32(responses["ResponseArray"],0):
                raise ValueError(f"Custom channel override {name}")
            fields.update(original_profile=override, response_overrides=0)
            override = "BlockAll"
        (shape, raw), = world_shapes(dict(**fields, row=row["row"]), world, path, override, row["label"])
        if (shape["kind"] != "MESH" or not shape["simulation"] or not shape["query"]
                or shape["trace"] != "CTF_UseComplexAsSimple" or not raw.startswith(b"NXS\x01MESH")
                or sha(raw) != shape["sha256"]):
            raise ValueError(f"Unexpected road geometry {name}")
        roads[name] = shape
        streams[shape["sha256"]] = raw
    if len(roads) != 649:
        raise ValueError("Incomplete Town01 snapshot")
    write(town, roads, streams, "Town01 static Roads excluding manhole covers", objects_sha256=digest(snapshot))


def write(town, roads, streams, source, **extra_meta):
    from b2d_map_cooked import coverage_index
    guard()
    (OUT/"streams").mkdir(parents=True, exist_ok=True)
    for key, raw in streams.items():
        dst = OUT/"streams"/(key+".bin")
        if not dst.exists():
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(dst)
        if digest(dst) != key:
            raise ValueError(f"Road stream mismatch {key}")
    for route in coverage_index()["routes"]:
        if route["town"] != town.path.stem:
            continue
        rid = route["id"]
        path = OUTPUT/"cooked"/rid/"manifest.json"
        base = json.loads(path.read_text(encoding="utf8"))
        excluded = {s["actor"] for s in base["mesh"]}
        for batch in base["suspension_queries"]:
            excluded.update(obj["actor"] for obj in batch["instances"])
        excluded.update(obj["actor"] for obj in json.loads((OUTPUT/"overlays"/(rid+".json")).read_text())["shapes"])
        for s in base["mesh"]:
            if s["actor"] in roads and s["sha256"] != roads[s["actor"]]["sha256"]:
                raise ValueError("Base mesh mismatch")
        extra = [s for name,s in roads.items() if name not in excluded]
        meta = dict(schema=1,id=rid,town=town.path.stem,source=source,
                    base_manifest_sha256=digest(path),level_hashes=town.hashes,**extra_meta,
                    shapes=[dict(s,index=i) for i,s in enumerate(extra)])
        emit(OUT/(rid+".json"),meta)
        print(town.path.stem,rid,len(roads)-len(extra),"existing",len(extra),"added",len(streams),"shared streams",flush=True)


def other_town(name):
    from b2d_map_cooked import ADDITIONAL, Extra, read_asset, read_additional_mesh
    from b2d_map_overlay import profile, pose
    guard()
    additional = name in ("Town06","Town07")
    town = Extra(ADDITIONAL/"Maps"/(name+".umap")) if additional else Town(OUTPUT/"levels"/(name+".umap"))
    level = Level(town)
    roads, streams, cache, missing = {}, {}, {}, []
    for j in level.children:
        actor = town.name(j)
        if not actor.startswith(("Road_Road_", "Road_Marking_", "SM_RoadTown")):
            continue
        guard()
        (fields,(loc,rot,scale),path,override), = level.parts(actor,j)
        if override == "NoCollision":
            continue
        relative = path.relative_to(ASSETS)
        src = ADDITIONAL/relative if additional else path
        if src not in cache:
            try:
                pkg = Extra(src.with_suffix(".uasset"))
            except FileNotFoundError:
                missing.append(relative.as_posix())
                continue
            idx, = [n for n,e in pkg.exports.items() if pkg.name(e[0])=="BodySetup"]
            attrs = pkg.properties(pkg.data(idx))[0]
            mode = pkg.names[i32(attrs["CollisionTraceFlag"],0)] if "CollisionTraceFlag" in attrs else "default"
            default = profile(pkg,attrs,"DefaultInstance")
            if mode != "CTF_UseComplexAsSimple" or (override or default) == "NoCollision":
                continue
            if b"NXS\x01MESH" not in pkg.d:
                missing.append(relative.as_posix()+" (no cooked MESH)")
                continue
            if additional:
                mesh,raw,_ = read_additional_mesh(src)
            else:
                mesh, = [s for s in read_asset(src.with_suffix(".uexp")) if s["kind"]=="MESH"]
                raw = pkg.d[mesh["offset"]:mesh["offset"]+mesh["length"]]
            if not raw.startswith(b"NXS\x01MESH") or sha(raw) != mesh["sha256"]:
                raise ValueError(f"Invalid NXS {actor}")
            streams[mesh["sha256"]] = raw
            cache[src] = default, mesh["sha256"], mesh["offset"]
        default,token,offset = cache[src]
        if override == "Custom":
            attrs = town.properties(town.data(fields["component_export"]))[0]
            body = town.properties(attrs["BodyInstance"])[0]
            responses = town.properties(body["CollisionResponses"])[0]
            if set(body) != {"CollisionProfileName","CollisionResponses"} or i32(responses["ResponseArray"],0):
                raise ValueError(f"Custom channel override {actor}")
            fields.update(original_profile=override,response_overrides=0)
            override = "BlockAll"
        if (override or default) != "BlockAll" or min(scale)<=0 or actor in roads:
            raise ValueError(f"Unsupported actor {actor}")
        roads[actor] = dict(**fields,row=j,asset=relative.as_posix()+".uexp",label="Roads",
                            profile="BlockAll",trace="CTF_UseComplexAsSimple",kind="MESH",element=0,
                            simulation=True,query=True,sha256=token,offset=offset,extent_cm=None,
                            scale=scale.tolist(),pose_cm=pose(loc,rot))
    print(name,len(roads),"roads",sum(len(b) for b in streams.values()),"bytes",missing,flush=True)
    write(town,roads,streams,"CARLA static complex-as-simple roads and blocking markings",missing_assets=missing)


def main():
    constrain()
    parser = argparse.ArgumentParser()
    parser.add_argument("--towns",nargs="+",default=["Town01"],choices=[
        "Town01","Town02","Town05","Town04","Town03","Town06","Town07","Town10HD"])
    for name in parser.parse_args().towns:
        if name=="Town01":
            town01()
        else:
            other_town(name)
        gc.collect()


if __name__ == "__main__":
    main()
