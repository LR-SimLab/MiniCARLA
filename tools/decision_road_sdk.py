"""Build a serial, standalone LibCarla 0.9.15 OpenDRIVE query DLL.

Only uses pinned local files from .sources. --prepare copies the dependency
closure into the build directory, omitting RPC declarations and procedural
mesh output. --check verifies the closure, generated inputs and binary.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/".sources/carla/LibCarla/source"
BOOST=ROOT/".sources/boost_1_80_0"
TARGET=ROOT/"core/road_sdk"
BUILD=ROOT/"build-road-sdk"
GEN=BUILD/"source"
RELEASE=BUILD/"Release"
DLL=RELEASE/("lite_road.dll" if sys.platform=="win32" else "liblite_road.so")
MANIFEST=RELEASE/"runtime.json"
SOURCE_SHA="665cece0884e96eae66348d8ed72ae1fd9575d7f88be2001bdd7358ecac5910b"
BOOST_SHA="e5eb1fd0930519731821c2c5da00881c233096bea38513dda620fbd020f9bd2d"
COLUMNS="x y z pitch yaw roll road lane s width junction section lane_type change right_type right_color right_change right_width left_type left_color left_change left_width".split()

# These are either pure serialization includes or unrelated mesh generators.
OMIT={"carla/MsgPack.h","carla/road/Deformation.h","carla/road/MeshFactory.h",
      "carla/geom/Mesh.h","carla/rpc/OpendriveGenerationParameters.h",
      "marchingcube/MeshReconstruction.h"}
INCLUDE=re.compile(r'^\s*#\s*include\s+["<]([^">]+)[">]',re.M)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources():
    raw={}
    def read(name):
        if name in raw:
            return
        buf=(SRC/name).read_bytes().replace(b"\r\n",b"\n")
        raw[name]=buf
        for inc in INCLUDE.findall(buf.decode("utf8")):
            if inc in OMIT or inc.startswith(("compiler/","boost/","Util/")):
                continue
            if not re.fullmatch(r"[\w./+\-]+",inc) or ".." in inc or inc.startswith("/"):
                raise ValueError("Unexpected include "+inc)
            for base in (Path(),Path("third-party"),Path(name).parent):
                path=base/inc
                if (SRC/path).is_file():
                    read(path.as_posix())
                    break
    for subtree in ("carla/road","carla/geom","carla/opendrive","third-party/odrSpiral","third-party/pugixml"):
        for p in sorted((SRC/subtree).rglob("*.cpp")):
            if p.stem not in ("Mesh","Simplification","MeshFactory"):
                read(p.relative_to(SRC).as_posix())
    raw["carla/client/Waypoint.cpp"]=(SRC/"carla/client/Waypoint.cpp").read_bytes().replace(b"\r\n",b"\n")
    read("third-party/pugixml/pugiconfig.hpp")
    # GeoLocation.cpp also includes <math.h> under MSVC. On Windows it
    # resolves to the same local file. Retain both pinned names on Linux.
    raw.setdefault("carla/geom/math.h", raw["carla/geom/Math.h"])
    files={name:sha(raw[name]) for name in sorted(raw)}
    digest=sha("".join(name+":"+value+"\n" for name,value in files.items()).encode())
    if digest!=SOURCE_SHA:
        raise ValueError(f"Unexpected LibCarla dependency closure ({len(files)} files, {digest})")
    if sha((BOOST/"boost/version.hpp").read_bytes())!=BOOST_SHA:
        raise ValueError("Expected the local CARLA Boost 1.80.0 headers")
    return raw,files


def project(name,buf):
    """Keep the original parser, road functions and lane-change calculation."""
    if name.startswith("third-party/"):
        return name,buf
    text=buf.decode("utf8")
    if name=="carla/client/Waypoint.cpp":
        # These methods only use Waypoint's two immutable fields. The wrapper
        # supplies them directly without linking the simulator client.
        begin=text.index("  boost::optional<road::element::LaneMarking> Waypoint::GetRightLaneMarking")
        end=text.index("  std::vector<SharedPtr<Landmark>> Waypoint::GetAllLandmarksInDistance")
        return "lane_change.inl",(text[:text.index('#include')]+text[begin:end]).encode()
    text=INCLUDE.sub(lambda m:"" if m[1] in OMIT else m[0],text)
    if name=="carla/road/Map.cpp":
        text=text[:text.index("  geom::Mesh Map::GenerateMesh(")]+"} // namespace road\n} // namespace carla\n"
        # Retain every original instruction in the two recursive traversals.
        # Fail the entire query before pathological route graphs exhaust the
        # thread's stack or materialise an unbounded number of continuations.
        for function in ("GetNext","GetPrevious"):
            at=text.index("  std::vector<Waypoint> Map::"+function+"(")
            start=text.index("    RELEASE_ASSERT(distance > 0.0);",at)
            if start-at>180:raise ValueError("Unexpected LibCarla waypoint signature")
            text=text[:start]+"    ::mini_road::FollowGuard scope;\n"+text[start:]
        text=text.replace('#include ', '#include "follow_guard.hpp"\n#include "parking_index.hpp"\n#include ',1)
        # Reuse CreateRtree's exact segment objects and retain the stock
        # nearest query as the fallback for ties and all other masks. Keep
        # projection, road traversal, markings and transforms untouched.
        marker="    _rtree.InsertElements(rtree_elements);"
        if text.count(marker)!=1:raise ValueError("Unexpected CARLA segment insertion")
        text=text.replace(marker,marker+"""
    ::mini_road::indexParking(_parking_rtree,rtree_elements,[&](const Rtree::TreeElement& e) {
      return (static_cast<int32_t>(Lane::LaneType::Parking) &
              static_cast<int32_t>(GetLane(e.second.first).GetType())) > 0;
    });""")
        start=text.index("    std::vector<Rtree::TreeElement> query_result =",text.index(
            "  boost::optional<Waypoint> Map::GetClosestWaypointOnRoad("))
        stop=text.index("    if (query_result.size() == 0)",start)
        query=text[start:stop]
        if query.count("_rtree.GetNearestNeighboursWithFilter")!=1:raise ValueError("Unexpected road search")
        text=text[:start]+"""    const auto original = [&]() {
      return """+query.split("=",1)[1].strip()+"""
    };
    std::vector<Rtree::TreeElement> query_result =
        lane_type == static_cast<int32_t>(Lane::LaneType::Parking)
        ? ::mini_road::nearestParking(_parking_rtree, Rtree::BPoint(pos.x,pos.y,pos.z), original)
        : original();

"""+text[stop:]
    if name=="carla/road/Map.h":
        text=(text[:text.index("    /// Buids a mesh based on the OpenDRIVE")]+
              text[text.index("    const std::unordered_map<SignId,"):text.index("    std::vector<carla::geom::BoundingBox> GetJunctionsBoundingBoxes")]+
              text[text.index("private:\n\n    friend MapBuilder;"):text.index("public:\n    inline float GetZPosInDeformation")]+
              "  };\n} // namespace road\n} // namespace carla\n")
        if text.count("    Rtree _rtree;")!=1:raise ValueError("Unexpected CARLA road index")
        text=text.replace("    Rtree _rtree;","    Rtree _rtree;\n    Rtree _parking_rtree;")
    if name in ("carla/geom/Vector3D.h","carla/geom/Vector3DInt.h"):
        text=text[:text.index("    /// @todo The following is copy-pasted from MSGPACK_DEFINE_ARRAY.")]+text[text.rindex("\n  };"):]
    text=re.sub(r"^\s*MSGPACK_DEFINE_ARRAY\([^)]*\);?", "",text,flags=re.M)
    if "clmdep_msgpack" in text or "MSGPACK_DEFINE_ARRAY" in text:
        raise ValueError("Unexpected serialization in "+name)
    return name,text.encode("utf8")


def prepare(check=False):
    raw,files=sources()
    projected=dict(project(name,buf) for name,buf in raw.items())
    if len(projected)!=len(raw):
        raise ValueError("Duplicate projected file")
    # Guard against accidental extra translation units or stale headers.
    extras={p.relative_to(GEN).as_posix() for p in GEN.rglob("*") if p.is_file()}-set(projected)
    if extras:
        raise ValueError("Unexpected generated inputs "+str(sorted(extras)))
    for name,buf in projected.items():
        path=GEN/name
        if path.is_file() and path.read_bytes()==buf:
            continue
        if check:
            raise ValueError("Unexpected projected input "+name)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(buf)
    return dict(schema=1,abi=1,junction_api=1,directions_api=1,box_api=1,topology_api=1,
                carla_version="0.9.15",source_sha256=SOURCE_SHA,
                sources=files,projected={n:sha(b) for n,b in sorted(projected.items())},
                adapter_sha256=sha((TARGET/"road.cpp").read_bytes()),
                follow_guard_sha256=sha((TARGET/"follow_guard.hpp").read_bytes()),
                parking_index_sha256=sha((TARGET/"parking_index.hpp").read_bytes()),
                pch_sha256=sha((TARGET/"precompiled.h").read_bytes()),
                cmake_sha256=sha((TARGET/"CMakeLists.txt").read_bytes()),
                builder_sha256=sha(Path(__file__).read_bytes()),
                boost_version="1.80.0",boost_version_sha256=BOOST_SHA,columns=COLUMNS)


def build():
    import psutil
    proc=psutil.Process()
    proc.cpu_affinity(proc.cpu_affinity()[:1])
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if sys.platform=="win32" else max(10, proc.nice()))
    if psutil.virtual_memory().available<8*2**30:
        raise RuntimeError("Insufficient memory to build LibCarla")
    args=["cmake","-S",str(TARGET),"-B",str(BUILD),"-DBOOST_ROOT="+str(BOOST)]
    if sys.platform=="win32":
        args+=["-A","x64"]
    else:
        args+=["-DCMAKE_BUILD_TYPE=Release","-DCMAKE_LIBRARY_OUTPUT_DIRECTORY="+str(RELEASE)]
    env=dict(os.environ,CMAKE_BUILD_PARALLEL_LEVEL="1")
    subprocess.run(args,env=env,check=True)
    cmd=["cmake","--build",str(BUILD),"--config","Release","--target","lite_road","--parallel","1"]
    if sys.platform=="win32":
        cmd+=["--","/p:UseStructuredOutput=false"]
    subprocess.run(cmd,env=env,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group()
    g.add_argument("--prepare",action="store_true")
    g.add_argument("--check",action="store_true")
    args=p.parse_args()
    meta=prepare(check=args.check)
    print(len(meta["sources"]),"verified local inputs",meta["source_sha256"],flush=True)
    if args.prepare:
        return
    if not args.check:
        build()
        if meta!=prepare(check=True):
            raise RuntimeError("Build inputs changed")
    meta["dll_sha256"]=sha(DLL.read_bytes())
    if args.check:
        if meta!=json.loads(MANIFEST.read_bytes()):
            raise ValueError("Road SDK runtime or source mismatch")
    else:
        with tempfile.NamedTemporaryFile("w",dir=MANIFEST.parent,encoding="utf8",delete=False) as f:
            tmp=Path(f.name)
            f.write(json.dumps(meta,indent=2)+"\n")
        try:
            tmp.replace(MANIFEST)
        finally:
            tmp.unlink(missing_ok=True)
    print(DLL,meta["dll_sha256"])


if __name__=="__main__":
    main()
