"""Fetch only the pinned PhysX inputs of the CARLA fork. No Setup.bat or Unreal build."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess
import urllib.request
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT/".sources/ue4-carla-physics"
REMOTE = "https://github.com/CarlaUnreal/UnrealEngine.git"
COMMIT = "e9d9e60c85f643e10eeb03f42f61554d18dcb30f"
XML = "Engine/Build/Commit.gitdeps.xml"
PHYSX = "Engine/Source/ThirdParty/PhysX3"
COMPONENT = "Engine/Plugins/Runtime/PhysXVehicles/Source/PhysXVehicles"
DLL_PATH = "Engine/Binaries/ThirdParty/PhysX3/Win64/VS2015"
SERVER = ROOT/".sources/server/WindowsNoEditor"
LIB_PATH = PHYSX+"/Lib/Win64/VS2015"
DLLS = ("PhysX3", "PhysX3Common", "PhysX3Cooking", "PxFoundation", "PxPvdSDK")
LIBS = DLLS+("PhysX3Vehicle","PhysX3Extensions")
MANIFEST_BLOB = "8408a315c7bd4f6a1636abbc5f7507981e9e297c"
OUTPUT = ROOT/"logs/mkz-original"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, error):
    if not condition:
        raise ValueError(error)


def git(*args, cwd=REPO, **kwargs):
    return subprocess.check_output(["git","-c","pack.threads=1","-c","core.autocrlf=false",
                                    "-c","index.threads=1",*args],cwd=cwd,**kwargs).decode().strip()


def checkout():
    if not REPO.exists():
        git("clone","--filter=blob:none","--no-checkout","--single-branch","--no-tags",
            "--branch","carla","--depth=1",REMOTE,str(REPO),cwd=ROOT)
    require(git("remote","get-url","origin")==REMOTE,"unexpected source repository")
    if git("rev-parse","HEAD")!=COMMIT:
        git("fetch","--no-tags","--filter=blob:none","--depth=1","origin",COMMIT)
    paths=Path(__file__).with_suffix(".paths").read_bytes()
    git("sparse-checkout","set","--no-cone","--stdin",input=paths)
    git("checkout","--detach",COMMIT)


def dependencies():
    require(git("rev-parse","HEAD")==COMMIT,"unexpected UE revision")
    require(git("hash-object","--no-filters",XML)==MANIFEST_BLOB,"unexpected manifest or line endings")
    wanted={LIB_PATH+"/"+x+"_x64.lib" for x in LIBS}
    wanted.update(DLL_PATH+"/"+x+"_x64.dll" for x in DLLS)
    files,blobs,packs={},{},{}
    for _,entry in ET.iterparse(REPO/XML):
        a=entry.attrib
        if entry.tag=="File" and a["Name"] in wanted:
            files[a["Name"]]=a["Hash"]
        elif entry.tag=="Blob" and a["Hash"] in files.values():
            blobs[a["Hash"]]=dict(a)
        elif entry.tag=="Pack" and any(x["PackHash"]==a["Hash"] for x in blobs.values()):
            packs[a["Hash"]]=dict(a)
        elif entry.tag=="DependencyManifest":
            require(a["BaseUrl"].split("://")[-1]=="cdn.unrealengine.com/dependencies","unknown pack source")
        entry.clear()
    require(set(files)==wanted,"missing Win64 binaries")
    return files,blobs,packs


def download_pack(pack):
    size=int(pack["Size"])
    compressed=int(pack["CompressedSize"])
    require(0<size<=16*1024**2 and 0<compressed<=4*1024**2,"unexpected PhysX pack size")
    url="https://cdn.unrealengine.com/dependencies/"+pack["RemotePath"]+"/"+pack["Hash"]
    with urllib.request.urlopen(url,timeout=40) as stream:
        require(stream.geturl().startswith("https://"),"HTTPS required")
        data=stream.read(compressed+1)
    require(len(data)==compressed,"compressed size mismatch")
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as archive:
        unpacked=archive.read(size+1)
    require(len(unpacked)==size and hashlib.sha1(unpacked).hexdigest()==pack["Hash"],"bad dependency pack")
    return unpacked


def verify(fetch=False):
    files,blobs,packs=dependencies()
    missing=defaultdict(list)
    records={}
    for name,expected in sorted(files.items()):
        path=(SERVER if name.endswith(".dll") else REPO)/name
        if path.is_file():
            require(hashlib.sha1(path.read_bytes()).hexdigest()==expected,"mismatch: "+name)
        else:
            require(fetch and name.endswith(".lib"),"missing: "+name)
            missing[blobs[expected]["PackHash"]].append(name)
    for pack_id,names in missing.items():
        data=download_pack(packs[pack_id])
        for name in names:
            blob=blobs[files[name]]
            start,size=int(blob["PackOffset"]),int(blob["Size"])
            chunk=data[start:start+size]
            require(len(chunk)==size and hashlib.sha1(chunk).hexdigest()==files[name],name)
            path=REPO/name
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as f:
                f.write(chunk)
    for name,expected in sorted(files.items()):
        path=(SERVER if name.endswith(".dll") else REPO)/name
        require(hashlib.sha1(path.read_bytes()).hexdigest()==expected,name)
        records[path.name]=dict(path=name,manifest_sha1=expected,sha256=sha256(path),
                                bytes=path.stat().st_size,pack=blobs[expected]["PackHash"])
    return dict(commit=COMMIT,repository=REMOTE,manifest_git_blob=MANIFEST_BLOB,files=records)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout",action="store_true",help="Use the authorized Git account for the sparse source tree")
    parser.add_argument("--fetch",action="store_true",help="Fetch only missing Win64 libraries, never the full engine")
    args=parser.parse_args()
    if args.checkout:
        checkout()
    report=verify(args.fetch)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    (OUTPUT/"dependencies.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Verified",len(report["files"]),"inputs at",COMMIT)
