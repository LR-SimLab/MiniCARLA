"""Build the isolated CARLA 0.9.15 hybrid TM adapter with one MSVC translation unit."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / ".sources/carla/LibCarla/source/carla"
ADAPTER = ROOT / "core/physics/physx/mini_hybrid.hpp"
BUILD = ROOT / "build-hybrid"
HASH = {
    "trafficmanager/Parameters.h":"cec6d8d3d45881941aee85c8939f3ae6c4a166973a38e4891e43218bf4d6d382",
    "trafficmanager/MotionPlanStage.cpp":"1eab3ced509971b5faa8507c09ed546e165f68ad5cf37d59c0411e953c9380ed",
    "trafficmanager/ALSM.cpp":"650784fbffa91fe513665aa8b244037fa5394b38d09e8f16ed39862c1f174ee3",
    "trafficmanager/Constants.h":"76324d5af981e19acbf95c2858fef1113879aed3f7276779b15d13a09e92a2d7",
    "geom/Math.h":"98eb551dd99c4a97886ce59f2e6a5fc76cd08944d2b367dfda17a339b08233d6",
    "geom/Math.cpp":"a4f53927f19671cb6341513009d6abe864ea1992bfe4d73a282a3a4ac4d93e00",
    "geom/Vector3D.h":"3e3ed3233f987e2520720d6d4d6d22c65c2eaecd042f9edd49d97b4983e68c50",
    "geom/Location.h":"d9a834465f8d0520ac77f7176f85307c7b3b69a4a41b62eb83eb6879257383e2",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(folder):
    text = {}
    for name, expected in HASH.items():
        path = SOURCE/name
        if digest(path) != expected:
            raise ValueError("Unexpected CARLA source: "+name)
        text[path.name] = path.read_text(encoding="utf8").splitlines()
    manifest = {"schema":1, "sources":HASH, "adapter_sha256":digest(ADAPTER), "parts":{}}
    radius, = re.findall(r"hybrid_physics_radius \{([\d.]+)\}", "\n".join(text["Parameters.h"]))
    manifest["radius_m"] = float(radius)
    def part(label, name, *spans, suffix=""):
        body = "\n".join(line for start,end in spans for line in text[name][start-1:end])
        path = folder/("hybrid_"+label+".inc")
        path.write_bytes((body+"\n"+suffix+"\n").encode())
        manifest["parts"][label] = dict(name=name, lines=spans, sha256=digest(path))
    folder.mkdir(exist_ok=True, parents=True)
    part("constants","Constants.h",(13,13),(34,36),(86,86),
         suffix=f"static constexpr float HYBRID_RADIUS={radius}f;")
    part("radius","ALSM.cpp",(173,174))
    part("alsm","ALSM.cpp",(211,245))
    part("motion","MotionPlanStage.cpp",(239,262))
    part("vector","Vector3D.h",(45,51),(72,76),(82,128))
    forward = "\n".join(text["Math.cpp"][116:123]).replace("Vector3D Math::","static Vector3D ")
    part("math","Math.h",(24,28),(42,46),(53,56),(70,72),(78,80),suffix=forward)
    manifest["forward"] = ["Math.cpp",117,123]
    return manifest


def main():
    import psutil
    p = psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p.cpu_affinity(p.cpu_affinity()[:1])
    if psutil.virtual_memory().available < 6*2**30:
        raise MemoryError("Keep at least 6 GiB free")
    work, output = BUILD/"private", BUILD/"Release"
    config = extract(work)
    output.mkdir(exist_ok=True)
    if "VCToolsInstallDir" not in os.environ:
        vswhere = Path(os.environ["ProgramFiles(x86)"])/"Microsoft Visual Studio/Installer/vswhere.exe"
        tools = subprocess.check_output([str(vswhere),"-latest","-products","*","-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64","-property","installationPath"],text=True)
        env = Path(tools.strip())/"VC/Auxiliary/Build/vcvars64.bat"
        if not env.is_file():
            raise FileNotFoundError(env)
        settings = subprocess.check_output(f'call "{env}" >nul && set', shell=True, text=True,
                                           errors="replace", cwd=work)
        for line in settings.splitlines():
            key, sep, value = line.partition("=")
            if sep and key:
                os.environ[key] = value
    library = output/"lite_hybrid.dll"
    subprocess.run(["cl.exe","/nologo","/std:c++17","/O2","/fp:precise","/EHsc","/MD","/LD",
                    "/I.","/Tp"+str(ADAPTER),"/Fe:"+str(library),"/link","/INCREMENTAL:NO"],
                   check=True, cwd=work)
    config["dll_sha256"] = digest(library)
    (output/"runtime.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print(library,config["dll_sha256"])


if __name__ == "__main__":
    main()
