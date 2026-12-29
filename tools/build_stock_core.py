"""Build the CPU adapter with the CARLA fork headers and GitDependencies libraries."""
import argparse
import subprocess as sp
import json
import sys
from ue_physics import COMMIT, DLL_PATH, OUTPUT, PHYSX, ROOT, SERVER, REPO, sha256

STOCK=SERVER/DLL_PATH
TARGETS={"production":("core/physics/physx","build-physx-stock"),
         "mini":("core/physics/physx","build-physx-mini"),
         "fleet":("core/physics/physx","build-physx-fleet"),
         "multi":("core/physics/physx","build-physx-multi"),
         "decision":("core/physics/physx","build-physx-decision"),
         "pose-audit":("core/physics/physx","build-physx-pose-audit"),
         "traffic":("core/physics/physx","build-physx-traffic"),
         "probe":("tools/mkz_limit_probe","build-mkz-limit"),
         "local":("tools/physx_local","build-cooked-local")}


def main():
    if sys.platform!="win32":raise SystemExit("Requires local Win64 CARLA 0.9.15")
    parser=argparse.ArgumentParser()
    parser.add_argument("--target",choices=TARGETS,default="production")
    mode=parser.parse_args().target
    source,build=TARGETS[mode]
    audit=mode=="pose-audit"
    if mode in ("multi","decision","pose-audit"): mode="fleet"
    out=ROOT/build
    sdk=out if mode in ("production","traffic","mini","fleet") else out/"sdk"
    release=sdk/'Release'
    sp.run(['cmake','-S',str(ROOT/source),'-B',str(out),'-A','x64',
            '-DPython3_EXECUTABLE='+sys.executable,'-DMINI_COLLISION='+('ON' if mode in ('mini','fleet') else 'OFF'),
            '-DMINI_FLEET='+('ON' if mode=='fleet' else 'OFF'),
            *(['-DMINI_SPAWN_AUDIT='+('ON' if audit else 'OFF')] if mode=='fleet' else []),
            '-DPHYSX34_ROOT='+str(REPO/PHYSX),'-DCARLA_STOCK_PHYSX='+str(STOCK)],check=True)
    sp.run(['cmake','--build',str(out),'--config','Release','--target','lite_physx','--parallel','1'],check=True)
    inputs=json.loads((sdk/"ue_private/vehicle.json").read_text())
    binaries={k:v['sha256'] for k,v in inputs["files"].items() if k.endswith(".dll")}
    libs={k:v['sha256'] for k,v in inputs["files"].items() if k.endswith(".lib")}
    if not all(sha256(release/f)==h for f,h in binaries.items()): raise RuntimeError('Stock runtime hash mismatch')
    info=dict(stock=binaries,vehicle_revision=COMMIT,adapter_sha256=sha256(release/'lite_physx.dll'),
              link_inputs=libs,plugin_source_sha256=inputs["extracted_sha256"],variant=mode)
    # Pose diagnostics should use the exact traffic and signal builds already
    # loaded by the decision host. Skip a second high-memory Boost compilation.
    if audit:
        info["pose_audit"]=True
        host=ROOT/TARGETS["decision"][1]/"Release"
        reference=json.loads((host/"runtime.json").read_bytes())
        for key,binary in (("traffic_manager","lite_tm.dll"),("traffic_lights","lite_lights.dll")):
            if reference[key]["dll_sha256"]!=sha256(host/binary):raise RuntimeError(binary)
            info[key]=reference[key]
    if mode in ('mini','fleet'):
        info['collision_source']=json.loads((sdk/'ue_private/collision.json').read_text())
        if not audit:
            info['traffic_manager']=dict(json.loads((sdk/'ue_private/tm.json').read_text()),
                                         dll_sha256=sha256(release/'lite_tm.dll'))
    if mode=='fleet' and (audit or (sdk/'ue_private/mini_lights.json').is_file()):
        info['spawn_filter']=json.loads((sdk/'ue_private/spawn_filter.json').read_text())
        info['character']=json.loads((sdk/'ue_private/character.json').read_text())
        info['walker_input']=json.loads((sdk/'ue_private/walker_input.json').read_text())
        info['traffic_manager']['boost_geometry']='1.80.0'
        info['traffic_manager']['boost_version_sha256']=sha256(ROOT/'.sources/boost_1_80_0/boost/version.hpp')
        if not audit:
            info['traffic_lights']=dict(json.loads((sdk/'ue_private/mini_lights.json').read_text()),
                                        dll_sha256=sha256(release/'lite_lights.dll'))
    (release/'runtime.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    if mode=="production":
        OUTPUT.mkdir(parents=True,exist_ok=True)
        (OUTPUT/"source_manifest.json").write_text(json.dumps(inputs,indent=2)+"\n",encoding="utf8")
    print(mode, COMMIT, info["adapter_sha256"])

if __name__=='__main__':main()
