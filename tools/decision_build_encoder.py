"""Build only the shared CPU/CUDA observation adapter, serially, without UE."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/"build-decision"


def main():
    env=dict(os.environ,CMAKE_BUILD_PARALLEL_LEVEL="1",OMP_NUM_THREADS="1")
    if os.name=="nt":
        env["CL"]="/MP1"
    args=["cmake","-S",str(ROOT),"-B",str(BUILD),
          "-DPython_EXECUTABLE="+sys.executable,"-DCMAKE_BUILD_TYPE=Release"]
    if os.name=="nt":
        args.extend(["-A","x64"])
    subprocess.run(args,env=env,check=True)
    subprocess.run(["cmake","--build",str(BUILD),"--target","_decision","--config","Release",
                    "--parallel","1"],env=env,check=True)
    name="_decision"+sysconfig.get_config_var("EXT_SUFFIX")
    built=next(p/name for p in (BUILD/"Release",BUILD) if (p/name).is_file())
    # Load and verify the newly linked module in a short-lived interpreter.
    # The published file stays intact if the build fails or is stopped.
    code="import _decision as d; assert d.abi==4 and d.max_channels==88 and d.select_channels; print('ABI',d.abi,d.__file__)"
    env.pop("__PYVENV_LAUNCHER__",None)
    subprocess.run([sys.executable,"-B","-c",code],cwd=built.parent,env=env,check=True)
    dest=ROOT/"python/carla_lite"/name
    binary=built.read_bytes()
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as staged:
        staged.write(binary)
        path=Path(staged.name)
    try:
        path.replace(dest)
    finally:
        path.unlink(missing_ok=True)
    if dest.read_bytes()!=binary:
        raise ValueError("Observation adapter publication failed")
    print(name,hashlib.sha256(binary).hexdigest())


if __name__=="__main__":main()
