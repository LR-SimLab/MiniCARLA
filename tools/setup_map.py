"""Provision the project-local CARLA map Python without changing system packages."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / ".mapenv"
WIN = sys.platform == "win32"
EXE = DEST / ("python.exe" if WIN else "bin/python")
PYTHON_URL = "https://www.python.org/ftp/python/3.10.11/python-3.10.11-embed-amd64.zip"
PYTHON_SHA = "608619f8619075629c9c69f361352a0da6ed7e62f83a0e19c63e0ea32eb7629d"
PACKAGES = ["carla==0.9.15", "numpy==1.26.4", "networkx==3.4.2"]


def install(python310):
    if DEST.exists():
        raise FileExistsError(f"Existing map environment at {DEST}. No files replaced.")
    if not WIN:
        subprocess.run([python310,"-c","import sys; assert sys.version_info[:2]==(3,10)"],check=True)
        subprocess.run([python310,"-m","venv",str(DEST)],check=True)
        subprocess.run([str(EXE),"-m","pip","install","--only-binary=:all:",*PACKAGES],check=True)
        return
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        archive = Path(tmp)/"python.zip"
        urllib.request.urlretrieve(PYTHON_URL,archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != PYTHON_SHA:
            raise IOError("Python installer digest mismatch")
        stage = Path(tmp)/"env"
        with zipfile.ZipFile(archive) as src:
            src.extractall(stage)
        with (stage/"python310._pth").open("a",encoding="utf8") as paths:
            paths.write("\n../python\n../tools\n../tests\n")
        subprocess.run([sys.executable,"-m","pip","install","--target",str(stage),
                        "--platform","win_amd64","--python-version","310","--only-binary=:all:",
                        "--no-deps",*PACKAGES],check=True)
        stage.rename(DEST)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python310",default="python3.10",help="Linux Python 3.10 executable")
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    if not args.check and not EXE.is_file():
        install(args.python310)
    probe = ("import sys,carla,numpy,networkx; from importlib.metadata import version; "
             "assert sys.version_info[:2]==(3,10); print(sys.version); "
             "found=[k+'=='+version(k) for k in ('carla','numpy','networkx')]; "
             "print(found,carla.Map); assert found=="+repr(PACKAGES))
    subprocess.run([str(EXE),"-c",probe],check=True,cwd=ROOT)


if __name__=="__main__":
    main()
