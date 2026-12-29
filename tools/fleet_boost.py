"""Install just the Boost headers specified in CARLA 0.9.15 Setup.bat. No C++ build."""
import hashlib
from pathlib import Path
import subprocess
import sys
import psutil

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'.sources/boost_1_80_0.tar.bz2'
URL='https://archives.boost.io/release/1.80.0/source/'+ARCHIVE.name
# SHA-256 from the release's .tar.bz2.json companion.
SHA='1e19565d82e43bc59209a168f5ac899d3ba471d55c7610c677d4ccf2c9c500c0'


def main():
    if sys.platform!='win32': raise SystemExit('Windows fleet build only')
    p=psutil.Process()
    p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    p.cpu_affinity(p.cpu_affinity()[:1])
    if psutil.virtual_memory().available<6*2**30: raise SystemExit('Insufficient available memory')
    if b'set BOOST_VERSION=1.80.0' not in (ROOT/'.sources/carla/Util/BuildTools/Setup.bat').read_bytes():
        raise RuntimeError('Recheck the version required by LibCarla')
    if not ARCHIVE.exists():
        temp=ARCHIVE.with_suffix('.part')
        subprocess.run(['curl.exe','-fsSL','--limit-rate','5M','--max-time','300','-C','-',
                        '-o',str(temp),URL],check=True)
        if ARCHIVE.exists(): raise FileExistsError(ARCHIVE)
        if digest(temp)!=SHA: raise RuntimeError('Invalid Boost archive')
        temp.rename(ARCHIVE)
    if digest(ARCHIVE)!=SHA: raise RuntimeError('Cannot verify Boost archive')
    subprocess.run(['tar.exe','-xf',str(ARCHIVE),'-C',str(ARCHIVE.parent),
                    'boost_1_80_0/boost','boost_1_80_0/LICENSE_1_0.txt'],check=True)
    print('Boost 1.80.0 headers ready')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__': main()
