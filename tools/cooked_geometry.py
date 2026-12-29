"""Read original CARLA .uexp cooked geometry, retaining face provenance and source units."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess as sp
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'.sources/server/WindowsNoEditor'
ASSETS=BASE/'CarlaUE4/Content/Carla'
SDK=BASE/'Engine/Binaries/ThirdParty/PhysX3/Win64/VS2015'
BUILD=ROOT/'build-cooked'
APP=BUILD/'cooked.exe'
MKZ='Static/Car/4Wheeled/LincolnMKZ2020/Phys_lincolnv3_PhysicsAsset.uexp'
SIGNATURE=re.compile(rb'NXS\x01(MESH|CVXM)')
sha=lambda data: hashlib.sha256(data).hexdigest()

def build():
    BUILD.mkdir(exist_ok=True)
    px=ROOT/'.sources/pxue/PhysX_3.4'
    sh=ROOT/'.sources/pxue/PxShared'
    vswhere=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/Installer/vswhere.exe'
    vc=sp.check_output([vswhere,'-latest','-products','*','-find','VC/Auxiliary/Build/vcvars64.bat'],text=True).splitlines()[0]
    paths=sp.check_output(f'call "{vc}" >nul && set',shell=True,text=True,errors='replace')
    env={k.upper():v for k,v in (line.split('=',1) for line in paths.splitlines() if '=' in line and not line.startswith('='))}
    sp.run([shutil.which('cl.exe',path=env['PATH']),'/nologo','/std:c++17','/EHsc','/MD','/DNDEBUG','/O2',
            '/I'+str(px/'Include'),'/I'+str(sh/'include'),str(ROOT/'core/probe/cooked.cpp'),'/link',
            '/LIBPATH:'+str(px/'Lib/vc14win64'),'/LIBPATH:'+str(sh/'lib/vc14win64'),
            'PhysX3Extensions.lib','PhysX3_x64.lib','PhysX3Common_x64.lib','PxFoundation_x64.lib','PxPvdSDK_x64.lib'],cwd=BUILD,env=env,check=True)
    print('built',APP)

def read_asset(path):
    p=Path(path).resolve()
    if not p.is_relative_to(ASSETS.resolve()) or p.suffix!='.uexp':
        raise ValueError('Expected a local CARLA .uexp')
    raw=p.read_bytes()
    matches=list(SIGNATURE.finditer(raw))
    if not matches:return []
    ends=[m.start() for m in matches[1:]]+[len(raw)]
    streams=[raw[m.start():end] for m,end in zip(matches,ends)]
    request=b''.join(struct.pack('<I',len(s))+s for s in streams)
    env=dict(os.environ,PATH=str(SDK)+os.pathsep+os.environ['PATH'])
    run=sp.run([str(APP)],cwd=SDK,env=env,input=request,capture_output=True)
    if run.returncode:
        raise RuntimeError((p,run.returncode,run.stderr.decode(errors='replace')[:512]))
    data=run.stdout
    pos=0
    rows=[]
    for m,s in zip(matches,streams):
        n,v,t=struct.unpack_from('<III',data,pos)
        pos+=12
        if not(0<n<=len(s) and 0<v<=len(s)//12 and 0<t<=len(s)):
            raise ValueError('Invalid stream bounds')
        vertices=np.frombuffer(data,'<f4',v*3,pos).reshape(v,3);pos+=12*v
        triangles=np.frombuffer(data,'<i4',t*3,pos).reshape(t,3);pos+=12*t
        remap=np.frombuffer(data,'<u4',t,pos);pos+=4*t
        material=np.frombuffer(data,'<u4',t,pos);pos+=4*t
        if triangles.min()<0 or triangles.max()>=v or not np.isfinite(vertices).all():
            raise ValueError('Invalid native mesh')
        rows.append(dict(asset=p.relative_to(ASSETS).as_posix(),kind=m[1].decode(),offset=m.start(),
                     length=n,sha256=sha(s[:n]),vertices=vertices,triangles=triangles,source=remap,material=material))
        if m[1]==b'CVXM':
            mass=np.frombuffer(data,'<f4',13,pos);pos+=52
            rows[-1].update(volume_cm3=float(mass[0]),com_cm=mass[1:4].tolist(),
                            inertia_cm5=mass[4:].reshape(3,3).T.tolist())
    if pos!=len(data):raise ValueError('Unexpected reader output')
    return rows

def describe(r):
    v=r['vertices']
    return {**{k:x for k,x in r.items() if not isinstance(x,np.ndarray)},'vertices':len(v),
            'triangles':len(r['triangles']),'min_cm':v.min(0).tolist(),'max_cm':v.max(0).tolist(),
            'materials':np.unique(r['material']).tolist()}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',action='store_true')
    p.add_argument('paths',nargs='*')
    args=p.parse_args()
    if args.build:build()
    for f in args.paths or [MKZ,'Static/Road/St_Road_Curve_Road8.uexp','Static/SideWalk/St_Road_Curve_SideWalk1.uexp']:
        for r in read_asset(ASSETS/f):print(json.dumps(describe(r)))
