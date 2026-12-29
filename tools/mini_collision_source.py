"""Build the private UE/CARLA collision adapter from the pinned local sources.

Only the host types, time source and dispatch destination are replaced. The
original simulation shader still decides which pairs enter onContact.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT=Path(__file__).resolve().parents[1]
UE=ROOT/'.sources/ue4-carla-physics/Engine/Source/Runtime'
SRC=UE/'Engine/Private/PhysicsEngine/PhysXSupport.cpp'
SENSOR=ROOT/'.sources/carla/Unreal/CarlaUE4/Plugins/Carla/Source/Carla/Sensor/CollisionSensor.cpp'
MATH=UE/'Core/Public/Math/UnrealMathUtility.h'
TEMPLATE=ROOT/'core/physics/physx/collision.inl.in'
EXPECTED={SRC:'9a653126aead102662b9ba3c39d14a435e8eabb1b8e2a0d258a67e3a8fb15f3a',
          SENSOR:'96be6d9e839d6bbe792de308b3db920bb80723cb3e3a7f04187ce4a20e3c51fb'}


def between(source,start,stop):
    i=source.index(start)
    return source[i:source.index(stop,i+len(start))].strip()


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def build(out):
    for path,expected in EXPECTED.items():
        if sha(path)!=expected:
            raise ValueError(f'Source mismatch {path.name}')
    ue=SRC.read_text(encoding='utf8')
    sensor=SENSOR.read_text(encoding='utf8')
    event=sensor[sensor.index('void ACollisionSensor::OnCollisionEvent'):]
    contact=ue[ue.index('void FPhysXSimEventCallback::onContact('):]
    threshold=re.search(r'#define\s+KINDA_SMALL_NUMBER\s+(\([^\n]+\))',MATH.read_text(encoding='utf8'))
    if not threshold or threshold[1]!='(1.e-4f)':
        raise ValueError('Unsupported unreal unit cutoff')
    parts={
        'NOTIFY':between(ue,'PxU32 FilterFlags0 = Shape0->getSimulationFilterData()',
                         'if(bBody0Notify || bBody1Notify)').replace('EPDF_ContactNotify','carla426::EPDF_ContactNotify'),
        'PAIR_OK':between(ue,'if(!Pair->events.isSet(PxPairFlag::eNOTIFY_TOUCH_LOST)','// Get the two shapes').rstrip('{ \n\t'),
        'REMOVED':between(contact,'if( PairHeader.flags','UE_LOG').rstrip('{ \n\t'),
        'SUM':between(contact,'PxContactPairPoint ContactPointBuffer[16];','// Get per face materials'),
        'CUTOFF':between(contact,'if (ImpactInfo->TotalNormalImpulse.SizeSquared()', 'PendingCollisionNotifies.RemoveAt')
                 .rstrip('{ \n\t').replace('.SizeSquared()', '.magnitudeSquared()').replace('KINDA_SMALL_NUMBER',threshold[1]),
        'FILTER':between(event,'if (Actor == nullptr', 'const auto &Episode')
                 .replace('FCarlaEngine::GetFrameCounter()', 'frame'),
        'SCALE':between(event,'constexpr float TO_METERS', 'GetDataStream(*this)'),
        'STORE':between(event,'CollisionRegistry.emplace_back(', '// ROS2')
    }
    # The pinned AddCollisionNotifyInfo looks up the other subbody, then
    # inserts the first one. Different actors have different body instances,
    # so each contact pair receives its own FCollisionImpactData in this build.
    if not all(s in ue for s in ('SubBodyNotifyMap.Find(SubBody1)',
                                'SubBodyNotifyMap.Add(SubBody0, PendingNotifyInfos.Num() - 1)')):
        raise ValueError('Recheck UE contact pair aggregation')
    code=TEMPLATE.read_text(encoding='utf8')
    for name,value in parts.items():
        marker='@'+name+'@'
        if code.count(marker)!=1:
            raise ValueError(name)
        code=code.replace(marker,value)
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text(code,encoding='utf8')
    meta=dict(sources={str(p.relative_to(ROOT)):sha(p) for p in (*EXPECTED,MATH,TEMPLATE)},
              snippets={k:hashlib.sha256(v.encode()).hexdigest() for k,v in parts.items()},header=sha(out))
    out.with_suffix('.json').write_text(json.dumps(meta,indent=2),encoding='utf8')


if __name__=='__main__':
    build(Path(sys.argv[1]))
