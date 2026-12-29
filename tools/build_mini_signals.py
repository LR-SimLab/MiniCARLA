"""Build the isolated traffic-light + STOP actor callbacks without UE or PhysX compilation."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import mini_lights_source as original

BUILD=original.ROOT/'build-mini-signals'
CODE=original.ROOT/'core/physics/physx'
STOP='efe7b0b4ed5265d8c34498d64c2387c4cd9f437f2c446cb2e424876c1c4907af'
TIMERS={
    "TimerManager.cpp":"6b2096f6cb2f352353c37f0073d4467b1c8e7831a0413d9301797766839e75cb",
    "LevelTick.cpp":"1bfb6d201a957e1d6fe3103c242e94ba4ff019f73d66024bb9b9e7a512f9482b",
}


def timer_source():
    """Extract the unscaled one-shot timer branch used by UStopSignComponent."""
    folder=original.ROOT/'.sources/ue4-carla-physics/Engine/Source/Runtime/Engine/Private'
    source={}
    for name,key in TIMERS.items():
        data=(folder/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=key:raise ValueError("UE timer source changed: "+name)
        source[name]=data.decode("utf-8-sig").splitlines()
    ticks=source["LevelTick.cpp"]
    for n,statement in ((1482,"RunTickGroup(TG_EndPhysics)"),(1524,"GetTimerManager().Tick(DeltaSeconds)"),
                        (1593,"OnWorldPostActorTick.Broadcast")):
        if statement not in ticks[n-1]:raise ValueError("Review LevelTick callback order")
    def part(n):
        return f'\n#line {n} "TimerManager.cpp"\n'+source["TimerManager.cpp"][n-1]+'\n'
    # UStopSignComponent creates new local handles, always non-looping.
    # There are no pause/cancel, editor, or UObject delegate paths.
    return ("""
inline void StopTimers::SetTimer(FTimerHandle&,UStopSignComponent* owner,Callback fn,float FirstDelay) {
    Timer NewTimerData{owner,fn,0.};
""" + part(487) + " {"+part(489)+"""
        add(NewTimerData);
    } else {
""" + part(497)+"""
        pending.push_back(NewTimerData);
    }
}
inline void StopTimers::advance(float DeltaTime) {
    beforeTick=true;
""" + part(808)+"""
    while(!active.empty()) {
        const Timer* Top=&active.front();
""" + part(828)+"""
        {
            const auto next=*Top;
            std::pop_heap(active.begin(),active.end(),Earlier{});
            active.pop_back();
            (next.owner->*next.callback)();
        } else break;
    }
    beforeTick=false;
    for(auto& TimerToActivate:pending) {
""" + part(952)+"""
        add(TimerToActivate);
    }
    pending.clear();
}
""")


def build():
    import psutil
    proc=psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    proc.cpu_affinity(proc.cpu_affinity()[:1])
    if psutil.virtual_memory().available<7*2**30:raise MemoryError('Low memory')
    BUILD.mkdir(exist_ok=True)
    original.build(BUILD/'mini_lights.inc')
    s=(original.SRC/'StopSignComponent.cpp').read_text(encoding='utf8')
    if hashlib.sha256(s.encode()).hexdigest()!=STOP:raise ValueError('Unexpected CARLA stop source')
    (BUILD/'mini_stop.inc').write_bytes(s[s.index('void UStopSignComponent::GiveWayIfPossible()'):].encode())
    (BUILD/'mini_timer.inc').write_bytes(timer_source().encode())
    find=Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/Installer/vswhere.exe'
    vc=sp.check_output([find,'-latest','-products','*','-find','VC/Auxiliary/Build/vcvars64.bat'],text=True).splitlines()[0]
    lines=sp.check_output(f'call "{vc}" >nul && set',shell=True,text=True,errors='replace')
    env={k.upper():v for k,v in (x.split('=',1) for x in lines.splitlines() if '=' in x and not x.startswith('='))}
    dll=BUILD/'lite_signals.dll'
    sp.run([shutil.which('cl.exe',path=env['PATH']),'/nologo','/std:c++17','/EHsc','/MD','/O2',
            '/utf-8','/DCARLA_STOP_EFFECTS','/LD','/I'+str(BUILD),'/I'+str(CODE),
            str(CODE/'mini_lights.cpp'),'/Fe:'+str(dll)],cwd=BUILD,env=env,check=True)
    info=json.loads((BUILD/'mini_lights.json').read_bytes())
    info['sources']['StopSignComponent.cpp']=STOP
    info['dll_sha256']=hashlib.sha256(dll.read_bytes()).hexdigest()
    info['scope']='CARLA light/stop callbacks. Per-component PhysX masks or legacy OBB observations.'
    info['adapter_sha256']=hashlib.sha256((CODE/'mini_lights.cpp').read_bytes()).hexdigest()
    info['stop_host_sha256']=hashlib.sha256((CODE/'mini_stop_host.h').read_bytes()).hexdigest()
    info['ue_timer_sources']=TIMERS
    info['ue_timer_sha256']=hashlib.sha256((BUILD/'mini_timer.inc').read_bytes()).hexdigest()
    info['ue_timer_ranges']=[487,489,497,808,828,952]
    info['physx_mask_api']=1
    (BUILD/'runtime.json').write_text(json.dumps(dict(traffic_lights=info),indent=2))


if __name__=='__main__':build()
