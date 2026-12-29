"""Build 0.0.4 route caches and missing XODR layers offline, one capped map at a time.

Use carla-lite/.mapenv/python.exe -B tools/b2d_map_assets.py. No client or RPC.
Town01 signal geometry is joined with a frozen world export. Other towns use
map references only. Never generate collision geometry or synthetic signals.
"""
from collections import Counter, defaultdict
import argparse
from array import array
import csv
import gc
import gzip
import hashlib
import importlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from b2d_traffic_anchors import ROOT as PROJECT, XML, CAP, GIB, check_ram, place_in_job, radians, xyz

OUT=PROJECT/'data/b2d-map-assets'
DOC=PROJECT/'docs/b2d_semantics'
LOG=PROJECT/'logs/b2d-map-assets'
XODR=PROJECT/'data/xodr'
SRC=PROJECT/'.sources/carla/PythonAPI/carla'
VERSION=1
NONDRIVING_STEP=2.
XML_DIGEST=hashlib.sha256(XML.read_bytes()).hexdigest()


def save_json(path,data):
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    if path.suffix=='.gz':
        raw=gzip.compress(raw,compresslevel=3,mtime=0)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(raw)
    tmp.replace(path)


def recs(town):
    out=[]
    for node in ET.parse(XML).getroot().findall('route'):
        if node.get('town')!=town:
            continue
        event,=node.findall('scenarios/scenario')
        out.append(dict(id=node.get('id'),town=town,scenario=event,
                        xyz=[coords(p) for p in node.findall('waypoints/position')]))
    return out


def coords(tag):
    return [float(tag.get(k)) for k in 'xyz']


def key(w):
    return (w.road_id,w.section_id,w.lane_id)


def point(w):
    tf=w.transform
    return dict(xyz=xyz(tf.location),yaw=radians(tf.rotation.yaw),
                pitch=radians(tf.rotation.pitch),roll=radians(tf.rotation.roll),lane=key(w),
                s=w.s,width=w.lane_width,type=str(w.lane_type),junction_id=w.junction_id if w.is_junction else -1,
                change=int(w.lane_change))


def anchor(m,v):
    w=m.get_waypoint(carla.Location(*v))
    info=point(w)
    neighbors={}
    for side in ('left','right'):
        lane=w
        seen={key(w)}
        chain=[]
        while lane is not None:
            lane=lane.get_left_lane() if side=='left' else lane.get_right_lane()
            if lane is None or key(lane) in seen:
                break
            seen.add(key(lane))
            chain.append(point(lane))
            if w.lane_id*lane.lane_id<0:
                break
        neighbors[side]=chain
    return dict(requested_xyz=v,waypoint=info,offset_m=math.dist(v,info['xyz']),**neighbors)


def project(route,p):
    start=route[:-1,:3].astype(float)
    delta=route[1:,:3]-start
    dot=np.einsum('ij,ij->i',p-start,delta)
    t=np.clip(dot/np.maximum(1e-10,np.einsum('ij,ij->i',delta,delta)),0,1)
    dist=np.linalg.norm(start+t[:,None]*delta-p,axis=1)
    i=int(dist.argmin())
    return float(i+t[i]),float(dist[i])


def plan(m,town,records,cache,hook_only=False):
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    from agents.navigation.local_planner import RoadOption
    from carla_lite.maps import resample
    # Same pairwise trace_route call and 1 m step as the official
    # leaderboard/leaderboard/utils/route_manipulation.py interpolate_trajectory.
    grp=GlobalRoutePlanner(m,1.)
    sections={tuple(k[:3]):k[4:6] for k in cache.sections}
    for rec in records:
        rid=rec['id']
        grp._previous_decision=RoadOption.VOID
        grp._intersection_end_node=-1
        nodes=[]
        waypoints=[carla.Location(*p) for p in rec['xyz']]
        for origin,destination in zip(waypoints,waypoints[1:]):
            nodes.extend(grp.trace_route(origin,destination))
        rec['nodes']=nodes
        rec['grp']=grp
        if hook_only:
            with gzip.open(OUT/'routes'/(rid+'.json.gz'),'rt',encoding='utf8') as f:
                rec.update(json.load(f))
            with np.load(OUT/'routes'/(rid+'.npz'),allow_pickle=False) as data:
                rec['route']=data['route']
            continue
        raw=np.zeros((len(nodes),9),np.float32)
        cmd=np.empty(len(nodes),np.int8)
        samples=np.empty(len(nodes),np.int32)
        lanes=np.empty((len(nodes),4),np.int32)
        road_s=np.empty(len(nodes),np.float64)
        for i,(wp,choice) in enumerate(nodes):
            tf=wp.transform
            begin,end=sections[key(wp)]
            idx=begin+np.argmin(abs(cache.attrs[begin:end,0]-wp.s))
            row=raw[i]
            row[:]=cache.points[idx]
            row[:3]=xyz(tf.location)
            row[3]=radians(tf.rotation.yaw)
            row[4]=wp.lane_width
            row[8]=radians(tf.rotation.pitch)
            cmd[i]=int(choice)
            samples[i]=idx
            lanes[i]=(*key(wp),wp.junction_id if wp.is_junction else -1)
            road_s[i]=wp.s
        route=resample(raw)
        gaps=np.linalg.norm(np.diff(raw[:,:3],axis=0),axis=1)
        arc=np.r_[0.,np.cumsum(gaps,dtype=float)]
        at=np.minimum(np.arange(len(route),dtype=float),arc[-1])
        at[-1]=arc[-1]
        chosen=np.searchsorted(arc,at,side='right')-1
        if not np.isfinite(route).all() or np.any(route[:,4]<=0):
            raise ValueError(f'Invalid planned route {rid}')
        event=rec['scenario']
        trigger=coords(event.find('trigger_point'))
        s,err=project(route,trigger)
        km=cache.attrs[samples[chosen],3]
        rec.update(route=route,summary=dict(id=rid,town=town,scenario=event.get('type'),
                   route_points=len(route),raw_points=len(raw),length_m=float(arc[-1]),
                   xml_length_m=float(np.linalg.norm(np.diff(rec['xyz'],axis=0),axis=1).sum()),
                   max_raw_gap_m=float(gaps.max()),end_error_m=math.dist(rec['xyz'][-1],route[-1,:3]),
                   trigger_s=s,trigger_error_m=err,speed_fallback=int((km==0).sum()),
                   junctions=len(set(lanes[:,3])-{-1}),world_snapshot=bool((PROJECT/'data/exports'/town/'world.json').exists()),
                   collision_mesh_verified=False))
        rec['anchors']=dict(start=anchor(m,rec['xyz'][0]),end=anchor(m,rec['xyz'][-1]),
                            trigger_point=anchor(m,trigger),params={x.tag:dict(x.attrib) for x in event})
        for x in event:
            if x.tag!='trigger_point' and all(k in x.attrib for k in 'xyz'):
                rec['anchors'][x.tag]=anchor(m,coords(x))
        if event.get('type')=='PedestrianCrossing':
            from b2d_traffic_anchors import pedestrian_locator
            from types import SimpleNamespace
            cw,sw=pedestrian_locator(carla)(SimpleNamespace(_reference_waypoint=m.get_waypoint(carla.Location(*trigger))),None)
            rec['anchors'].update(collision=point(cw),sidewalk=point(sw))
        target=OUT/'routes'/(rid+'.npz')
        with target.with_suffix('.part').open('wb') as f:
            np.savez_compressed(f,route=route,command=cmd[chosen],raw=raw,raw_command=cmd,
                                raw_lane=lanes,raw_s=road_s,raw_sample=samples,source_index=chosen.astype(np.int32),
                                xml_xyz=rec['xyz'],xml_sha256=XML_DIGEST,xodr_sha256=cache.meta['xodr_sha256'],town=town)
        target.with_suffix('.part').replace(target)


def station(m,rid,lid,s,length):
    # LibCarla takes an exclusive upper bound and rounds to float32.
    s=min(max(0.,s),length-min(.001,length*.1))
    return m.get_waypoint_xodr(rid,lid,s)


def offset_at(records,s):
    for item in reversed(records):
        start,a,b,c,d=item
        if start<=s:
            h=s-start
            return a+h*(b+h*(c+h*d)),b+h*(2*c+h*3*d)
    return 0.,0.


def objects_on(m,road,rid,length):
    offsets=[tuple(float(n.attrib[k]) for k in ('s','a','b','c','d')) for n in road.findall('lanes/laneOffset')]
    for tag in road.findall('objects/object'):
        s,t=float(tag.get('s')),float(tag.get('t'))
        w=station(m,rid,0,s,length)
        if w is None:
            raise ValueError(f'Missing road reference {rid}')
        tf=w.transform
        offset,tangent=offset_at(offsets,s)
        yaw=radians(tf.rotation.yaw)+tangent
        x,y,z=xyz(tf.location)
        pos=[x+math.sin(yaw)*(t-offset),y-math.cos(yaw)*(t-offset),z+float(tag.get('zOffset','0'))]
        heading=yaw-float(tag.get('hdg','0'))
        yield dict(road=rid,xyz=pos,yaw=math.atan2(math.sin(heading),math.cos(heading)),attrs=tag.attrib,
                   local_outline=[n.attrib for n in tag.iter('cornerLocal')],
                   road_outline=[n.attrib for n in tag.iter('cornerRoad')])


def add_lanes(m,road,rid,length,known,sections,points):
    parts=road.findall('lanes/laneSection')
    for sid,sec in enumerate(parts):
        start=float(sec.get('s'))
        end=float(parts[sid+1].get('s')) if sid+1<len(parts) else length
        for lane in sec.findall('*/lane'):
            lid=int(lane.get('id'))
            if not lid or end<=start:
                continue
            w=station(m,rid,lid,(start+end)*.5,length)
            if w is not None and w.section_id!=sid:
                w=None
            l,r=(w.get_left_lane(),w.get_right_lane()) if w else (None,None)
            data=dict(lane=(rid,sid,lid),kind=str(w.lane_type) if w else 'Unresolved',xodr_type=lane.get('type'),
                      junction_id=int(road.get('junction','-1')),start=start,end=end,
                      left=key(l) if l else None,right=key(r) if r else None,
                      lane_link={x.tag:x.attrib for x in lane.findall('link/*')},
                      road_link={x.tag:x.attrib for x in road.findall('link/*')},
                      road_marks=[x.attrib for x in lane.findall('roadMark')])
            if w is None:
                data['sample_range']=(len(points)//7,)*2
            elif key(w) in known:
                data['cache_section']=known[key(w)]
            else:
                # Every non-driving strip, including roads with no driving lane.
                # Include the ends, plus at most 2 metres between samples.
                count=max(1,math.ceil((end-start)/NONDRIVING_STEP))
                eps=min(.003,(end-start)*.1)
                step=(end-start-2*eps)/count
                begin=len(points)//7
                for k in range(count+1):
                    s=start+eps+k*step
                    wp=station(m,rid,lid,s,length)
                    if wp is None or wp.section_id!=w.section_id:
                        continue
                    pose=wp.transform
                    points.extend((*xyz(pose.location),radians(pose.rotation.yaw),wp.lane_width,
                                   radians(pose.rotation.pitch),wp.s))
                data['sample_range']=(begin,len(points)//7)
            sections.append(data)


def layers(m,town,cache):
    known={tuple(k[:3]):i for i,k in enumerate(cache.sections)}
    sections,objects=[],[]
    points=array('f')
    controllers={}
    junctions={}
    lengths={}
    for _,node in ET.iterparse(XODR/(town+'.xodr')):
        if node.tag=='road':
            rid=int(node.get('id'))
            length=float(node.get('length'))
            lengths[rid]=length
            objects.extend(objects_on(m,node,rid,length))
            add_lanes(m,node,rid,length,known,sections,points)
            node.clear()
        elif node.tag=='controller' and node.find('control') is not None:
            controllers[node.get('id')]=sorted(set(n.get('signalId') for n in node.findall('control')))
            node.clear()
        elif node.tag=='junction':
            junctions[int(node.get('id'))]=dict(controllers=[n.get('id') for n in node.findall('controller')],
                    connections=[dict(**n.attrib,links=[v.attrib for v in n.findall('laneLink')])
                                 for n in node.findall('connection')])
            node.clear()
    local=OUT/'towns'/town
    local.mkdir(exist_ok=True,parents=True)
    xyz_data=np.frombuffer(points,dtype='<f4').reshape(-1,7)
    if not np.isfinite(xyz_data).all():
        raise ValueError('Non-finite lane geometry')
    np.savez_compressed(local/'extra.npz',samples=xyz_data)
    save_json(local/'lanes.json.gz',sections)
    save_json(local/'objects.json.gz',objects)
    save_json(local/'nodes.json.gz',dict(controllers=controllers,junctions=junctions))
    lights,signs=regulatory(m,town,cache,lengths,controllers,junctions)
    save_json(local/'controls.json.gz',dict(lights=lights,signs=signs))
    effects=component_boxes(m,cache,lengths,sections)
    save_json(local/'effects.json.gz',effects)
    meta=dict(town=town,xml_sha256=XML_DIGEST,xodr_sha256=cache.meta['xodr_sha256'],schema=VERSION,
              driving_points=len(cache.points),extra_points=len(xyz_data),
              sections=len(sections),kinds=Counter(x['kind'] for x in sections),
              empty_strips=sum(x.get('sample_range',[0,1])[0]==x.get('sample_range',[0,1])[1] for x in sections),
              junctions=len(junctions),signals=len(cache.signals),light_controls=len(lights),sign_controls=len(signs),
              derived_triggers=len(effects),effect_boxes=sum(len(e['boxes']) for e in effects.values()),
              crosswalk_vertices=len(cache.crosswalks),objects=len(objects),parking=sum(x['attrs']['type']=='parking' for x in objects),
              speed_fallback=cache.meta['fallback_samples'],snapshot=bool((PROJECT/'data/exports'/town/'world.json').exists()))
    save_json(local/'meta.json',meta)
    return meta,lights,signs


def component_boxes(m,cache,lengths,sections):
    """Offline port of CARLA 0.9.15 light/stop component box placement.

    Keep separate from measured actor triggers. Map.GetPredecessors is not
    exposed in Python. Waypoint.previous across one section boundary calls it.
    """
    by_lane={tuple(row['lane']):row for row in sections}
    boxes=defaultdict(list)
    for signal in cache.signals:
        kind=str(signal['kind'])
        if kind not in ('1000001','206'):
            continue
        rid=int(signal['road'])
        for a,b in json.loads(str(signal['validity'])):
            for lid in range(min(a,b),max(a,b)+1):
                if lid==0:
                    continue
                w=station(m,rid,lid,float(signal['s']),lengths[rid])
                if not w or (kind=='206' and str(w.lane_type)!='Driving'):
                    continue
                reference=key(w)
                row=by_lane[reference]
                if w.is_junction:
                    prev=w.previous(abs(w.s-row['start' if lid<0 else 'end'])+1e-5)
                    if len(prev)==1 and not prev[0].is_junction:
                        w=prev[0]
                        row=by_lane[key(w)]
                if str(w.lane_type)!='Driving':
                    continue
                # TrafficLightComponent.cpp / StopSignComponent.cpp use the
                # ORIGINAL lane direction and width at the pre-shift point.
                extent=[1.5,max(.01,w.lane_width*.25),1.]
                s=min(max(w.s+(-3. if lid<0 else 3.),row['start']+1e-5),row['end']-1e-5)
                # Avoid rounding a section boundary to the next lane via float32.
                target=m.get_waypoint_xodr(w.road_id,w.lane_id,s)
                if not target or key(target)!=key(w):
                    s=float(np.nextafter(np.float32(s),np.float32((row['start']+row['end'])*.5)))
                    target=m.get_waypoint_xodr(w.road_id,w.lane_id,s)
                if not target or key(target)!=key(w):
                    raise ValueError(f'Unresolved component geometry {reference}')
                tf=target.transform
                boxes[kind+'/'+str(signal['id'])].append(dict(
                    lane=key(target),reference_lane=reference,xyz=xyz(tf.location),
                    yaw=radians(tf.rotation.yaw),pitch=radians(tf.rotation.pitch),extent=extent))
    result={}
    for ident,rows in boxes.items():
        # BoundingBoxCalculator.cpp CombineBoundingBoxesGeneric uses two
        # rotated opposite corners, not the envelope of all eight vertices.
        vertices=[]
        for box in rows:
            y,p=box['yaw'],box['pitch']
            x0,y0,z0=box['extent']
            u=math.cos(p)*x0-math.sin(p)*z0
            d=np.array([math.cos(y)*u-math.sin(y)*y0,math.sin(y)*u+math.cos(y)*y0,
                        math.sin(p)*x0+math.cos(p)*z0])
            vertices.extend((box['xyz']+d,box['xyz']-d))
        lo,hi=np.min(vertices,axis=0),np.max(vertices,axis=0)
        result[ident]=dict(xyz=((lo+hi)*.5).tolist(),yaw=0.,extent=((hi-lo)*.5).tolist(),
                           source='carla_component_derived',boxes=rows)
    return result


def regulatory(m,town,cache,lengths,controllers,junctions):
    control={}
    for jid,data in junctions.items():
        group=sorted({s for c in data['controllers'] for s in controllers.get(c,[])})
        for signal in group:
            control[signal]=(jid,group)
    lights=[]
    signs=[]
    snapshot=PROJECT/'data/exports'/town/'world.json'
    measured=set()
    if snapshot.is_file():
        data=json.loads(snapshot.read_text())
        if data['xodr_sha256']!=cache.meta['xodr_sha256']:
            raise ValueError('Snapshot and XODR mismatch')
        ids={v['actor']:v['signal'] for v in data['lights']}
        for light in data['lights']:
            sid=light['signal']
            for stop in light['stops']:
                measured.add(sid)
                left,right=np.array(stop['left']),np.array(stop['right'])
                width=float(np.linalg.norm(right-left)*.5)
                lights.append(dict(id=sid,xyz=light['pose'][:3],yaw=light['pose'][4],phase=light['state'],
                        stop_xyz=((left+right)*.5).tolist(),stop_yaw=math.atan2(left[0]-right[0],right[1]-left[1]),
                        half_width=width,junction_id=control.get(sid,(-1,[]))[0],
                        group=[ids[k] for k in light['group'] if k in ids],source='world_snapshot',
                        lane=[stop['road'],stop['section'],stop['lane']],cycle_s=light['cycle_s'],
                        trigger_local=light['trigger_local']))
    for s in cache.signals:
        kind,sid=str(s['kind']),str(s['id'])
        if kind not in ('1000001','206','205','274') or sid in measured:
            continue
        rid=int(s['road'])
        jid,group=control.get(sid,(-1,[]))
        xyz0=[float(s[k]) for k in 'xyz']
        for L,R in json.loads(str(s['validity'])):
            for lane in range(min(L,R),max(L,R)+1):
                if not lane:
                    continue
                w=station(m,rid,lane,float(s['s']),lengths[rid])
                if not w or str(w.lane_type)!='Driving':
                    continue
                tf=w.transform
                item=dict(id=sid,kind=kind,xyz=xyz0,yaw=float(s['yaw']),stop_xyz=xyz(tf.location),
                          stop_yaw=radians(tf.rotation.yaw),half_width=w.lane_width*.5,
                          junction_id=jid if jid!=-1 else w.junction_id if w.is_junction else -1,
                          group=group,source='xodr_reference',phase=None,lane=key(w),
                          value=float(s['value']),unit=str(s['unit']))
                if kind=='1000001':
                    lights.append(item)
                else:
                    signs.append(item)
    return lights,signs


def associate(rec,lights,signs):
    route=rec['route']
    ref=rec['anchors']
    summary=rec['summary']
    # Only include references close to the actual 3-D path. Preserve separate
    # stop centres and signal poles; do not confuse references with actor zones.
    for name,values in (('lights',lights),('signs',signs)):
        xyzs=np.array([x['stop_xyz'] for x in values],dtype=float).reshape(-1,3)
        lo=route[:,:3].min(0)-[45.,45.,5.]
        hi=route[:,:3].max(0)+[45.,45.,5.]
        candidates=np.flatnonzero(np.all((xyzs>=lo)&(xyzs<=hi),axis=1))
        selected=[]
        for idx in candidates:
            pos=xyzs[idx]
            v=route[:,:3]-pos
            if np.any((v[:,0]**2+v[:,1]**2<=45.**2)&(abs(v[:,2])<=5.)):
                selected.append(values[idx])
        ref[name]=selected
        summary[name]=len(selected)
    summary['xodr_sha256']=rec['xodr_sha256']
    save_json(OUT/'routes'/(rec['id']+'.json.gz'),dict(anchors=ref,summary=summary))


def worker(town,hook=None,hook_only=False):
    global np,carla
    if sys.version_info[:2]!=(3,10) or version('carla')!='0.9.15':
        raise RuntimeError('Requires offline .mapenv with carla==0.9.15')
    import numpy as np
    import carla
    sys.path[:0]=[str(PROJECT/'python'),str(SRC)]
    from carla_lite.maps import load_map
    cache=load_map(town)
    raw=(XODR/(town+'.xodr')).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=cache.meta['xodr_sha256']:
        raise ValueError('Wrong XODR hash')
    m=carla.Map(town,raw.decode('utf-8-sig'))
    del raw
    check_ram()
    records=recs(town)
    if hook_only:
        plan(m,town,records,cache,True)
    else:
        plan(m,town,records,cache)
        if not hook:
            for rec in records:
                del rec['grp'],rec['nodes']
        gc.collect()
        check_ram()
        meta,lights,signs=layers(m,town,cache)
        for rec in records:
            rec['xodr_sha256']=cache.meta['xodr_sha256']
            associate(rec,lights,signs)
        save_json(OUT/'towns'/town/'complete.json',dict(meta=meta,routes=[rec['summary'] for rec in records]))
    if hook:
        importlib.import_module(hook).export_town(town,m,records)
    print(town,len(records),'routes complete',flush=True)


def isolate(town,hook,hook_only):
    cap=min(CAP,check_ram()-6*GIB)
    if cap<(1200 if town in ('Town12','Town13') else 500)*2**20:
        raise MemoryError('Insufficient map processing reserve')
    if shutil.disk_usage(OUT).free<2*GIB:
        raise OSError('Need 2 GiB of free disk headroom')
    cmd=[str(PROJECT/'.mapenv/python.exe'),'-B',str(Path(__file__).resolve()),'--worker',town]
    if hook:
        cmd.extend(['--hook',hook])
    if hook_only:
        cmd.append('--hook-only')
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1')
    start=time.perf_counter()
    free=check_ram()
    with (LOG/(town+'.log')).open('a',encoding='utf8') as fp:
        worker=subprocess.Popen(cmd,cwd=PROJECT,stdin=subprocess.PIPE,stdout=fp,stderr=subprocess.STDOUT,env=env,
                    creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
        job=None
        try:
            lib,job=place_in_job(worker,cap)
            worker.stdin.write(b'go\n')
            worker.stdin.close()
            while worker.poll() is None:
                free=min(free,check_ram())
                if time.perf_counter()-start>300:
                    raise TimeoutError(town)
                time.sleep(.15)
            if worker.returncode:
                raise RuntimeError(f'{town} failed {worker.returncode}: see {fp.name}')
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
            if job is not None:
                lib.CloseHandle(job)
    stat=dict(town=town,elapsed_s=round(time.perf_counter()-start,2),min_available_mib=free//2**20,
              commit_cap_mib=cap//2**20,hook=hook,hook_only=hook_only)
    with (LOG/'workers.jsonl').open('a') as fp:
        print(json.dumps(stat),file=fp)
    print(stat,flush=True)


def summarize(towns):
    outputs=[OUT/'towns'/t/'complete.json' for t in towns]
    if not all(p.exists() for p in outputs):
        return
    data=[json.loads(f.read_text(encoding='utf8')) for f in outputs]
    meta=[d['meta'] for d in data]
    rows=[r for d in data for r in d['routes']]
    if (len(rows)!=220 or len(set(r['id'] for r in rows))!=220 or len(set(r['scenario'] for r in rows))!=44
            or set(Counter(r['scenario'] for r in rows).values())!={5} or any(m['xml_sha256']!=XML_DIGEST for m in meta)):
        raise ValueError('Incomplete or mixed-version route index')
    save_json(OUT/'index.json',dict(schema=VERSION,xml_sha256=XML_DIGEST,towns=meta,routes=rows))
    with (DOC/'map_assets_routes.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:r['scenario']))
    with (DOC/'map_assets_towns.csv').open('w',encoding='utf-8-sig',newline='') as fp:
        flat=[{k:v for k,v in m.items() if k!='kinds'} | m['kinds'] for m in meta]
        writer=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for row in flat for k in row)))
        writer.writeheader()
        writer.writerows(flat)


def main():
    towns=sorted(set(r.get('town') for r in ET.parse(XML).getroot().findall('route')))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',choices=towns,help=argparse.SUPPRESS)
    parser.add_argument('--towns',nargs='+',choices=towns)
    parser.add_argument('--hook',choices=['b2d_behavior_export'])
    parser.add_argument('--hook-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    if args.hook_only and not args.hook:
        parser.error('--hook-only requires --hook')
    if args.worker:
        if sys.stdin.readline().strip()!='go':
            raise RuntimeError('Worker requires parent')
        check_ram()
        worker(args.worker,args.hook,args.hook_only)
        return
    for path in (LOG,OUT/'routes',OUT/'towns'):
        path.mkdir(exist_ok=True,parents=True)
    for town in args.towns or towns:
        if args.resume and (OUT/'towns'/town/'complete.json').exists() and not args.hook_only:
            continue
        isolate(town,args.hook,args.hook_only)
    if not args.hook_only:
        summarize(towns)


if __name__=='__main__':
    main()
