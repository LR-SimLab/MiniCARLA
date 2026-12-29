"""Offline export of BackgroundBehavior traffic sources, one isolated CARLA map at a time."""
import argparse
import ast
from collections import OrderedDict, deque
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace as NS

import b2d_map_assets as assets

OUT=assets.OUT/'sources'
SRC=assets.PROJECT/'.sources/Bench2Drive/scenario_runner/srunner'
DIGEST='c21cb9381323fd0ce26ad7afd4b7ea67e0e06d570ad68db63c91a00b8ec2adf6'


@lru_cache(None)
def original():
    import carla
    from agents.navigation.local_planner import RoadOption
    from b2d_behavior_export import definitions
    path=SRC/'scenarios/background_activity.py'
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DIGEST: raise RuntimeError(path)
    tree=ast.parse(raw,str(path))
    tree.body=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef,ast.Assign))]
    class AtomicBehavior:
        def __init__(self,name): self.name=name
    ns=dict(carla=carla,OrderedDict=OrderedDict,RoadOption=RoadOption,AtomicBehavior=AtomicBehavior)
    exec(definitions('tools/scenario_helper.py','fc0ff93be9bc5743ee697d4bfdac91a5abef9cbed8346538603e5ea3d5019d7b'),ns)
    exec(compile(tree,str(path),'exec'),ns)
    return ns


def forward(w,count=80):
    result=[w]
    for _ in range(count):
        nxt=result[-1].next(2.)
        if not nxt: break
        result.append(nxt[0])
    return result


def branches(source,junction,key):
    """Follow only connected CARLA successors through this junction to its known exits."""
    todo=deque([([source.wp],False)])
    found={}
    visits=set()
    ids={j.id for j in junction.junctions}
    while todo and len(visits)<2400:
        path,seen=todo.popleft()
        last=path[-1]
        if len(path)>180 or last.id in visits: continue
        visits.add(last.id)
        entered=seen or (last.is_junction and last.junction_id in ids)
        k=key(last)
        if entered and not last.is_junction and k in junction.exit_dict:
            found.setdefault(k,path[:-1]+forward(last,40))
            continue
        for w in last.next(2.):
            if not w.is_junction or w.junction_id in ids:
                todo.append((path+[w],entered))
    return found


def build(m,rec,*,handoff=False):
    import numpy as np
    from b2d_behavior_export import wp
    ns=original()
    ns['CarlaDataProvider']=NS(get_map=lambda:m,get_world=lambda:None,get_traffic_manager_port=lambda:0,
        get_client=lambda:NS(get_trafficmanager=lambda port:NS(global_percentage_speed_difference=lambda x:None)),
        get_random_seed=lambda:np.random.RandomState(0))
    route=[(w.transform,option) for w,option in rec['nodes']]
    if handoff:
        # RouteScenario._spawn_ego_vehicle modifies this transform in place.
        # CDP's second Z offset affects the actor only, never the route.
        route[0][0].location.z+=ego_lift()
    b=ns['BackgroundBehavior'](None,route)
    b._create_junction_dict()
    b._spawn_actors=lambda wps:[]
    key=ns['get_lane_key']
    output=dict(route_id=rec['id'],schema=1,digest=DIGEST,fake=b._fake_junction_ids,
                junctions=[],opposite=[],paths=[],gaps=[])
    if handoff:
        output['accum_dist']=b._accum_dist
    def add(path):
        output['paths'].append([wp(w) for w in path])
        return len(output['paths'])-1
    for j in b._junctions:
        if handoff:
            # Exact LibCarla answers at the original lane keys. Keep topology
            # separate from the dynamic actor and RNG decisions at entry.
            reverse=[]
            reuse=[]
            for entry in j.entry_wps:
                line=[entry]
                for _ in range(b._junction_sources_dist//5):
                    choices=line[-1].previous(5)
                    if not choices or b._is_junction(choices[0]): break
                    line.append(choices[0])
                reverse.append([wp(w) for w in line])
                # _add_incoming_actors asks previous(_reuse_dist) even at
                # the end of the previous(5) chain. Preserve every branch.
                reuse.append([[wp(p) for p in w.previous(b._reuse_dist)] for w in line])
            exits={}
            for ref in j.exit_wps:
                # BA asks next(30), then next(15). The additional 1 m
                # stations support later moving sources and extended exits.
                line=[ref]
                for _ in range(180):
                    choices=line[-1].next(1.)
                    if not choices: break
                    line.append(choices[0])
                exits[key(ref)]=[wp(w) for w in line]
        b._initialise_junction_sources(j)
        b._initialise_junction_exits(j)
        data={k:getattr(j,k) for k in ('id','route_entry_index','route_exit_index','entry_lane_keys',
              'exit_lane_keys','route_entry_keys','route_exit_keys','opposite_entry_keys','opposite_exit_keys')}
        data.update(ids=[v.id for v in j.junctions],entries=[],exits={})
        if handoff:
            data.update(previous5=reverse,previous_reuse=reuse,exit_paths=exits)
        for w in j.exit_wps:
            exit_info=j.exit_dict[key(w)]
            data['exits'][key(w)]=[wp(w),exit_info['max_distance'],exit_info['max_actors']]
        for src in j.entry_sources:
            plans=branches(src,j,key)
            if not plans:
                output['gaps'].append('junction_entry_no_verified_exit:'+key(src.entry_lane_wp))
                continue
            data['entries'].append(dict(active=src.active,entry=wp(src.entry_lane_wp),
                                        branches={k:add(path) for k,path in plans.items()}))
        output['junctions'].append(data)
    # Store source positions for every route index, sharing paths for successive
    # positions on the same lane. Each position comes from the original mover.
    tracks={}
    b._opposite_sources=[]
    reset=True
    for i in range(len(b._route)):
        b._route_index=i
        while b._junctions and b._junctions[0].route_exit_index is not None and i>=b._junctions[0].route_exit_index:
            b._junctions.pop(0)
            b._opposite_sources=[]
            reset=True
        if b._junctions and i>b._junctions[0].route_entry_index:
            output['opposite'].append([])
            continue
        if reset:
            b._initialise_opposite_sources()
            reset=False
        else:
            b._move_opposite_sources(i-1)
        state=[]
        for src in b._opposite_sources:
            if src not in tracks:
                tracks[src]=[]
            points=tracks[src]
            if not points or points[-1].id!=src.wp.id:
                points.append(src.wp)
            state.append((src,len(points)-1))
        output['opposite'].append(state)
    refs={}
    counts={}
    for uid,(src,points) in enumerate(tracks.items()):
        # Backwards movement by wp.previous(d) gives a forward sequence when reversed.
        # Never bridge disconnected topology changes by a straight segment.
        path=[]
        for step,p in enumerate(points):
            if step:
                prior=points[step-1]
                dist=p.transform.location.distance(prior.transform.location)
                if dist>4. or dist<=0 or not any(n.transform.location.distance(prior.transform.location)<.5
                                                 for n in p.next(dist)):
                    path=[]
            if not path:
                path=forward(p)
                index=add(path)
                first=step
            else:
                output['paths'][index].insert(0,wp(p))
            refs[src,step]=(uid,index,step-first)
            counts[index]=step-first
    for i,state in enumerate(output['opposite']):
        row=[]
        for item in state:
            uid,index,count=refs[item]
            # count is distance in samples from the first source position.
            offset=counts[index]-count
            if len(output['paths'][index])-offset>1:
                row.append([uid,index,offset])
        output['opposite'][i]=row
    if handoff: return output
    command_paths(m,rec['id'],output)
    road_paths(m,rec,output)
    return output


def road_paths(m,rec,output):
    """Every route station uses the upstream lane list, with longitudinal samples at 1 m."""
    from b2d_behavior_export import wp
    ns=original()
    key=ns['get_lane_key']
    b=ns['BackgroundBehavior'].__new__(ns['BackgroundBehavior'])
    b._map=m
    b.debug=False
    b._fake_junction_ids=output['fake']
    b._get_route_data([(w.transform,option) for w,option in rec['nodes']])
    graph=dict(paths=[],sections=[],changes={},multi=[])
    indexed={}
    def follow(w,back,count):
        result=[]
        for _ in range(count):
            nxt=w.previous(1.) if back else w.next(1.)
            if len(nxt)!=1: break
            w=nxt[0]
            result.append(w)
            if b._is_junction(w): break
        return result
    def anchor(w):
        # Match by lane and OpenDRIVE station, never by geometric proximity across roads.
        lane=(w.road_id,w.section_id,w.lane_id)
        hits=[]
        for bucket in range(int(w.s)-1,int(w.s)+2):
            for s,i,j in indexed.get((lane,bucket),()):
                if abs(s-w.s)<.60:
                    hits.append((abs(s-w.s),i,j))
        if hits:
            _,i,j=min(hits)
            return [i,j]
        back=follow(w,True,125)
        path=back[::-1]+[w]+follow(w,False,max(180,len(b._route)+110))
        i=len(graph['paths'])
        graph['paths'].append([wp(u) for u in path])
        graph['multi'].append([len(path[0].previous(1.)),len(path[-1].next(1.))])
        for j,u in enumerate(path):
            k=(u.road_id,u.section_id,u.lane_id)
            indexed.setdefault((k,int(u.s)),[]).append((u.s,i,j))
        return [i,len(back)]
    last=[]
    for i,w in enumerate(b._route):
        same=ns['get_same_dir_lanes'](w)
        refs=[[wp(u),*anchor(u)] for u in same]
        graph['sections'].append([next(j for j,u in enumerate(same) if u.id==w.id),refs])
        if i and ([key(u) for u in last]!=[key(u) for u in same]):
            b._route_index=i
            b._road_dict={key(u):key(u) for u in last}
            b._monitor_road_changes(i-1)
            graph['changes'][str(i)]={old:new for new,old in b._road_dict.items() if old!=new}
        last=same
    output['road']=graph


def command_paths(m,key,output):
    """Record exact one-metre BA lookahead and crossing-adjacent lane queries."""
    from b2d_behavior_export import wp
    file=assets.PROJECT/'docs/b2d_semantics/behavior_cache'/(key+'.json.gz')
    tree=json.loads(gzip.decompress(file.read_bytes()))['tree']
    points=[]
    def visit(node):
        kind,args,kw,children=node
        if kind=='HandleJunctionScenario':
            points.extend(kw.get('remove_entries',[]))
            points.extend(kw.get('remove_exits',[]))
        elif kind=='LeaveCrossingSpace':
            points.extend(args)
        for child in children: visit(child)
    visit(tree)
    output['commands']={}
    for item in points:
        if not isinstance(item,dict) or 'wp' not in item: continue
        raw=item['wp']
        road,lane,s=raw[6:9]
        ident=f'{road}*{lane}@{s:.4f}'
        w=m.get_waypoint_xodr(road,lane,s)
        if w is None:
            output['gaps'].append('command_waypoint_unresolved:'+ident)
            continue
        left=w.get_left_lane()
        traced=[wp(w)]
        for _ in range(250):
            if w.is_junction and w.junction_id not in output['fake']: break
            successors=w.next(1.)
            if not successors: break
            w=successors[0]
            traced.append(wp(w))
        output['commands'][ident]=dict(path=traced,left=wp(left) if left else None)


def export_town(town,m,records):
    rows=[]
    for rec in records:
        try:
            if os.getenv('B2D_SOURCE_ROADS_ONLY')=='1':
                data=json.loads(gzip.decompress((OUT/(rec['id']+'.json.gz')).read_bytes()))
                road_paths(m,rec,data)
            elif os.getenv('B2D_SOURCE_COMMANDS_ONLY')=='1':
                data=json.loads(gzip.decompress((OUT/(rec['id']+'.json.gz')).read_bytes()))
                command_paths(m,rec['id'],data)
            else:
                data=build(m,rec)
            rows.append(dict(id=rec['id'],junctions=len(data['junctions']),
                        junction_entries=sum(len(j['entries']) for j in data['junctions']),
                        branches=sum(len(e['branches']) for j in data['junctions'] for e in j['entries']),
                        opposite_peak=max(map(len,data['opposite']),default=0),gaps=data['gaps']))
        except Exception:
            if os.getenv('B2D_SOURCE_ROADS_ONLY')=='1': raise
            rows.append(dict(id=rec['id'],error=traceback.format_exc()))
            data=dict(error=rows[-1]['error'])
        assets.save_json(OUT/(rec['id']+'.json.gz'),data)
    assets.save_json(OUT/(town+'.json'),rows)
    print(town,len(rows),'errors',sum('error' in r for r in rows),flush=True)


@lru_cache(1)
def ego_lift():
    src=assets.PROJECT/'.sources/Bench2Drive/leaderboard/leaderboard/scenarios/route_scenario.py'
    method,=[n for n in ast.walk(ast.parse(src.read_bytes())) if isinstance(n,ast.FunctionDef)
             and n.name=='_spawn_ego_vehicle']
    lift,=[ast.literal_eval(n.value) for n in method.body if isinstance(n,ast.AugAssign)
           and ast.unparse(n.target)=='elevate_transform.location.z' and isinstance(n.op,ast.Add)]
    return lift


def junction_plan(all_routes=False):
    path=(assets.OUT/'index.json' if all_routes else assets.PROJECT/'logs/b2d-stock/plan.json')
    rows=json.loads(path.read_bytes())['routes']
    expected=220 if all_routes else 44
    if (len(rows)!=expected or len({r['id'] for r in rows})!=expected
            or len({r['scenario'] for r in rows})!=44
            or any(not r['id'].isascii() or not r['id'].isdigit() for r in rows)):
        raise ValueError('Unexpected junction export plan')
    return rows


def junction_worker(town,all_routes=False):
    """Load one offline Map. Reuse the original raw planner transforms without a GRP rebuild."""
    import carla
    import numpy as np
    sys.path[:0]=[str(assets.PROJECT/'python'),str(assets.SRC)]
    from agents.navigation.local_planner import RoadOption
    from math import degrees
    raw=(assets.XODR/(town+'.xodr')).read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    m=carla.Map(town,raw.decode('utf-8-sig'))
    del raw
    dest=assets.OUT/'junction_handoff'
    dest.mkdir(exist_ok=True)
    for row in junction_plan(all_routes):
        if row['town']!=town: continue
        assets.check_ram()
        rid=row['id']
        base=(OUT/(rid+'.json.gz')).read_bytes()
        if all_routes and (dest/(rid+'.json.gz')).is_file():
            # Preserve the already validated control set during expansion.
            prior=json.loads(gzip.decompress((dest/(rid+'.json.gz')).read_bytes()))
            if (prior.get('base_sha256')==hashlib.sha256(base).hexdigest()
                    and prior.get('town')==town and prior.get('xodr_sha256')==digest):
                print(town,rid,'verified',flush=True)
                continue
        with np.load(assets.OUT/'routes'/(rid+'.npz'),allow_pickle=False) as d:
            if digest!=str(d['xodr_sha256']) or str(d['town'])!=town or str(d['xml_sha256'])!=assets.XML_DIGEST:
                raise ValueError('Different input for '+rid)
            nodes=[(NS(transform=carla.Transform(carla.Location(*map(float,p[:3])),
                    carla.Rotation(pitch=degrees(p[8]),yaw=degrees(p[3])))),RoadOption(int(cmd)))
                   for p,cmd in zip(d['raw'],d['raw_command'])]
        data=build(m,dict(id=rid,nodes=nodes),handoff=True)
        if row['scenario'] in ('CrossingBicycleFlow','PriorityAtJunction'):
            from b2d_behavior_export import World,OUT as behavior
            import xml.etree.ElementTree as ET
            xml=ET.parse(assets.XML).find(f".//route[@id='{rid}']/scenarios/scenario")
            raw_cache=(behavior/(rid+'.json.gz')).read_bytes()
            cached=json.loads(gzip.decompress(raw_cache))
            # Run the actual scenario constructors with the corrected actor
            # lookup, leaving the original GRP stations and cache untouched.
            query=[(m.get_waypoint(w.transform.location),opt) for w,opt in nodes]
            graph=World(m,dict(id=rid,scenario=xml,nodes=query,anchors=dict(lights=cached['lights']))).build()
            if graph['digest']!=cached['digest']: raise ValueError('Scenario source mismatch')
            def freezers(node):
                if node[0]=='TrafficLightFreezer': yield node[1][0]
                for child in node[3]: yield from freezers(child)
            data['signal_commands']=list(freezers(graph['tree']))
            data['behavior_sha256']=hashlib.sha256(raw_cache).hexdigest()
        if row['scenario']=='ParkingExit':
            from b2d_behavior_export import wp
            import xml.etree.ElementTree as ET
            spec=ET.parse(assets.XML).find(f".//route[@id='{rid}']/scenarios/scenario")
            event=spec.find('trigger_point')
            direction=spec.find('direction').attrib['value']
            ref=m.get_waypoint(carla.Location(*(float(event.attrib[k]) for k in ('x','y','z'))))
            lane=ref.get_left_lane() if direction=='left' else ref.get_right_lane()
            front=lane.next(float(spec.find('front_vehicle_distance').attrib['value']))[0]
            back=lane.previous(float(spec.find('behind_vehicle_distance').attrib['value']))[0]
            data['parking']=dict(direction=direction,lanes=list(map(wp,(lane,front,back))))
        if row['scenario']=='VehicleOpensDoorTwoWays':
            from b2d_behavior_export import wp
            cache=assets.PROJECT/'docs/b2d_semantics/behavior_cache'/(rid+'.json.gz')
            spec=json.loads(gzip.decompress(cache.read_bytes()))
            location=carla.Location(*spec['actors'][1][1][:3])
            parked=m.get_waypoint(location,lane_type=carla.LaneType.Any)
            if not parked or parked.transform.location.distance(location)>parked.lane_width/2:
                raise ValueError('Cannot recover original parking lane '+rid)
            data['parked_wp']=wp(parked)
        data.update(base_sha256=hashlib.sha256(base).hexdigest(),town=town,xodr_sha256=digest)
        assets.save_json(dest/(rid+'.json.gz'),data)
        print(town,rid,len(data['junctions']),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--towns',nargs='+')
    parser.add_argument('--worker')
    parser.add_argument('--all-routes',action='store_true',
                        help='Use all 220 indexed routes with --junction-only (default: 44 captured routes)')
    export=parser.add_mutually_exclusive_group()
    export.add_argument('--junction-only',action='store_true')
    export.add_argument('--agent-only',action='store_true',
                        help='Extract original CDP navigation plans under the map job limits')
    export.add_argument('--flow-only',action='store_true',
                        help='Extract original CDP ActorFlow navigation plans under the same job limits')
    export.add_argument('--oncoming-only',action='store_true',
                        help='Export the native one-metre lane walks and two-metre agent plans')
    export.add_argument('--road-start-only',action='store_true',
                        help='Reproject BackgroundActivity starts with the source route elevation')
    export.add_argument('--parking-agent-only',action='store_true',
                        help='Extract ParkingCutIn native waypoints and planner transitions')
    export.add_argument('--bike-only',action='store_true',
                        help='Extract native side-lane bicycle plans and CrossingBicycleFlow spawns')
    export.add_argument('--tm-only',action='store_true',
                        help='Rebuild the original TM graph and landmark cache under the same job limits')
    args=parser.parse_args()
    if args.all_routes and not args.junction_only:
        parser.error('--all-routes requires --junction-only')
    if args.worker:
        if sys.stdin.readline().strip()!='go': raise RuntimeError('Missing job limits')
        if args.tm_only:
            from fleet_tm_prepare import compact
            compact(args.worker)
        elif args.agent_only:
            from decision_agent_paths import worker
            worker(args.worker)
        elif args.flow_only:
            from decision_flow_paths import worker
            worker(args.worker)
        elif args.oncoming_only:
            from decision_oncoming_paths import worker
            worker(args.worker)
        elif args.road_start_only:
            from decision_road_start import worker
            worker(args.worker)
        elif args.parking_agent_only:
            from decision_parking_paths import worker
            worker(args.worker)
        elif args.bike_only:
            from decision_bike_paths import worker
            worker(args.worker)
        elif args.junction_only:
            junction_worker(args.worker,all_routes=args.all_routes)
        else:
            assets.worker(args.worker,'b2d_sources_export',True)
        return
    OUT.mkdir(exist_ok=True)
    towns=sorted(p.name for p in (assets.OUT/'towns').iterdir() if (p/'complete.json').exists())
    for town in args.towns or towns:
        if town not in towns: raise ValueError(town)
        cap=min(assets.CAP,assets.check_ram()-6*assets.GIB)
        if cap < (1200 if town in ('Town12','Town13') else 500)*2**20:
            raise MemoryError('Insufficient map processing reserve')
        cmd=[str(assets.PROJECT/'.mapenv/python.exe'),'-B',str(Path(__file__).resolve()),'--worker',town]
        if args.junction_only: cmd.append('--junction-only')
        if args.all_routes: cmd.append('--all-routes')
        if args.tm_only: cmd.append('--tm-only')
        if args.agent_only: cmd.append('--agent-only')
        if args.flow_only: cmd.append('--flow-only')
        if args.oncoming_only: cmd.append('--oncoming-only')
        if args.road_start_only: cmd.append('--road-start-only')
        if args.parking_agent_only: cmd.append('--parking-agent-only')
        if args.bike_only: cmd.append('--bike-only')
        start=time.monotonic()
        child=subprocess.Popen(cmd,cwd=assets.PROJECT,stdin=subprocess.PIPE,
             env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
                      CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1'),
             creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS|subprocess.CREATE_NO_WINDOW)
        job=None
        try:
            lib,job=assets.place_in_job(child,cap)
            child.stdin.write(b'go\n')
            child.stdin.close()
            while child.poll() is None:
                assets.check_ram()
                if time.monotonic()-start>180: raise TimeoutError(town)
                time.sleep(.15)
            if child.returncode: raise RuntimeError(f'{town} failed {child.returncode}')
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            if job is not None: lib.CloseHandle(job)


if __name__=='__main__': main()
