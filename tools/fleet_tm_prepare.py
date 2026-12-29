"""Offline rebuild of CARLA 0.9.15 TM maps. Use .mapenv/python.exe."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
import struct

ROOT=Path(__file__).resolve().parents[1]
TM=ROOT/'.sources/carla/LibCarla/source/carla/trafficmanager'
CACHE=Path.home()/'carlaCache/0.9.15/Carla/Maps/TM/Town01.bin'
XODR=ROOT/'data/xodr/Town01.xodr'
OUTPUT=ROOT/'data/b2d-map-assets/towns/Town01/tm_graph.json'
MAPS=ROOT/'.sources/server/WindowsNoEditor/CarlaUE4/Content/Carla/Maps'
HASH={'CachedSimpleWaypoint.cpp':'e4743b85b3f9edea59349950782c7dca414461511cea6f9e3f3e22ecdd348094',
      'InMemoryMap.cpp':'151b12ba634be638df86e310970059fc5ebd45301f2528a62143d3f65b10c9e1',
      'LocalizationStage.cpp':'0e16f60ee5749b485a77d9553ff48fdeac75d0dd8e0a3ebbf2af07eb97cb9b7e',
      'Town01.bin':'310de44ae411b0c957a7b6dec0bf34210ce633726c1b36e2425e8d78dad9bea1',
      'Town01.xodr':'97a7f6ac67812567e5c8ee0599cd823b23f80f30f3f97c502212e38b72e2b709'}


COMPACT_HASH=dict(HASH,**{'Constants.h':'76324d5af981e19acbf95c2858fef1113879aed3f7276779b15d13a09e92a2d7'})


def checked(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=COMPACT_HASH[path.name]:
        raise ValueError(f'Unexpected CARLA source or cache {path}')
    return raw


def _rows(raw):
    # Read exactly the serialized fields, including the two variable-length
    # arrays. ReadValue<T> performs unaligned memcpy without struct padding.
    source=checked(TM/'CachedSimpleWaypoint.cpp').decode('utf8')
    reader=source.split('void CachedSimpleWaypoint::Read(const std::vector<uint8_t>& content',1)[1]
    fields=re.findall(r'ReadValue<([^>]+)>\(content, start, (?:this->)?(\w+)\);',reader)
    formats={'uint64_t':'Q','uint32_t':'I','int32_t':'i','uint16_t':'H','uint8_t':'B','bool':'?','float':'f'}
    offset=0
    def take(typename,count=1):
        nonlocal offset
        layout=struct.Struct('<'+str(count)+formats[typename])
        data=layout.unpack_from(raw,offset)
        offset+=layout.size
        return data
    total,=take('uint32_t')
    for _ in range(total):
        record={}
        for typ,name in fields:
            if name=='id':
                direction='next' if 'total_previous' not in record else 'previous'
                record[direction]=take(typ,record['total_'+direction])
            else:
                record[name],=take(typ)
        yield record
    if offset!=len(raw): raise ValueError('Mismatched TM binary layout')


def decode(raw):
    return list(_rows(raw))


def compact(town,binary=None,output=None):
    """Read serialized nodes twice to avoid building a second Town12 map in Python."""
    import sys
    sys.path.insert(0,str(ROOT/'python'))
    from carla_lite.b2d_tm_maps import BIN_HASH
    from fetch_maps import SHA256
    if version('carla')!='0.9.15': raise RuntimeError('Use .mapenv Python')
    import carla
    import numpy as np
    checked(TM/'InMemoryMap.cpp')
    checked(TM/'LocalizationStage.cpp')
    filename=town+'.bin'
    if binary is None:
        binary=next(p for p in (MAPS/'TM'/filename,MAPS/town/'TM'/filename,CACHE.with_name(filename),
                                ROOT/'logs/decision/tm-input'/filename)
                    if p.is_file())
    raw=binary.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BIN_HASH[town]: raise ValueError(binary)
    ids={}
    n,nxt,prev=0,1,1
    for n,r in enumerate(_rows(raw),1):
        ids.setdefault(r['waypoint_id'],n-1)
        nxt=max(nxt,len(r['next']))
        prev=max(prev,len(r['previous']))
    xodr=XODR.with_name(town+'.xodr').read_bytes()
    if hashlib.sha256(xodr).hexdigest()!=SHA256[town]: raise ValueError(town)
    m=carla.Map(town,xodr.decode('utf-8-sig'))
    del xodr
    # GetAllLandmarksInDistance walks all reachable lanes, even beyond the
    # steering buffer. Keep the returned along-lane distance and signal pose.
    from array import array
    detection=float(re.search(rb'LANDMARK_DETECTION_TIME = ([\d.]+)f;',checked(TM/'Constants.h'))[1])
    radius=100.
    starts=np.zeros(n+1,dtype=np.int64)
    signs=array('d')
    fields=[('waypoint_id','<u8'),('road_id','<u4'),('section_id','<u4'),('lane_id','<i4'),
            ('s','<f4'),('lane_width','<f4'),('xyz','<f4',(3,)),('yaw_deg','<f4'),('pitch_deg','<f4'),('roll_deg','<f4'),
            ('junction_id','<i4'),('is_junction','?'),('total_next','<u2'),('total_previous','<u2'),
            ('next','<i4',(nxt,)),('previous','<i4',(prev,)),('geodesic_grid_id','<i4'),
            ('road_option','u1'),('next_left_waypoint','<i4'),('next_right_waypoint','<i4')]
    output=output or OUTPUT.parent.parent/town/'tm_graph.npy'
    if output.suffix!='.npy':raise ValueError('Expected .npy')
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp=output.with_suffix('.tmp.npy')
    a=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.dtype(fields),shape=(n,))
    for i,r in enumerate(_rows(raw)):
        wp=m.get_waypoint_xodr(r['road_id'],r['lane_id'],r['s'])
        if wp is None:raise ValueError(f"Missing XODR waypoint {r['waypoint_id']}")
        t=wp.transform
        row=a[i]
        for key in ('next','previous'):
            edges=r.pop(key)
            row[key][:len(edges)]=[ids[j] for j in edges]
        for key in ('next_left_waypoint','next_right_waypoint'):
            other=r.pop(key)
            row[key]=ids[other] if other else -1
        for key,value in r.items():row[key]=value
        row['xyz']=(t.location.x,t.location.y,t.location.z)
        row['lane_width']=wp.lane_width
        row['yaw_deg'],row['pitch_deg'],row['roll_deg']=t.rotation.yaw,t.rotation.pitch,t.rotation.roll
        row['junction_id']=wp.junction_id if wp.is_junction else -1
        for sign in wp.get_landmarks(radius,False):
            if sign.type not in ('1000001','205','206','274'): continue
            p=sign.waypoint.transform.location
            signs.extend((sign.distance,p.x,p.y,p.z,int(sign.type),sign.value if sign.type=='274' else 0.))
        starts[i+1]=len(signs)//6
    a.flush()
    del row,a,m
    tmp.replace(output)
    landmarks=output.with_suffix('.landmarks.npz')
    with tmp.open('wb') as f:
        np.savez(f,starts=starts,rows=np.frombuffer(signs,dtype=np.float64).reshape(-1,6))
    tmp.replace(landmarks)
    metadata=dict(schema=2,town=town,source=BIN_HASH[town],xodr=SHA256[town],nodes=n,
                  landmark_sha256=hashlib.sha256(landmarks.read_bytes()).hexdigest(),
                  detection_s=detection,landmark_range_m=radius,
                  digest=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix('.meta.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    print(town,n,len(ids),output,flush=True)


def prepare(binary,output):
    if version('carla')!='0.9.15': raise RuntimeError('Use the offline 0.9.15 map environment')
    import carla
    checked(TM/'InMemoryMap.cpp')
    checked(TM/'LocalizationStage.cpp')
    records=decode(checked(binary))
    m=carla.Map('Town01',checked(XODR).decode('utf-8-sig'))
    # InMemoryMap::Load uses unordered_map::insert (first cached ID wins)
    # and GetWaypointXODR on the serialized float station, not generate_waypoints.
    ids={}
    for i,v in enumerate(records): ids.setdefault(v['waypoint_id'],i)
    for r in records:
        wp=m.get_waypoint_xodr(r['road_id'],r['lane_id'],r['s'])
        if wp is None: raise ValueError(f"Unresolved TM waypoint {r['waypoint_id']}")
        t=wp.transform
        r.update(xyz=[t.location.x,t.location.y,t.location.z],yaw_deg=t.rotation.yaw,
                 pitch_deg=t.rotation.pitch,roll_deg=t.rotation.roll,
                 junction_id=wp.junction_id if wp.is_junction else -1)
        for k in ('next','previous'): r[k]=[ids[i] for i in r[k]]
        for k in ('next_left_waypoint','next_right_waypoint'): r[k]=ids[r[k]] if r[k] else None
    data=dict(town='Town01',schema=1,sha256=HASH,nodes=records)
    output.parent.mkdir(exist_ok=True,parents=True)
    tmp=output.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,separators=(',',':')),encoding='utf8')
    tmp.replace(output)
    print('nodes',len(records),'edges',sum(len(r['next']) for r in records),'unique ids',len(ids))
    print(output)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--town',help='Write compact .npy from the original town TM binary')
    args=parser.parse_args()
    if args.town: compact(args.town,args.cache,args.output)
    else: prepare(args.cache or CACHE,args.output or OUTPUT)
