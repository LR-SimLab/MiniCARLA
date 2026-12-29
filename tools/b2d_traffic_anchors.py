"""Extract Bench2Drive traffic anchors with offline LibCarla 0.9.15 on Win64.

Run from carla-lite with .mapenv/python.exe -B tools/b2d_traffic_anchors.py.
One worker at a time, hard commit cap, no server, render, trainer or RPC.
"""
import ast
import ctypes as ct
from ctypes import wintypes as wt
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / 'logs/b2d-coverage/official-c10a3a91/bench2drive_0.0.4_val.xml'
SOURCE = ROOT / '.sources/Bench2Drive/scenario_runner/srunner/scenarios/pedestrian_crossing.py'
OUTPUT = ROOT / 'docs/b2d_semantics/traffic_anchors.json'
GIB = 1024 ** 3
RESERVE = 6 * GIB
CAP = 2 * GIB


def check_ram():
    status = ct.create_string_buffer(64)  # MEMORYSTATUSEX
    ct.c_uint32.from_buffer(status).value = len(status)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
        raise ct.WinError()
    free = ct.c_uint64.from_buffer(status, 16).value
    if free < RESERVE:
        raise MemoryError('Available RAM below 6 GiB')
    return free


def place_in_job(process, cap, *, cpus=1, aggregate=False):
    # Only the worker can import LibCarla. It waits on stdin until containment.
    lib = ct.WinDLL('kernel32', use_last_error=True)
    lib.CreateJobObjectW.argtypes = [ct.c_void_p, wt.LPCWSTR]
    lib.CreateJobObjectW.restype = wt.HANDLE
    lib.SetInformationJobObject.argtypes = [wt.HANDLE, ct.c_int, ct.c_void_p, wt.DWORD]
    lib.AssignProcessToJobObject.argtypes = [wt.HANDLE, wt.HANDLE]
    lib.GetProcessAffinityMask.argtypes = [wt.HANDLE, ct.c_void_p, ct.c_void_p]
    lib.CloseHandle.argtypes = [wt.HANDLE]
    job = lib.CreateJobObjectW(None, None)
    if not job:
        raise ct.WinError(ct.get_last_error())
    try:
        allowed, system = ct.c_size_t(), ct.c_size_t()
        if not lib.GetProcessAffinityMask(process._handle, ct.byref(allowed), ct.byref(system)):
            raise ct.WinError(ct.get_last_error())
        if not allowed.value:
            raise RuntimeError('No allowed CPU')
        # Win64 JOBOBJECT_EXTENDED_LIMIT_INFORMATION, restricted CPU set, process
        # commit cap, kill on job close. No changes to system settings.
        info = ct.create_string_buffer(144)
        ct.c_uint32.from_buffer(info, 16).value = 0x10 | 0x100 | 0x2000
        mask = allowed.value
        chosen = 0
        if cpus < 1:
            raise ValueError("A job needs an available CPU")
        for _ in range(cpus):
            if not mask:raise ValueError("Insufficient CPUs in this affinity mask")
            bit = 1 << (mask.bit_length() - 1)
            chosen |= bit
            mask ^= bit
        ct.c_size_t.from_buffer(info, 48).value = chosen
        ct.c_size_t.from_buffer(info, 112).value = cap
        if aggregate:
            # JOB_OBJECT_LIMIT_JOB_MEMORY, also covering nested worker
            # processes. The limit at offset 112 applies to each process.
            ct.c_uint32.from_buffer(info, 16).value |= 0x200
            ct.c_size_t.from_buffer(info, 120).value = cap
        if not lib.SetInformationJobObject(job, 9, info, len(info)):
            raise ct.WinError(ct.get_last_error())
        if not lib.AssignProcessToJobObject(job, process._handle):
            raise ct.WinError(ct.get_last_error())
        return lib, job
    except BaseException:
        lib.CloseHandle(job)
        raise


def isolate(town):
    cap = min(CAP, check_ram() - RESERVE)
    if cap < (300 if town == 'Town01' else 1200) * 1024 ** 2:
        raise MemoryError('Insufficient headroom for offline map')
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='-1')
    cmd = [str(ROOT / '.mapenv/python.exe'), '-B', str(Path(__file__).resolve()), '--worker', town]
    child = subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW)
    job = None
    try:
        lib, job = place_in_job(child, cap)
        deadline = time.monotonic() + 75
        request = b'go\n'
        while True:
            check_ram()
            if time.monotonic() > deadline:
                raise TimeoutError(town)
            try:
                output, _ = child.communicate(request, timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                request = None
        if child.returncode:
            raise RuntimeError(f'{town} worker exited {child.returncode}')
        return json.loads(output.split(b'ANCHORS_JSON=', 1)[1].splitlines()[0])
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
        if job is not None:
            lib.CloseHandle(job)


def pedestrian_locator(carla):
    # Run the original waypoint-selection prefix, cutting the method exactly
    # before actor creation. No scenario imports, actor calls or map heuristics.
    tree = ast.parse(SOURCE.read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PedestrianCrossing')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_initialize_actors')
    stop = next(i for i, n in enumerate(fn.body) if isinstance(n, ast.For))
    if not isinstance(fn.body[stop-1], ast.While) or 'Sidewalk' not in ast.unparse(fn.body[stop-1]):
        raise RuntimeError('Unexpected geometry code in PedestrianCrossing')
    fn.body = fn.body[:stop] + ast.parse('return self._collision_wp, start_wp').body
    namespace = {'carla': carla}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])),
                 str(SOURCE), 'exec'), namespace)
    return namespace['_initialize_actors']


def xyz(loc):
    return [loc.x, loc.y, loc.z]


def radians(yaw):
    return math.radians((yaw + 180) % 360 - 180)


def extract(town):
    if sys.version_info[:2] != (3, 10) or version('carla') != '0.9.15':
        raise RuntimeError('Expected offline Python 3.10 with carla==0.9.15')
    import carla
    locate = pedestrian_locator(carla)
    data = (ROOT / f'data/xodr/{town}.xodr').read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != json.loads((ROOT / f'data/maps/{town}/map.json').read_text())['xodr_sha256']:
        raise ValueError('Map SHA mismatch')
    world_map = carla.Map(town, data.decode('utf-8-sig'))
    del data
    results = {}
    for route in ET.parse(XML).getroot().findall('route'):
        event = route.find('scenarios/scenario')
        if route.get('town') != town or event.get('type') not in ('HardBreakRoute', 'PedestrianCrossing'):
            continue
        row = {'town': town, 'scenario': event.get('type')}
        for label, point in [('start', route.find('waypoints/position')), ('trigger', event.find('trigger_point'))]:
            point_xyz = [float(point.get(k)) for k in 'xyz']
            wp = world_map.get_waypoint(carla.Location(*point_xyz))
            row[label+'_xyz'] = point_xyz
            row[label+'_lane_xyz'] = xyz(wp.transform.location)
            row[label+'_yaw'] = radians(wp.transform.rotation.yaw)
            row[label+'_lane'] = [wp.road_id, wp.section_id, wp.lane_id]
        row['trigger_xml_yaw'] = radians(float(point.get('yaw')))
        if row['scenario'] == 'PedestrianCrossing':
            collision, sidewalk = locate(SimpleNamespace(_reference_waypoint=wp), None)
            for label, waypoint in [('collision', collision), ('sidewalk', sidewalk)]:
                transform = waypoint.transform
                row[label+'_xyz'] = xyz(transform.location)
                row[label+'_yaw'] = radians(transform.rotation.yaw)
                row[label+'_pitch'] = radians(transform.rotation.pitch)
                row[label+'_roll'] = radians(transform.rotation.roll)
                row[label+'_lane'] = [waypoint.road_id, waypoint.section_id, waypoint.lane_id]
        c, s = math.cos(row['start_yaw']), math.sin(row['start_yaw'])
        for label in ('trigger', 'collision', 'sidewalk'):
            if label+'_xyz' not in row:
                continue
            dx, dy, _ = (a-b for a, b in zip(row[label+'_xyz'], row['start_xyz']))
            row[label+'_s'] = c*dx + s*dy
            row[label+'_d'] = -s*dx + c*dy
        results[route.get('id')] = row
    return {'xodr_sha256': sha, 'routes': results}


def main():
    if os.name != 'nt' or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError('Requires Win64 resource limits')
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        if sys.stdin.readline().strip() != 'go' or sys.argv[2] not in ('Town01', 'Town12'):
            raise RuntimeError('Invalid worker invocation')
        check_ram()
        print('ANCHORS_JSON=' + json.dumps(extract(sys.argv[2]), allow_nan=False))
        return
    if len(sys.argv) != 1:
        raise ValueError('Run without arguments')
    result = dict(carla='0.9.15', xml_sha256=hashlib.sha256(XML.read_bytes()).hexdigest(),
                  scenario_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  units='CARLA world metres, radians. s,d are planar forward/right projections from XML start using start lane yaw.',
                  xodr_sha256={}, routes={})
    for town in ('Town01', 'Town12'):
        data = isolate(town)
        result['xodr_sha256'][town] = data['xodr_sha256']
        result['routes'].update(data['routes'])
        print(town, len(data['routes']), 'routes', flush=True)
    rows = result['routes']
    if len(rows) != 10 or sum('collision_xyz' in row for row in rows.values()) != 5:
        raise ValueError('Expected five routes per scenario')
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for rid, row in rows.items():
        print(rid, *(f'{key}={v:.4f}' for key, v in row.items() if key.endswith(('_yaw', '_s', '_d'))))


if __name__ == '__main__':
    main()
