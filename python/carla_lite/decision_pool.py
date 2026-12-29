"""Process-isolated BenchWorld batches. No server, sensor, Torch or GPU.

One worker owns a disjoint set of worlds and calls their normal step()
in order. The pinned vehicle SDK has process-wide telemetry storage even in
the Release library. Never run two of its step calls concurrently in a process.
Only a command byte and acknowledgement cross the pipes on each normal step.
"""
from __future__ import annotations

from contextlib import ExitStack, suppress
import ctypes as ct
import json
import math
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
from queue import Empty, Queue, SimpleQueue
import subprocess
import sys
from threading import Thread
import time
import traceback
import weakref

import numpy as np
import psutil

from .decision_snapshot import (light_timing, metadata, signal_codes, snapshot,
                                speed_control, trigger_contacts, vehicle_signals)


_WORKER = ("-m", "carla_lite.decision_pool")


def _layout(n, capacity):
    """64-byte aligned arrays sharing one backing allocation."""
    specs = dict(state=(np.float32, 7), control=(np.float32, 3),
                 actors=(np.float32, capacity, 10), ids=(np.int64, capacity),
                 flags=(np.int32, capacity), signal_codes=(np.int32, capacity+1), limit=(np.float32,),
                 _actions=(np.float64, 3), _mask=(np.bool_,))
    specs.update(dict.fromkeys(("count", "index", "frame"), (np.int32,)))
    specs.update(dict.fromkeys(("active", "done", "collision", "changed", "reset"), (np.bool_,)))
    layout, offset = {}, 0
    for key, (dtype, *dims) in specs.items():
        shape = (n, *dims)
        size = math.prod(shape) * np.dtype(dtype).itemsize
        layout[key] = (slice(offset, offset + size), dtype, shape)
        offset += (size + 63) & ~63
    return layout, offset


def _arrays(layout, raw):
    return {k: raw[sl].view(dtype).reshape(shape) for k, (sl, dtype, shape) in layout.items()}


def _check_memory(reserve):
    if psutil.virtual_memory().available < reserve:
        raise MemoryError("Insufficient available RAM for the decision pool reserve")


def _check_local_memory(reserve):
    """Keep the per-step guard without enumerating detailed Windows VM stats."""
    if os.name != "nt":
        return _check_memory(reserve)
    # MEMORYSTATUSEX starts with two DWORDs, then seven 64-bit byte counts.
    # Read both available physical RAM and available commit in one call.
    status = (ct.c_uint64 * 8)()
    status[0] = ct.sizeof(status)
    if not ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(status)):
        raise ct.WinError()
    if min(status[2], status[4]) < reserve:
        raise MemoryError("Insufficient available RAM or commit for local world")


def _partition(routes, workers, towns=None):
    """Keep local map objects hot while mapping all results to caller indices."""
    n = len(routes)
    balanced = tuple(tuple(range(n*i//workers, n*(i+1)//workers)) for i in range(workers))
    if workers == 1 or workers == n or len(set(routes)) == 1:
        return balanced
    if towns is None:
        from .b2d_map_assets import coverage, ROOT
        if not (ROOT / "index.json").is_file():
            return balanced
        towns = {r["id"]: r["town"] for r in coverage()["routes"]}
    if any(k not in towns for k in routes):
        return balanced
    def cost(parts):
        return (sum(len({towns[routes[i]] for i in part}) for part in parts),
                sum(len({routes[i] for i in part}) for part in parts))
    order = sorted(range(n), key=lambda i: (towns[routes[i]], routes[i]))
    by_town = tuple(tuple(sorted(order[n*i//workers:n*(i+1)//workers])) for i in range(workers))
    return by_town if cost(by_town) < cost(balanced) else balanced


def _advance(hosts, data, reset, rows=None):
    """The caller's rows live in shared memory. Fancy indexing would copy them."""
    if rows is None:
        rows = range(len(hosts))
    for i, host in zip(rows, hosts, strict=True):
        data["changed"][i] = False
        data["reset"][i] = False
        if reset:
            if not data["_mask"][i]:
                continue
            output = host.reset(control=data["_actions"][i])
            data["control"][i] = 0
        else:
            if data["done"][i] or not data["_mask"][i]:
                continue
            output = host.step(data["_actions"][i])
            data["control"][i] = host.world.last_control[:3]
        data["state"][i] = output["state"]
        data["frame"][i] = output["frame"]
        data["index"][i] = output["route_index"]
        data["limit"][i] = host.limit_kmh / 3.6
        data["active"][i] = output["active"]
        data["collision"][i] = bool(output["hits"])
        data["done"][i] = bool(output["hits"] or output["reason"])
        data["count"][i] = snapshot(host, data["actors"][i], data["ids"][i], data["flags"][i])
        signal_codes(host, data["signal_codes"][i])
        data["changed"][i] = True
        data["reset"][i] = reset


def _info(host):
    from .decision_actor_geometry import enrich
    f = host.output
    parked=getattr(host,"parked",None)
    occupancy=getattr(getattr(host,"clock",None),"stop_occupancy",None)
    timers=getattr(getattr(host,"clock",None),"stop_timers",None)
    physics=getattr(host.world,"physics",None)
    bones=None
    if getattr(physics,"wheel_bone_models",0):
        from .decision_wheel_bones import snapshot as bone_snapshot
        poses=bone_snapshot(physics)
        if poses is not None:
            bones=[dict(center_m=[float(a)*.01 for a in row[:3]],radius_m=float(row[3])*.01,
                        rotation_deg=float(row[4]),steer_deg=float(row[5]),jounce_m=float(row[6])*.01)
                   for row in poses]
    return dict(route_id=host.assets.id, gaps=f["gaps"], hits=f["hits"], reason=f["reason"],
                frame=f["frame"], light_timing=light_timing(host),
                vehicle_signals=vehicle_signals(host), speed_control=speed_control(host),
                stop_occupancy=occupancy() if occupancy else None,
                stop_timers=timers() if timers else None, trigger_contacts=trigger_contacts(host),
                ego_wheel_bones=bones,
                tm_unregistered=list(getattr(getattr(host,"traffic",None),"unregister_events",())),
                origin_cm=getattr(host.world,"origin_cm",(0,0,0)),
                parked=parked.details(host.frame) if parked is not None else [],
                infractions=f["infractions"], actors=enrich(host, metadata(host)))


def _json(item):
    if isinstance(item, np.generic):
        return item.item()
    if isinstance(item, os.PathLike):
        return os.fspath(item)
    raise TypeError(f"Unsupported decision pool argument {type(item).__name__}")


def _wine_command(env):
    """Opt in to Win64 physics workers with a Linux CUDA parent."""
    python=env.get("CARLA_LITE_WINE_PYTHON")
    if not python or sys.platform!="linux":
        return None
    path=env.get("CARLA_LITE_WINE_PYTHONPATH")
    loader=env.get("WINELOADER")
    if not path or not loader:
        raise ValueError("Wine workers require WINELOADER and CARLA_LITE_WINE_PYTHONPATH")
    env["PYTHONPATH"]=path
    return [loader,python]


def _wine_shm(name):
    if (not isinstance(name,str) or not name.startswith("psm_") or not name[4:]
            or any(c not in "0123456789abcdefABCDEF" for c in name[4:])):
        raise ValueError("Invalid POSIX shared memory name for Wine")
    return Path("Z:/dev/shm")/name


def _attach(stack, name, size, *, wine_shm=False):
    # The creating process exclusively owns unlink(). Older POSIX interpreters
    # track even a non-owner attachment, so on Linux map the same object directly.
    if wine_shm:
        # A Win32 named section is not the parent's POSIX shared memory.
        # Map the same tmpfs inode through Wine. Parent owns unlink().
        path=_wine_shm(name)
        if os.name!="nt" or path.stat().st_size!=size:
            raise ValueError("Incorrect Wine shared memory mapping")
        return np.memmap(path, mode="r+", dtype=np.uint8, shape=(size,))
    if os.name == "nt":
        block = SharedMemory(name=name)
    elif sys.version_info >= (3, 13):
        block = SharedMemory(name=name, track=False)
    else:
        return np.memmap(Path("/dev/shm") / name, mode="r+", dtype=np.uint8, shape=(size,))
    stack.callback(block.close)
    return np.ndarray((size,), np.uint8, buffer=block.buf)


def _worker_cpus():
    """Return the effective affinity of this worker's simulation thread."""
    if os.name != "nt":
        return psutil.Process().cpu_affinity()
    import ctypes as ct
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    # GROUP_AFFINITY is KAFFINITY, WORD Group, WORD Reserved[3].
    group = ct.create_string_buffer(ct.sizeof(ct.c_size_t)+8)
    query = kernel.GetThreadGroupAffinity
    query.argtypes = [ct.c_void_p,ct.c_void_p]
    if not query(ct.c_void_p(-2),group):  # GetCurrentThread pseudohandle
        raise ct.WinError(ct.get_last_error())
    mask = ct.c_size_t.from_buffer(group).value
    return [i for i in range(mask.bit_length()) if mask & (1 << i)]


def _pin_worker(proc, cpu):
    proc.cpu_affinity([cpu])
    if os.name == "nt" and proc.cpu_affinity() != [cpu]:
        # JOB_OBJECT_LIMIT_AFFINITY can preserve the job's whole CPU mask
        # even after a successful process call. Narrow this thread within
        # that mask. This never expands the job's allowed processor set.
        import ctypes as ct
        if cpu not in proc.cpu_affinity() or not 0 <= cpu < 8*ct.sizeof(ct.c_size_t):
            raise RuntimeError("Requested CPU is unavailable in this job")
        apply = ct.WinDLL("kernel32",use_last_error=True).SetThreadAffinityMask
        apply.argtypes = [ct.c_void_p,ct.c_size_t]
        apply.restype = ct.c_size_t
        if not apply(ct.c_void_p(-2),1 << cpu):
            raise ct.WinError(ct.get_last_error())
    if _worker_cpus() != [cpu]:
        raise RuntimeError(f"Simulation thread did not bind to CPU {cpu}")


def _worker(factory=None):
    # Reserve stdout for the protocol even if an underlying native DLL prints.
    with os.fdopen(os.dup(1), "wb", buffering=0) as reply:
        os.dup2(2, 1)
        try:
            config = json.loads(sys.stdin.buffer.readline())
            proc = psutil.Process()
            _pin_worker(proc,config["cpu"])
            proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else max(proc.nice(), 10))
            if "torch" in sys.modules:
                raise RuntimeError("Unexpected Torch dependency in a physics worker")
            sys.modules["torch"] = None  # Reject even a lazy import during a later scene tick.
            if factory is None:
                from .bench_world import BenchWorld
                factory = BenchWorld.physical_route
            layout, size = _layout(config["n"], config["capacity"])
            with ExitStack() as stack:
                raw = _attach(stack, config["name"], size, wine_shm=config.get("wine_shm",False))
                rows = tuple(config["rows"])
                data = _arrays(layout, raw)
                hosts = [None]*len(config["routes"])
                options = config["options"]
                if options.get("initial_models"):
                    options["initial_models"] = {int(k): v for k, v in options["initial_models"].items()}
                # Group construction only: the tiny decoded scene caches
                # can serve every duplicate even if the caller interleaves
                # towns. Run ticks and publish results in the original order.
                for index,(route,seed,ticks,previous) in sorted(
                        enumerate(config["routes"]), key=lambda row: row[1][0]):
                    _check_memory(config["reserve"])
                    opt=options if previous is None else dict(options,previous_origin_cm=tuple(previous))
                    hosts[index]=stack.enter_context(factory(route, seed=seed, setup_ticks=ticks, **opt))
                _check_memory(config["reserve"])
                reply.write(b"ok\n")
                while True:
                    op = sys.stdin.buffer.read(1)
                    if not op or op == b"q":
                        break
                    if op == b"i":
                        payload = json.dumps([_info(h) for h in hosts], default=_json, allow_nan=False)
                        reply.write(payload.encode() + b"\n")
                    elif op in (b"r", b"s"):
                        _advance(hosts, data, op == b"r", rows)
                        reply.write(b"ok\n")
                    else:
                        raise ValueError("Unknown decision pool request")
        except Exception:
            reply.write(json.dumps({"error": traceback.format_exc()}).encode() + b"\n")


def _reader(proc, shard, payload):
    try:
        # A large initial registry may exceed a pipe buffer. Keep startup
        # writes under the same parent-side timeout as scene construction.
        proc.stdin.write(payload)
        proc.stdin.flush()
        for line in proc.stdout:
            shard.publish(line)
    except OSError as e:
        shard.publish(json.dumps(dict(error=str(e))).encode())
    finally:
        shard.publish(None)


class _Shard:
    def __init__(self, config):
        self.rows = config["rows"]
        self.start = self.rows[0]
        self.queue = Queue()
        self.destination = None
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(Path(__file__).resolve().parents[1]),
                                                         os.environ.get("PYTHONPATH", ""))),
                   CUDA_VISIBLE_DEVICES="-1", OMP_THREAD_LIMIT="1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUTF8="1")
        if (Path(__file__).resolve().parents[2]/"build-physx-decision/Release/lite_tm.dll").is_file():
            env.setdefault("CARLA_LITE_DECISION_TM","1")
        # An explicit module entrypoint avoids importing the caller's training
        # program, unlike multiprocessing's default Windows spawn bootstrap.
        executable = sys.executable
        if os.name == "nt" and sys.base_prefix != sys.prefix:
            # Same redirection as multiprocessing.popen_spawn_win32. Killing a
            # venv launcher on timeout must not leave its actual worker alive.
            executable = sys._base_executable
            env["__PYVENV_LAUNCHER__"] = sys.executable
        flags = (subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS) if os.name=="nt" else 0
        command=_wine_command(env)
        if command:
            _wine_shm(config["name"])
            config=dict(config,wine_shm=True)
        payload = json.dumps(config, default=_json, allow_nan=False).encode() + b"\n"
        self.process = subprocess.Popen([*(command or [executable]), "-B", *_WORKER], env=env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        creationflags=flags)
        self.reader = Thread(target=_reader, args=(self.process, self, payload), daemon=True)
        try:
            self.reader.start()
        except BaseException:
            self.close(True)
            raise

    def publish(self, line):
        # The single caller sets the destination before sending a command,
        # and cannot change it until the corresponding reply is consumed.
        destination = self.destination
        if destination is None:
            self.queue.put(line)
        else:
            queue, worker = destination
            queue.put((worker, line))

    def send(self, op):
        self.process.stdin.write(op)
        self.process.stdin.flush()

    def wait(self, deadline, reserve):
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Decision worker {self.start} timed out")
            try:
                line = self.queue.get(timeout=min(remaining, .1))
                break
            except Empty:
                _check_memory(reserve)
        return self.decode(line)

    def decode(self, line):
        if not line:
            raise RuntimeError(f"Decision worker {self.start} exited, status {self.process.poll()}")
        if line == b"ok\n":
            return None
        result = json.loads(line)
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(f"Decision worker {self.start} failed\n{result['error']}")
        return result

    def close(self, force):
        p = self.process
        try:
            if not force and p.poll() is None:
                self.send(b"q")
                p.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            if p.poll() is None:
                p.kill()
            p.wait()
            if self.reader.ident is not None:
                self.reader.join()
            with suppress(BrokenPipeError):
                p.stdin.close()
            p.stdout.close()


def _integer(value, low, high, key):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
            or not low <= int(value) <= high):
        raise ValueError(f"Expected {key} integer in [{low}, {high}]")
    return int(value)


def _series(values, n, high, key):
    if values is None:
        return [0] * n
    values = list(values)
    if len(values) != n:
        raise ValueError(f"Expected {n} {key} values")
    return [_integer(v, 0, high, key) for v in values]


class DecisionPool:
    """CPU worlds with batch or independent shard steps. Use one caller.

    Steer, throttle, brake arrays have shape [worlds, 3]. reset(controls=...)
    stages the first action. step(actions) consumes the previously staged action
    and stages new ones, just like BenchWorld.step. Every call returns the same
    read-only shared views. Copy only history that must survive the next call.
    Any worker failure invalidates the batch. Input validation is non-mutating.

    After reset(), submit actions independently to each process. recv()
    returns whichever worker finished first. Read only that worker's rows
    in view until its next submission. Drain pending before a batch call.
    """

    def __init__(self, route_ids, *, workers=1, capacity=192, seeds=None, setup_ticks=None,
                 previous_origins_cm=None, route_costs=None,
                 host_options=None, timeout=90., reserve_gib=6., in_process=False,
                 startup_parallelism=1):
        if isinstance(route_ids, (str, bytes)):
            raise ValueError("Provide a sequence of route IDs")
        routes = tuple(str(r) for r in route_ids)
        if not routes or any(not r.isascii() or not r.isdecimal() for r in routes):
            raise ValueError("Expected nonempty numeric route IDs")
        self.route_ids = routes
        n = self.num_envs = len(routes)
        if type(in_process) is not bool:
            raise TypeError("in_process must be a bool")
        if in_process and n != 1:
            raise ValueError("in_process requires a single route")
        cpus = psutil.Process().cpu_affinity()
        self.workers = _integer(workers, 1, min(n, len(cpus)), "workers")
        startup = min(self.workers, _integer(startup_parallelism, 1, 64, "startup_parallelism"))
        self.capacity = _integer(capacity, 1, 2**31-1, "capacity")
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Expected positive finite timeout")
        if not math.isfinite(reserve_gib) or reserve_gib < 0:
            raise ValueError("Expected nonnegative finite memory reserve")
        self.reserve = int(reserve_gib * 2**30)
        origins=[None]*n
        if previous_origins_cm is not None:
            pos=np.asarray(previous_origins_cm)
            if (pos.shape!=(n,3) or pos.dtype.kind not in "iu" or np.any(pos>2**24)
                    or np.any(pos<-(2**24)) or pos[:,2].any()):
                raise ValueError("Expected [N,3] integer world origins in centimetres with Z=0")
            origins=pos.tolist()
        specs = list(zip(routes, _series(seeds, n, 2**32-1, "seeds"),
                         _series(setup_ticks, n, 100, "setup_ticks"),origins))
        options = dict(host_options or {})
        self.decision_timing = bool(options.get("decision_timing"))
        if options.keys() & {"seed", "world", "route_id", "setup_ticks", "previous_origin_cm"}:
            raise ValueError("Dedicated route, seed or setup arguments conflict with host_options")
        if route_costs is None:
            self.worker_rows = _partition(routes, self.workers)
        else:
            from .decision_balance import balanced_rows
            # Reassign only unconstructed worlds. Caller indices, seeds,
            # reset masks and prior origins remain attached to each row.
            self.worker_rows = balanced_rows(routes, self.workers, route_costs)
        layout, self.nbytes = _layout(n, self.capacity)
        _check_memory(self.reserve + self.nbytes)
        # A container's tmpfs limit can be far lower than system RAM. A
        # successful shm_open alone does not prevent a SIGBUS at first write.
        if not in_process and sys.platform.startswith("linux") and psutil.disk_usage("/dev/shm").free < self.nbytes:
            raise MemoryError("Insufficient /dev/shm for the decision batch")
        self._shards = []
        self._pending = {}
        self._completed = SimpleQueue()
        self._next_guard = 0.
        self._selectors = tuple(
            slice(rows[0], rows[-1]+1) if rows[-1]-rows[0]+1 == len(rows)
            and all(j==rows[0]+i for i,j in enumerate(rows))
            else np.asarray(rows, dtype=np.intp) for rows in self.worker_rows)
        self._ready = False
        self.closed = False
        self._local_host = self._local_data = None
        self._stack = ExitStack()
        self._block = None if in_process else SharedMemory(create=True, size=self.nbytes)
        try:
            if in_process:
                from .bench_world import BenchWorld
                raw = np.zeros(self.nbytes, np.uint8)
                self._local_data = _arrays(layout, raw)
                route, seed, ticks, previous = specs[0]
                if previous is not None:
                    options["previous_origin_cm"] = tuple(previous)
                self._local_host = self._stack.enter_context(
                    BenchWorld.physical_route(route, seed=seed, setup_ticks=ticks, **options))
                _check_memory(self.reserve)
            else:
                raw = np.ndarray((self.nbytes,), np.uint8, buffer=self._block.buf)
                # External NumPy views may outlive the pool. Keep their mapping valid.
                weakref.finalize(raw, self._block.close)
            self.view = _arrays(layout, raw)
            self._actions = self.view.pop("_actions")
            self._mask = self.view.pop("_mask")
            for a in self.view.values():
                a.setflags(write=False)
            if in_process:
                return
            # Serial by default. With ample RAM, launch a bounded group at a
            # time. Wait for the entire group before starting another.
            for i, rows in enumerate(self.worker_rows):
                _check_memory(self.reserve)
                shard = _Shard(dict(name=self._block.name, n=n, capacity=self.capacity, rows=rows,
                                    cpu=cpus[i], reserve=self.reserve,
                                    routes=[specs[j] for j in rows], options=options))
                self._shards.append(shard)
                if (i+1)%startup == 0 or i+1 == self.workers:
                    deadline = time.monotonic()+self.timeout
                    for pending in self._shards[i-i%startup:]:
                        pending.wait(deadline, self.reserve)
        except BaseException:
            self._shutdown(True)
            raise

    @property
    def pids(self):
        return tuple(w.process.pid for w in self._shards)

    def _require(self, ready=True, *, independent=False):
        if self.closed:
            raise RuntimeError("Decision pool is closed")
        if ready and not self._ready:
            raise RuntimeError("Reset all environments before stepping")
        if independent:
            if self._local_host is not None:
                raise RuntimeError("Asynchronous steps require worker processes")
        elif self._pending:
            raise RuntimeError("Drain pending workers before a synchronous call")

    @property
    def pending(self):
        """Workers whose latest submission has not yet been received."""
        return frozenset(self._pending)

    def _guard(self, now):
        # A high-throughput loop may submit thousands of times per second.
        # Retain periodic checks even if all the queue reads are nonblocking.
        if now >= self._next_guard:
            _check_memory(self.reserve)
            self._next_guard = now + .05
        if self._pending and now >= min(self._pending.values()):
            late = min(self._pending, key=self._pending.get)
            raise TimeoutError(f"Decision worker {late} timed out")

    def _submit(self, worker, op, actions, mask):
        self._require(independent=True)
        worker = _integer(worker, 0, self.workers-1, "worker")
        if worker in self._pending:
            raise RuntimeError(f"Worker {worker} already has a pending request")
        n = len(self.worker_rows[worker])
        if mask is not None:
            mask = np.asarray(mask)
            if mask.dtype != np.bool_ or mask.shape != (n,):
                raise ValueError("Expected bool mask for this worker")
        if op == b"s":
            actions = self._controls(actions, n)
        try:
            now = time.monotonic()
            self._guard(now)
            sel = self._selectors[worker]
            self._mask[sel] = True if mask is None else mask
            self._actions[sel] = actions
            shard = self._shards[worker]
            self._pending[worker] = now + self.timeout
            shard.destination = (self._completed, worker)
            shard.send(op)
        except BaseException:
            self._shutdown(True)
            raise

    def submit(self, worker, actions, mask=None):
        """Queue one step in worker_rows[worker] order, with local [k,3] actions."""
        self._submit(worker, b"s", actions, mask)

    def submit_reset(self, worker, mask=None):
        """Reset all or selected rows on one worker, staging zero controls."""
        self._submit(worker, b"r", 0., mask)

    def recv(self, timeout=None):
        """Return one completed worker index or None when idle or poll expires.

        timeout is in seconds. Zero polls once. A short poll timeout leaves
        requests live and cannot extend the per-request deadline.
        """
        self._require(independent=True)
        if timeout is not None:
            timeout = float(timeout)
            if not math.isfinite(timeout) or timeout < 0:
                raise ValueError("Expected nonnegative finite poll timeout")
        if not self._pending:
            return None
        try:
            now = time.monotonic()
            poll_end = math.inf if timeout is None else now + timeout
            deadline = min(self._pending.values())
            while True:
                self._guard(now)
                try:
                    worker, line = self._completed.get_nowait()
                except Empty:
                    if now >= poll_end:
                        return None
                    try:
                        worker, line = self._completed.get(
                            timeout=min(deadline-now, poll_end-now, .05))
                    except Empty:
                        now = time.monotonic()
                        continue
                    self._guard(time.monotonic())
                shard = self._shards[worker]
                shard.destination = None
                if shard.decode(line) is not None or worker not in self._pending:
                    raise RuntimeError("Unexpected asynchronous worker reply")
                del self._pending[worker]
                return worker
        except BaseException:
            self._shutdown(True)
            raise

    def _request(self, op):
        try:
            if self._local_host is not None:
                _check_local_memory(self.reserve)
                if op == b"i":
                    payload = json.dumps([_info(self._local_host)], default=_json, allow_nan=False)
                    return [json.loads(payload)]
                _advance((self._local_host,), self._local_data, op == b"r")
                return
            _check_memory(self.reserve)
            deadline = time.monotonic() + self.timeout
            for shard in self._shards:
                shard.send(op)
            result = [s.wait(deadline, self.reserve) for s in self._shards]
            _check_memory(self.reserve)
            return result
        except BaseException:
            self._shutdown(True)
            raise

    @staticmethod
    def _controls(controls, n):
        a = np.asarray(controls)
        if a.shape != (n, 3) or a.dtype.kind not in "iuf":
            raise ValueError("Expected finite [N,3] steer [-1,1], throttle/brake [0,1]")
        if n <= 4:
            # Avoid several array reductions per tiny asynchronous submission.
            valid = all(-1 <= s <= 1 and 0 <= t <= 1 and 0 <= b <= 1
                        for s, t, b in a.tolist())
        else:
            valid = (np.isfinite(a).all() and not (a > 1).any() and
                     not (a[:, 0] < -1).any() and not (a[:, 1:] < 0).any())
        if not valid:
            raise ValueError("Expected finite [N,3] steer [-1,1], throttle/brake [0,1]")
        return a

    def _stage(self, controls):
        self._actions[:] = self._controls(controls, self.num_envs)

    def reset(self, mask=None, controls=None):
        self._require(False)
        if self.decision_timing and controls is not None:
            raise ValueError("With decision timing the first action belongs in step()")
        if mask is None:
            self._mask.fill(True)
        else:
            m = np.asarray(mask)
            if m.dtype != np.bool_ or m.shape != (self.num_envs,):
                raise ValueError("Expected bool mask [N]")
            if not self._ready and not m.all():
                raise ValueError("First reset must initialize all rows")
            self._mask[:] = m
        if controls is None:
            self._actions.fill(0)
        else:
            self._stage(controls)
        self._request(b"r")
        self._ready = True
        return self.view

    def step(self, actions, mask=None):
        self._require()
        if mask is None:
            self._mask.fill(True)
        else:
            m=np.asarray(mask)
            if m.dtype!=np.bool_ or m.shape!=(self.num_envs,):
                raise ValueError("Expected bool mask [N]")
            self._mask[:]=m
        self._stage(actions)
        self._request(b"s")
        return self.view

    def details(self):
        """Return current per-world diagnostics, including light_timing by stop-line UID."""
        return self.info()

    def info(self):
        """Return fresh actor metadata and original event records only on demand."""
        self._require()
        records = [None] * self.num_envs
        for rows, part in zip(self.worker_rows, self._request(b"i"), strict=True):
            for j, record in zip(rows, part, strict=True):
                records[j] = record
        for r in records:
            r["actors"] = {int(k): v for k, v in r["actors"].items()}
            r["light_timing"] = {int(k): v for k, v in r["light_timing"].items()}
            r["vehicle_signals"] = {int(k): v for k, v in r["vehicle_signals"].items()}
            for field in ("gaps", "hits", "infractions"):
                r[field] = tuple(r[field])
        return records

    def _shutdown(self, force):
        if self.closed:
            return
        self.closed = True
        try:
            with ExitStack() as stack:
                stack.callback(self._stack.close)
                for w in self._shards:
                    stack.callback(w.close, force)
        finally:
            self._shards.clear()
            self._pending.clear()
            self._local_host = self._local_data = None
            if self._block is not None:
                self._block.unlink()
            self._actions = self._mask = self.view = None

    def close(self):
        self._shutdown(False)

    def __enter__(self):
        self._require(False)
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    _worker()
