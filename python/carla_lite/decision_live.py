"""One dedicated stock CARLA world, same decision tensors as MiniCarla."""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys
from threading import Thread

import numpy as np

from .decision import DecisionEncoder, MiniCarla
from .decision_live_snapshot import LiveSnapshot
from .decision_pool import DecisionPool

ROOT=Path(__file__).resolve().parents[2]


class _Client:
    """Keep the stock client ABI and its Python dependencies out of CUDA."""
    def __init__(self,route,host,port,tm_port,python,timeout,suggest_pid):
        self.timeout=timeout
        b2d=ROOT/".sources/Bench2Drive"
        lib=ROOT/".sources/carla/PythonAPI/carla"
        env=dict(os.environ)
        paths=[ROOT/"python",ROOT/"tools",b2d/"leaderboard",b2d/"scenario_runner",lib]
        if (ROOT/".mapenv/b2d_deps").is_dir():
            paths.append(ROOT/".mapenv/b2d_deps")
        env.update(PYTHONPATH=os.pathsep.join(map(str,paths)),CUDA_VISIBLE_DEVICES="-1",
                   PYTHONNOUSERSITE="1",PYGAME_HIDE_SUPPORT_PROMPT="1",OPENBLAS_NUM_THREADS="1",
                   OMP_NUM_THREADS="1",LEADERBOARD_ROOT=str(b2d/"leaderboard"),
                   SCENARIO_RUNNER_ROOT=str(b2d/"scenario_runner"))
        cmd=[python,"-Bu",str(ROOT/"tools/decision_live_worker.py"),"--route",route,
             "--host",host,"--port",str(port),"--tm-port",str(tm_port)]
        if suggest_pid:
            cmd.append("--suggest-pid")
        self.proc=subprocess.Popen(cmd,env=env,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        self.responses=Queue()
        self.reader=Thread(target=self._read,daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.proc.stdout:
                self.responses.put(line)
        finally:
            self.responses.put(None)

    def send(self,op,**kw):
        self.proc.stdin.write(json.dumps(dict(op=op,**kw),allow_nan=False).encode()+b"\n")
        self.proc.stdin.flush()

    def call(self,op,**kw):
        self.send(op,**kw)
        try:
            line=self.responses.get(timeout=self.timeout)
        except Empty:
            raise TimeoutError(f"Live CARLA {op} timed out") from None
        if not line:
            raise RuntimeError(f"Live CARLA client exited during {op}: {self.proc.poll()}")
        r=json.loads(line)
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        p=self.proc
        try:
            if p.poll() is None:
                try:
                    self.send("close")
                except OSError:
                    pass
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        finally:
            self.reader.join(2)
            p.stdout.close()
            p.stdin.close()


class _LivePool:
    def __init__(self,route,capacity,static_radius,*client_options):
        self.snapshot=LiveSnapshot(route,capacity,static_radius=static_radius)
        self.view={k:v.view() for k,v in self.snapshot.view.items()}
        for v in self.view.values():
            v.setflags(write=False)
        self.frame=None
        self.meta={}
        assets=self.snapshot.assets
        self.spec=dict(id=route,town=assets.town,scenario=assets.scenario,
                       xodr=assets.summary["xodr_sha256"],
                       route_sha256=hashlib.sha256(assets.route.tobytes()).hexdigest(),
                       route=assets.route[:,:4].tolist())
        self.client=_Client(route,*client_options)

    @staticmethod
    def _enabled(mask):
        if mask is None:
            return True
        m=np.asarray(mask)
        if m.dtype!=np.bool_ or m.shape!=(1,):
            raise ValueError("Expected a one-element boolean mask")
        return bool(m[0])

    def _unchanged(self):
        if self.frame is None:
            raise RuntimeError("Reset the live world first")
        for k in ("changed","reset"):
            self.snapshot.view[k].fill(False)
        return self.view

    def _call(self,op,**payload):
        if self.client is None:
            raise RuntimeError("Live client closed")
        try:
            frame=self.client.call(op,**payload)
            if op=="reset":
                meta=frame["meta"]
                if (frame["i"]!=0 or meta["id"]!=self.spec["id"] or
                        meta["server_xodr_sha256"]!=self.spec["xodr"] or
                        meta["route_sha256"]!=self.spec["route_sha256"] or
                        meta["town"]!=self.spec["town"] or meta["scenario"]!=self.spec["scenario"] or
                        not meta["no_rendering_mode"] or meta["dt"]!=.05):
                    raise RuntimeError("CARLA scenario, timing or map mismatch")
                self.meta=meta
            elif frame["i"]!=self.frame["i"]+1:
                raise RuntimeError("Out-of-order live response")
            self.snapshot.pack(frame)
            self.frame=frame
            return self.view
        except BaseException:
            self.close()
            raise

    def reset(self,mask=None):
        if not self._enabled(mask):
            return self._unchanged()
        return self._call("reset",route_spec=self.spec)

    def step(self,actions,mask=None):
        if self.frame is None:
            raise RuntimeError("Reset before stepping")
        u=DecisionPool._controls(actions,1)
        if not self._enabled(mask) or self.view["done"][0]:
            return self._unchanged()
        return self._call("step",action=u[0].tolist())

    def info(self):
        if self.frame is None:
            raise RuntimeError("Reset before reading details")
        f=self.frame
        return [dict(route_id=self.spec["id"],frame=f["i"],carla_frame=f["frame"],
                     gaps=self.snapshot.gaps,hits=tuple(f["hits"]),reason=f["reason"],
                     infractions=tuple(f.get("infractions",[])),meta=self.meta,
                     actors={x["id"]:x for x in f["actors"]},lights=f["lights"])]

    def close(self):
        if self.client is not None:
            client,self.client=self.client,None
            client.close()


class LiveCarla(MiniCarla):
    """A dedicated synchronous CARLA server runs the original RouteScenario.

    A reset initializes real actors. step([[steer, throttle, brake]]) issues
    the caller's command before the scenario tree and world tick. Only the
    observation encoder and the static route atlas are shared with Mini.
    """
    backend="carla"

    def __init__(self,route_ids,*,host="127.0.0.1",port=2000,tm_port=8000,carla_python=None,
                 timeout=120.,device="cpu",capacity=192,channels=88,size=128,suggest_pid=False,
                 workers=1,seeds=None,**observation):
        if isinstance(route_ids,(str,bytes)):
            raise ValueError("Expected a list with one route")
        self.route_ids=tuple(map(str,route_ids))
        if len(self.route_ids)!=1 or workers!=1:
            raise ValueError("Use one live route per dedicated CARLA server")
        if seeds is not None and tuple(seeds)!=(0,):
            raise ValueError("Live comparison uses seed 0")
        if not math.isfinite(timeout) or timeout<=0 or port==tm_port:
            raise ValueError("Expected positive timeout and distinct server and TM ports")
        self.num_envs=1
        self.closed=self._needs_reset=False
        self._session=None
        python=carla_python or os.environ.get("CARLA_LIVE_PYTHON") or sys.executable
        self.encoder=DecisionEncoder(self.route_ids,device=device,capacity=capacity,
                                     channels=channels,size=size,**observation)
        try:
            radius=max(56.,self.encoder.size*self.encoder.scales[0]/math.sqrt(2))
            self.pool=_LivePool(self.route_ids[0],capacity,radius,host,port,tm_port,python,timeout,suggest_pid)
            self._bind_observations()
        except BaseException:
            if hasattr(self,"pool"):
                self.pool.close()
            if str(device)=="cuda-host":
                self.encoder._run.close()
            raise

    @property
    def live_frame(self):
        self._require_sync()
        return self.pool.frame

    def asynchronous(self):
        raise RuntimeError("Live RouteScenario requires a synchronous server clock")
