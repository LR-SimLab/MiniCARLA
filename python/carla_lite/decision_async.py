"""Single-caller asynchronous Mini CARLA. CPU completions drive CUDA work."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
import time

import numpy as np


@dataclass(frozen=True, eq=False, slots=True)
class Ready:
    """Borrowed until submitted. Row j corresponds to global world rows[j]."""
    worker: int
    rows: tuple
    obs: dict
    done: np.ndarray
    info: dict
    policy: dict


class AsyncDecisionSession:
    """Independent worker clocks with one outstanding action per packet.

    Keep the caller on one thread and one CUDA stream. Only reset() and
    closing the context wait for all workers. recv() waits for the first
    completed observation, including its GPU kernels. It does not advance
    another world or speculate about future actions.
    """
    def __init__(self,sim):
        sim._require_sync(reset=True)
        if sim.pool._local_host is not None:
            raise ValueError("Use process workers for asynchronous observations")
        if sim.pool.pending:
            raise RuntimeError("Drain the existing pool before starting a session")
        self.sim=sim
        self.pool=sim.pool
        self.rows=tuple(tuple(r) for r in self.pool.worker_rows)
        self.encoders=tuple(sim.encoder.shard(r) for r in self.rows)
        self._views=[]
        self._index=[]
        for r in self.rows:
            if r==tuple(range(r[0],r[0]+len(r))):
                self._views.append({k:a[r[0]:r[0]+len(r)] for k,a in self.pool.view.items()})
                self._index.append(None)
            else:
                # Gather only this worker's rows, after its acknowledgement.
                self._views.append(None)
                self._index.append(np.asarray(r,dtype=np.intp))
        self._stream=None
        if sim.encoder._cuda:
            import torch
            self._cuda=torch.cuda
            self._stream=torch.cuda.current_stream(sim.encoder.device)
            self._events=[torch.cuda.Event() for _ in self.rows]
        self._gpu=deque()
        self._tickets=[None]*len(self.rows)
        self._busy=0
        self.closed=False
        self._initialized=False
        self._failed=False
        sim._session=self
        sim._needs_reset=True

    def _check(self):
        if self.closed or self.sim.closed or self._failed:
            raise RuntimeError("Async session is closed or invalid")

    def _encode(self,w):
        if self._stream is not None and self._cuda.current_stream(self.sim.encoder.device)!=self._stream:
            raise RuntimeError("Use the CUDA stream that created this async session")
        view=self._views[w]
        if view is None:
            view={k:a[self._index[w]] for k,a in self.pool.view.items()}
        encoder=self.encoders[w]
        obs=encoder.encode(view,validate=False)
        if self._stream is not None:
            self._events[w].record(self._stream)
        return Ready(w,self.rows[w],obs,view["done"],
                     {k:view[k] for k in self.sim._info},encoder.policy)

    def reset(self):
        """Full initial reset. Use submit_reset for later episode boundaries."""
        self._check()
        if self._busy:
            raise RuntimeError("Drain pending packets before resetting all worlds")
        self.pool.reset()
        self._failed=True
        self._tickets=[self._encode(w) for w in range(len(self.rows))]
        if self._stream is not None:
            self._stream.synchronize()
        self._initialized=True
        self._failed=False
        return tuple(self._tickets)

    def _take(self,packet):
        self._check()
        if (not isinstance(packet,Ready) or not 0<=packet.worker<len(self.rows)
                or self._tickets[packet.worker] is not packet):
            raise RuntimeError("Stale, foreign or already submitted packet")
        return packet.worker

    def submit(self,packet,actions,mask=None):
        """Stage only these worlds. A failed input check does not consume the packet."""
        w=self._take(packet)
        self.pool.submit(w,self.sim._cpu(actions),self.sim._cpu(mask))
        self._tickets[w]=None
        self._busy+=1

    def submit_reset(self,packet,mask=None):
        """Reset selected rows locally, leaving all other workers in flight."""
        w=self._take(packet)
        self.pool.submit_reset(w,self.sim._cpu(mask))
        self._tickets[w]=None
        self._busy+=1

    @property
    def pending(self):
        """Count of submitted packets including those still encoding."""
        return self._busy

    def _deliver(self,packet):
        self._tickets[packet.worker]=packet
        self._busy-=1
        return packet

    def recv(self,timeout=None):
        """Return one complete worker packet, or None if idle or poll expired."""
        self._check()
        if not self._initialized:
            raise RuntimeError("Reset before receiving observations")
        if timeout is not None:
            if not math.isfinite(timeout) or timeout<0:
                raise ValueError("Expected finite nonnegative timeout")
            end=time.monotonic()+timeout
        if not self._busy:
            return None
        # One CUDA stream, so completions are FIFO. Enqueue other ready CPU
        # results while its head is running. No full-device synchronization.
        while True:
            if self._gpu and self._events[self._gpu[0].worker].query():
                return self._deliver(self._gpu.popleft())
            left=None if timeout is None else max(0.,end-time.monotonic())
            w=self.pool.recv(0 if self._gpu else left)
            if w is not None:
                self._failed=True
                packet=self._encode(w)
                self._failed=False
                if self._stream is None:
                    return self._deliver(packet)
                self._gpu.append(packet)
            elif not self._gpu:
                return None
            elif timeout is None:
                self._events[self._gpu[0].worker].synchronize()
                return self._deliver(self._gpu.popleft())
            elif left>0:
                time.sleep(min(.00005,left))
            if timeout is not None and time.monotonic()>=end:
                if self._gpu and self._events[self._gpu[0].worker].query():
                    return self._deliver(self._gpu.popleft())
                return None

    def close(self):
        if self.closed:
            return
        self.closed=True
        try:
            while self.pool.pending and not getattr(self.pool,"closed",False):
                self.pool.recv()
            if self._stream is not None:
                self._stream.synchronize()
        finally:
            self._tickets.clear()
            self._gpu.clear()
            self.encoders=()
            self._views.clear()
            self._busy=0
            self.sim._session=None

    def __enter__(self):
        self._check()
        return self

    def __exit__(self,*exc):
        self.close()
