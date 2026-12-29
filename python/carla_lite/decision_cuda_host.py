"""Direct CUDA→NumPy adapter for low-memory, single-environment CPU policies.

Use the exact DecisionEncoder Job and kernels. The default CUDA backend keeps
the observation on the PyTorch stream. This adapter returns a completed CPU
observation instead and does not need PyTorch. CUDA ordinal zero only.
"""
import atexit
from contextlib import contextmanager
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import sys
import weakref
from uuid import UUID

import numpy as np
from .runtime import compile_kernel, _check

PTR = ct.c_void_p
SIZE = ct.c_size_t


@contextmanager
def _current(driver, ctx):
    _check(driver.cuCtxPushCurrent_v2(ctx), "push context")
    try:
        yield
    finally:
        popped = PTR()
        _check(driver.cuCtxPopCurrent_v2(ct.byref(popped)), "pop context")


@lru_cache(1)
def _module(names):
    wine_uuid = os.getenv("CARLA_LITE_WINE_UUID")
    name = "nvcuda.dll" if sys.platform=="win32" else "libcuda.so.1"
    lib = ct.CDLL(str(Path(sys.executable).with_name("minibev.dll")) if wine_uuid else name)
    _check(lib.cuInit(0), "cuInit")
    if wine_uuid:
        raw,pid = ct.create_string_buffer(16),ct.c_int()
        _check(lib.gpu_identity(raw,ct.byref(pid)),"one visible GPU")
        found = "GPU-"+str(UUID(bytes=raw.raw))
        if found!=wine_uuid:raise RuntimeError("Wrong physical GPU "+found)
        lib.host_identity = dict(uuid=found,linux_pid=pid.value)
    ctx, mod = PTR(), PTR()
    _check(lib.cuDevicePrimaryCtxRetain(ct.byref(ctx),0), "retain context")
    try:
        with _current(lib,ctx):
            free, total = SIZE(), SIZE()
            _check(lib.cuMemGetInfo_v2(ct.byref(free),ct.byref(total)), "free VRAM")
            if free.value < 4*2**30:raise MemoryError("Insufficient free VRAM")
            major,minor = ct.c_int(),ct.c_int()
            _check(lib.cuDeviceComputeCapability(ct.byref(major),ct.byref(minor),0),"compute capability")
            text = (Path(__file__).resolve().parents[2]/"core/decision/kernels.cuh").read_text(encoding="utf8")
            ptx = compile_kernel(text,b"decision.cu",major.value,minor.value,lib=lib if wine_uuid else None)
            _check(lib.cuModuleLoadData(ct.byref(mod),ptx),"load module")
            kernels = {name:PTR() for name in names}
            for name,fn in kernels.items():
                _check(lib.cuModuleGetFunction(ct.byref(fn),mod,name.encode()),name)
    except BaseException:
        lib.cuDevicePrimaryCtxRelease_v2(0)
        raise

    def release():
        with _current(lib,ctx):
            lib.cuModuleUnload(mod)
        lib.cuDevicePrimaryCtxRelease_v2(0)
    atexit.register(release)
    return lib,ctx,kernels


def _free(lib,ctx,block):
    with _current(lib,ctx):
        _check(lib.cuMemFree_v2(block),"release decision storage")


class HostEncoder:
    def __init__(self,buffers,transfer,sizes,scales,names,raster,selection):
        from .decision import _job_descriptor
        n,a,h,c,*_ = sizes
        if n!=1:raise ValueError("cuda-host supports one environment")
        if len(buffers)!=30 or not all(x.flags.c_contiguous for x in buffers):
            raise ValueError("Expected contiguous DecisionEncoder ABI 4 buffers")
        lib,self.ctx,kernels = _module(names)
        self.driver = lib
        self.transfer = transfer
        self.jobs = [(kernels[k],(size+127)//128) for k,size in zip(names[:3],(n,n*a,n*a))]
        if h:self.jobs.append((kernels[raster],(n*h*h+127)//128))
        # One upload of the packed host snapshot, one download of all public
        # results. Persistent ring/tile state stays on the GPU.
        self.outputs = []
        offsets = [0]*len(buffers)
        size = 0
        def allocate(i,bytes_):
            nonlocal size
            offsets[i] = size
            size += (bytes_+255)&~255
        for i in (0,1,2,3,4,17,18):
            allocate(i,buffers[i].nbytes)
        self.input_base = size
        size += (transfer.nbytes+255)&~255
        for i in (5,6,7,8,28):
            offset = buffers[i].ctypes.data-transfer.ctypes.data
            if not 0<=offset<=transfer.nbytes-buffers[i].nbytes:raise ValueError("Bad input layout")
            offsets[i] = self.input_base+offset
        self.output_base = size
        for i in (*range(9,17),*range(19,28),29):
            allocate(i,buffers[i].nbytes)
        self.host = np.empty(size-self.output_base,np.uint8)
        for i,arr in enumerate(buffers):
            if offsets[i]>=self.output_base:
                self.outputs.append((arr,np.ndarray(arr.shape,arr.dtype,self.host,offsets[i]-self.output_base)))
        self.nbytes = size
        self.tile_bytes = SIZE(buffers[18].nbytes)
        with _current(lib,self.ctx):
            block = PTR()
            _check(lib.cuMemAlloc_v2(ct.byref(block),SIZE(size)),"decision storage")
            self.close = weakref.finalize(self,_free,lib,self.ctx,block)
            # At shutdown the primary context can be released before weakref's
            # exit callbacks. It reclaims any remaining allocations itself.
            self.close.atexit = False
            addresses = [block.value+offset for offset in offsets]
            self.src,self.dst,self.tiles = (PTR(block.value+i) for i in
                                            (self.input_base,self.output_base,offsets[18]))
            _check(lib.cuMemsetD8_v2(block,0,SIZE(size)),"clear storage")
            for i,arr in enumerate(buffers[:5]):
                if arr.nbytes:
                    _check(lib.cuMemcpyHtoD_v2(PTR(addresses[i]),PTR(arr.ctypes.data),SIZE(arr.nbytes)),"map")
            self.desc = _job_descriptor(addresses,sizes,scales,selection)
            self.arg = ct.c_char_p(self.desc)
            self.params = (PTR*1)(ct.cast(self.arg,PTR).value)

    def __call__(self,*_):
        if not self.close.alive:raise RuntimeError("Closed CUDA host encoder")
        lib = self.driver
        with _current(lib,self.ctx):
            _check(lib.cuMemcpyHtoD_v2(self.src,PTR(self.transfer.ctypes.data),SIZE(self.transfer.nbytes)),"snapshot")
            if self.tile_bytes.value:
                _check(lib.cuMemsetD8_v2(self.tiles,0,self.tile_bytes),"clear tiles")
            for fn,blocks in self.jobs:
                _check(lib.cuLaunchKernel(fn,blocks,1,1,128,1,1,0,None,self.params,None),"decision launch")
            _check(lib.cuMemcpyDtoH_v2(PTR(self.host.ctypes.data),self.dst,SIZE(self.host.nbytes)),"observation")
        for arr,view in self.outputs:
            np.copyto(arr,view)
