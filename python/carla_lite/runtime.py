"""Fixed-layout Torch storage shared by C++/OpenMP and NVRTC on the active CUDA stream."""
import ctypes as c
import functools
import os
import struct
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
STAGES = ('VehicleDynamicsKernel', 'TrafficBehaviorKernel', 'ObservationKernel',
          'SpatialIndexKernel', 'BEVRasterizationKernel', 'RewardKernel')
PTR = c.c_void_p


def _check(rc, fn):
    if rc:
        raise RuntimeError(f"{fn} returned CUDA status {rc}")


def _nvrtc():
    try:
        import nvidia.cuda_nvrtc as nv
    except ModuleNotFoundError:
        # CUDA 13 wheels share the nvidia.cu13 namespace.
        import nvidia.cu13 as nv
    path = Path(next(iter(nv.__path__)))
    if os.name == 'nt':
        dll = next((path / 'bin').glob('nvrtc64_*_0.dll'))
        with os.add_dll_directory(str(dll.parent)):
            lib = c.CDLL(str(dll))
            # NVRTC loads its matching builtins lazily. In a process without
            # PyTorch this folder will no longer be on the loader search path.
            builtins = next(dll.parent.glob('nvrtc-builtins64_*.dll'),None)
            if builtins is not None:lib._builtins = c.CDLL(str(builtins))
            return lib
    return c.CDLL(str(next((path / 'lib').glob('libnvrtc.so*'))))


def _compile(major, minor):
    lib = _nvrtc()
    src = (ROOT / 'cuda/world.cu').read_text(encoding='utf-8-sig')
    for inc in ('core/physics/four_wheel.cuh','core/physics/wheel_terrain.cuh',
                'cuda/atlas.cuh','cuda/scene.cuh','cuda/raster.cuh','core/traffic/driver.cuh'):
        src = src.replace(f'#include "{Path(inc).name}"', (ROOT/inc).read_text(encoding='utf-8-sig'))
    src += """
extern "C" __global__ void TireKernel(float *values,float *out,int n){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n)return;
    const float* p=values+5*i;
    tire(p[0],p[1],p[2],p[3],p[4],out[2*i],out[2*i+1]);
}
"""
    return compile_kernel(src, b'world.cu', major, minor, lib)


def compile_kernel(src, name, major, minor, lib=None):
    """Compile on the active CUDA installation without a separate toolkit."""
    if lib is None:
        lib = _nvrtc()
    prog = PTR()
    _check(lib.nvrtcCreateProgram(c.byref(prog), src.encode(), name, 0, None, None), 'nvrtcCreateProgram')
    try:
        flags = (c.c_char_p*3)(b'--std=c++17', b'--fmad=false', f'--gpu-architecture=compute_{major}{minor}'.encode())
        rc = lib.nvrtcCompileProgram(prog, 3, flags)
        size = c.c_size_t()
        if rc:
            lib.nvrtcGetProgramLogSize(prog, c.byref(size))
            buf = c.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError(buf.value.decode(errors='replace'))
        _check(lib.nvrtcGetPTXSize(prog, c.byref(size)), 'PTX size')
        buf = c.create_string_buffer(size.value)
        _check(lib.nvrtcGetPTX(prog, buf), 'PTX')
        return buf
    finally:
        lib.nvrtcDestroyProgram(c.byref(prog))


class Module:
    def __init__(self, device, *, compiler=_compile, names=(*STAGES, 'TireKernel')):
        import torch
        self.driver = c.CDLL('nvcuda.dll' if sys.platform == 'win32' else 'libcuda.so.1')
        self.handle = PTR()
        self.kernels = {}
        with torch.cuda.device(device):
            torch.empty(1, device=device)
            ptx = compiler(*torch.cuda.get_device_capability(device))
            _check(self.driver.cuModuleLoadData(c.byref(self.handle), ptx), 'cuModuleLoadData')
            for name in names:
                fn = PTR()
                _check(self.driver.cuModuleGetFunction(c.byref(fn), self.handle, name.encode()), name)
                self.kernels[name] = fn

    def launch(self, name, n, args, stream):
        if n:
            _check(self.driver.cuLaunchKernel(self.kernels[name], (n+127)//128, 1, 1, 128, 1, 1, 0,
                                              PTR(stream), args, None), name)


module = functools.lru_cache(maxsize=None)(Module)


def tire_cuda(values):
    import torch
    if (not values.is_cuda or values.dtype != torch.float32 or not values.is_contiguous()
            or values.ndim != 2 or values.shape[1] != 5):
        raise ValueError('expected contiguous float32 CUDA matrix [N,5]')
    out = values.new_empty((len(values), 2))
    with torch.cuda.device(values.device):
        inp, dst, size = PTR(values.data_ptr()), PTR(out.data_ptr()), c.c_int(len(values))
        args = (PTR*3)(*(c.addressof(x) for x in (inp, dst, size)))
        module(values.device).launch('TireKernel', len(values), args, torch.cuda.current_stream().cuda_stream)
    return out


class Executor:
    def __init__(self, buffers, sizes, mpp, graph):
        self.buffers = buffers
        self.device = buffers[0].device
        assert all(b.is_contiguous() and b.device == self.device for b in buffers)
        n, a, h, p, t, k, mode, delay = sizes
        self.descriptors = [struct.pack('=21Q9if', *(b.data_ptr() for b in buffers),
                                        n,a,h,p,t,k,mode,r,delay,mpp) for r in (0,1)]
        self.traffic_descriptors = [struct.pack('=21Q9if', *(b.data_ptr() for b in buffers),
                                              n,a,h,p,t,k,5,r,delay,mpp) for r in (0,1)]
        self.tiles = buffers[-2]
        self.graphs = {}
        self.capture = graph
        self.counts = (n, n*a, n*a, n*a if h else 0, n*h*h, n)
        if self.device.type == 'cuda':
            self.mod = module(self.device)
        else:
            from . import _native
            if (getattr(_native,"scene_header",None)!=11 or getattr(_native, "config_size", None) != buffers[11].shape[-1]
                    or (mode==4 and not getattr(_native,"solver_contacts",False))
                    or (mode==-1 and (getattr(_native, "terrain_stride", None)!=16
                                      or not getattr(_native, "wheel_substeps", False)))):
                raise RuntimeError("Rebuild native extension with python tools/setup.py --build-only")
            self.cpu = _native.run

    def traffic_only(self, reset=False):
        """Predict traffic once from the prior ego state, before PhysX simulates."""
        import torch
        desc = self.traffic_descriptors[reset]
        if self.device.type == 'cpu':
            from . import _native
            if not hasattr(_native, 'traffic_only'):
                raise RuntimeError('Rebuild _native for live PhysX traffic')
            _native.traffic_only(desc)
            return
        with torch.cuda.device(self.device):
            param = c.c_char_p(desc)
            args = (PTR*1)(c.cast(param, PTR).value)
            self.mod.launch('TrafficBehaviorKernel', self.counts[1], args,
                            torch.cuda.current_stream().cuda_stream)

    def _enqueue(self, reset, bare):
        import torch
        if not bare:
            self.tiles.zero_()
        desc = self.descriptors[reset]
        if self.device.type == 'cpu':
            self.cpu(desc, bare)
            return
        param = c.c_char_p(desc)
        args = (PTR*1)(c.cast(param, PTR).value)
        stream = torch.cuda.current_stream().cuda_stream
        for name, n in zip(STAGES, self.counts):
            self.mod.launch(name, n, args, stream)
            if bare:
                return

    def run(self, reset=False, bare=False):
        import torch
        if self.device.type == 'cpu':
            self._enqueue(reset, bare)
            return
        with torch.cuda.device(self.device):
            if not self.capture:
                self._enqueue(reset, bare)
                return
            key = (reset, bare)
            if key not in self.graphs:
                g = torch.cuda.CUDAGraph()
                current = torch.cuda.current_stream()
                capture_stream = torch.cuda.Stream(device=self.device)
                capture_stream.wait_stream(current)
                with torch.cuda.stream(capture_stream):
                    g.capture_begin()
                    self._enqueue(reset, bare)
                    g.capture_end()
                current.wait_stream(capture_stream)
                self.graphs[key] = g
            self.graphs[key].replay()
