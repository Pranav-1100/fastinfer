"""Tiny ctypes bridge: load a cubin into the current (PyTorch) CUDA context and launch kernels on torch tensors."""
import ctypes, torch

_cuda = ctypes.CDLL("libcuda.so.1")


def _ck(rc, what):
    if rc != 0:
        raise RuntimeError(f"{what} failed with CUresult {rc}")


class Module:
    def __init__(self, path):
        torch.cuda.init(); torch.zeros(1, device="cuda")  # make sure torch's primary context is current
        self.mod = ctypes.c_void_p()
        _ck(_cuda.cuModuleLoad(ctypes.byref(self.mod), path.encode()), f"cuModuleLoad {path}")
        self.fns = {}

    def fn(self, name):
        if name not in self.fns:
            f = ctypes.c_void_p()
            _ck(_cuda.cuModuleGetFunction(ctypes.byref(f), self.mod, name.encode()), f"get {name}")
            self.fns[name] = f
        return self.fns[name]

    def launch(self, name, grid, block, args, smem=0):
        """args: torch tensors (passed as device pointers), python ints (int32), floats (float32)."""
        holders = []
        for a in args:
            if isinstance(a, torch.Tensor):
                holders.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, float):
                holders.append(ctypes.c_float(a))
            elif isinstance(a, tuple) and a[0] == "u64":
                holders.append(ctypes.c_uint64(a[1]))
            else:
                holders.append(ctypes.c_int(a))
        arr = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
        g = grid + (1,) * (3 - len(grid)); b = block + (1,) * (3 - len(block))
        if smem > 48 * 1024 and (name, smem) not in getattr(self, "_smem_set", set()):
            # opt in to >48 KB dynamic shared memory (CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8)
            _ck(_cuda.cuFuncSetAttribute(self.fn(name), 8, ctypes.c_int(smem)), f"smem attr {name} {smem}")
            self._smem_set = getattr(self, "_smem_set", set()) | {(name, smem)}
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        _ck(_cuda.cuLaunchKernel(self.fn(name), *g, *b, smem, stream, arr, None), f"launch {name}")
