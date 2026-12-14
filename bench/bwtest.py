"""Measured DRAM bandwidth (device-to-device copy and a pure read reduction) on the current GPU. ~20 s."""
import torch, json
torch.cuda.init(); dev = torch.cuda.get_device_properties(0)
n = 4 * 1024**3 // 2  # 4 GiB of bf16 (larger than L2)
a = torch.empty(n, dtype=torch.bfloat16, device="cuda").normal_(); b = torch.empty_like(a)
def t(fn, it=20):
    fn(); torch.cuda.synchronize(); s = torch.cuda.Event(True); e = torch.cuda.Event(True); s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize(); return s.elapsed_time(e) / it / 1000
copy = 2 * a.numel() * 2 / t(lambda: b.copy_(a)) / 1e9
read = a.numel() * 2 / t(lambda: a.sum(dtype=torch.float32)) / 1e9
x = torch.randn(1, 2048, dtype=torch.bfloat16, device="cuda"); W = torch.randn(248320, 2048, dtype=torch.bfloat16, device="cuda")
gemv = W.numel() * 2 / t(lambda: x @ W.t()) / 1e9
print(json.dumps({"gpu": dev.name, "sms": dev.multi_processor_count, "l2_MB": dev.L2_cache_size / 2**20,
                  "copy_GBps": round(copy), "read_GBps": round(read), "torch_lm_head_gemv_GBps": round(gemv)}))
