# Environment check for the lossless C=1 inference project. Prints hardware/software facts only. No secrets.
import subprocess, time, os
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()
out = []
for c in ["nvidia-smi --query-gpu=name,memory.total,driver_version,power.limit,clocks.max.sm,clocks.max.mem --format=csv",
          "nvidia-smi | head -4 | tail -2",
          "nvcc --version | tail -2; ls /usr/local | grep -i cuda",
          "free -g", "df -h / /content 2>/dev/null", "nproc", "cat /proc/cpuinfo | grep 'model name' | head -1",
          "python -c 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())'",
          "pip list 2>/dev/null | grep -iE '^(vllm|sglang|flashinfer|triton|transformers) '",
          "cat /sys/fs/cgroup/memory.max 2>/dev/null"]:
    out.append(f"$ {c}\n{sh(c)}")
# download speed: 20 s partial fetch of one BF16 shard from Hugging Face (public, no token)
t = time.time()
r = sh("curl -sL --max-time 20 -o /tmp/shard.part -w '%{size_download}' https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/model-00001-of-00033.safetensors")
dt = time.time() - t
try: out.append(f"HF download: {int(float(r))/1e6:.0f} MB in {dt:.1f}s = {int(float(r))/1e6/dt:.0f} MB/s")
except Exception: out.append(f"HF download raw: {r[:300]}")
os.system("rm -f /tmp/shard.part")
open("/content/envcheck.txt", "w").write("\n\n".join(out)); print("\n\n".join(out))
