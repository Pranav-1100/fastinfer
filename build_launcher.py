"""Embed bench files + the engine source into a VM script so it runs as one blocking Colab cell."""
import base64, gzip, io, os, sys, tarfile
from pathlib import Path
src, dst = sys.argv[1], sys.argv[2]
plan = sys.argv[3] if len(sys.argv) > 3 else None  # optional: bake FI_PLAN into this launcher
names = ["fastbench.py", "prompts_smoke.jsonl", "bwtest.py", "baseline_kernels.py", "fi_ref.py"]
names += [n for n in ("concbench.py", "qualbench.py", "ref_nospec_g4.jsonl") if os.path.exists(f"bench/{n}")]
names += [n for n in os.environ.get("FI_EXTRA_BENCH", "").split(",") if n]
files = {n: base64.b64encode(open(f"bench/{n}", "rb").read()).decode() for n in names}
if ref := os.environ.get("FI_QUAL_REF_BF16"):
    with open(ref, "rb") as source:
        files["qual_ref_bf16.jsonl.gz"] = base64.b64encode(gzip.compress(source.read())).decode()
for n in [x for x in os.environ.get("FI_EXTRA_VM", "").split(",") if x]:  # extra vm/ scripts (not patches) shipped to /content/fi
    files[n] = base64.b64encode(open(f"vm/{n}", "rb").read()).decode()
patches = os.environ.get("FI_PATCHES", "")  # comma list of vm/patch_vllm_*.py basenames to embed (explicit opt-in)
for n in [x for x in patches.split(",") if x]:
    files[n] = base64.b64encode(open(f"vm/{n}", "rb").read()).decode()
if "patch_vllm_k30.py" in files:
    for name in ("fi_k30.py", "fi_wq_skinny.cu"):
        with open(f"engine/kernels/{name}", "rb") as source:
            files[name] = base64.b64encode(source.read()).decode()
if plan in ("run39", "run40"):
    helpers = ["vm/test_k30.py", "engine/kernels/fi_k30.py", "reference/kernel32/hc_reference.py"]
    if plan == "run39":
        helpers += ["vm/test_k31.py", "engine/kernels/fi_k31.py"]
    for name in helpers:
        with open(name, "rb") as source:
            key = "hc_reference.py" if name.endswith("/hc_reference.py") else name
            files[key] = base64.b64encode(source.read()).decode()
if "patch_vllm_k31.py" in files:
    names = ["engine/kernels/fi_k31.py", "engine/kernels/fi_moe_k31.cu", "vm/test_k31.py"]
    for name in names:
        with open(name, "rb") as source:
            files[name] = base64.b64encode(source.read()).decode()
    # The sorted patch stack runs from the flattened root, while the gate imports
    # the installer from vm/ and the loader from engine/kernels/.
    files["fi_k31.py"] = files["engine/kernels/fi_k31.py"]
    files["vm/patch_vllm_k31.py"] = files["patch_vllm_k31.py"]
if "patch_vllm_k32.py" in files:
    for name in ("engine/kernels/fi_k30.py", "engine/kernels/fi_k32.py", "engine/kernels/fi_wq_skinny.cu",
                 "vm/test_k30.py", "vm/test_k32.py", "reference/kernel32/hc_reference.py"):
        with open(name, "rb") as source:
            files[name] = base64.b64encode(source.read()).decode()
if "patch_vllm_gdn_fused.py" in files and "fi_gdn_fused.py" not in files:
    with open("engine/kernels/fi_gdn_fused.py", "rb") as source:
        files["fi_gdn_fused.py"] = base64.b64encode(source.read()).decode()
if "patch_vllm_moe_align1cta.py" in files:
    with open("engine/kernels/fi_moe_align1cta.py", "rb") as source:
        files["fi_moe_align1cta.py"] = base64.b64encode(source.read()).decode()
if plan in ("run33", "run36", "run38"):
    trace_dir = Path(os.environ.get("FI_RUN31_TRACE_DIR", "out/run31_g4/runs"))
    for arm in ("best_combo", "d_gdn_fused"):
        path = trace_dir / f"run31_{arm}.routes.jsonl"
        if not path.is_file():
            sys.exit(f"{plan} requires {path.name}. Set FI_RUN31_TRACE_DIR to the run 31 trace directory.")
        files[f"routes/{path.name}.gz"] = base64.b64encode(gzip.compress(path.read_bytes(), mtime=0)).decode()
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    import glob
    fixed = ["Cargo.toml", "Cargo.lock", "fi-bench/Cargo.toml", "fi-bench/src/main.rs", "fi-engine/Cargo.toml",
             "fi-engine/src/lib.rs", "fi-engine/src/st.rs", "fi-engine/src/qwen4.rs", "fi-engine/examples/audit.rs"]
    auto = [p[len("engine/"):] for p in sorted(glob.glob("engine/kernels/*.cu") + glob.glob("engine/tests/*.py"))]
    for f in fixed + auto:
        t.add(f"engine/{f}", arcname=f)
files["engine.tgz"] = base64.b64encode(buf.getvalue()).decode()
head = f"import os\nos.environ.setdefault('FI_PLAN', {plan!r})\n" if plan else ""
if os.environ.get("FI_DEADLINE_MIN"):  # bake a longer VM time budget into this launcher
    head += f"os.environ.setdefault('FI_DEADLINE_MIN', {os.environ['FI_DEADLINE_MIN']!r})\n"
open(dst, "w").write(head + f"FILES = {files!r}\n" + open(src).read())
print("wrote", dst, "engine.tgz", len(buf.getvalue()), "bytes")
