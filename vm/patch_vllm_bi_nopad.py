#!/usr/bin/env python3
"""Replace FI_BI_M8's cat with a single copy/zero launch under FI_BI_NOPAD."""

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path

from patch_vllm_bi import DENSE_HELPERS, LAYERS, MARKER as BI_MARKER, NVIDIA, stage

RELATIVE = LAYERS + "utils.py"
SKINNY = NVIDIA + "low_latency_gemm.py"
MARKER = "# fastinfer: FI_BI_NOPAD (32f238dfd)"
PAD_START = "def _fi_bi_pad_rows(x: torch.Tensor) -> torch.Tensor:\n"
PAD_END = "\n\ndef _fi_bi_pad_rows_fake("
OLD_PAD = DENSE_HELPERS[DENSE_HELPERS.index(PAD_START) : DENSE_HELPERS.index(PAD_END)]
NEW_PAD = '''
# Keep the exact same M=8 packed layout for skinny GEMMs, for cuBLAS, and for
# the GateLinear and HC callers of the shared padding op. A fresh output is
# required by the custom op's no-alias contract (including across streams
# and CUDA graph replay). The CUDA allocator can recycle it after consumption.
FI_BI_NOPAD = os.environ.get("FI_BI_NOPAD") == "1"


if FI_BI_M8 and FI_BI_NOPAD:
    from vllm.triton_utils import tl as _fi_bi_tl, triton as _fi_bi_triton

    @_fi_bi_triton.jit
    def _fi_bi_pack_bf16(x, packed, M, K, stride_m, stride_k, BLOCK: _fi_bi_tl.constexpr):
        offsets = _fi_bi_tl.program_id(0) * BLOCK + _fi_bi_tl.arange(0, BLOCK)
        row = offsets // K
        col = offsets % K
        # Copy raw bits, including NaN payloads and signed zero.
        x = x.to(_fi_bi_tl.pointer_type(_fi_bi_tl.uint16))
        packed = packed.to(_fi_bi_tl.pointer_type(_fi_bi_tl.uint16))
        values = _fi_bi_tl.load(
            x + row * stride_m + col * stride_k, row < M, other=0
        )
        _fi_bi_tl.store(packed + offsets, values, row < 8)


def _fi_bi_pad_rows(x: torch.Tensor) -> torch.Tensor:
    if (
        FI_BI_M8 and FI_BI_NOPAD and x.is_cuda and x.dtype == torch.bfloat16
        and x.dim() == 2 and 1 <= x.shape[0] <= 8 and x.shape[1] > 0
    ):
        m, k = x.shape
        packed = x.new_empty((8, k))
        with torch.cuda.device(x.device):
            _fi_bi_pack_bf16[(_fi_bi_triton.cdiv(8 * k, 256),)](
                x, packed, m, k, *x.stride(), 256
            )
        return packed

'''.lstrip() + OLD_PAD.removeprefix(PAD_START)
SKINNY_IMPORT = "    _fi_bi_pad_rows,\n"
SKINNY_BRANCH = "        if config is not None and shape_dynamic_skinny_gemm.is_available():\n"
SKINNY_DIRECT = '''            # A packed live input already fills the fixed M=8 tile.
            if (
                _fi_bi_can_skip_pack(x)
                and _runtime_ok(x, weight, config)
            ):
                return shape_dynamic_skinny_gemm(x, weight, config)
'''
CAN_SKIP = '''

def _fi_bi_can_skip_pack(x: torch.Tensor) -> bool:
    return FI_BI_NOPAD and x.shape[0] == 8 and x.stride() == (x.shape[1], 1)
'''


def replace_once(source, old, new, path):
    if source.count(old) != 1:
        raise ValueError(f"{path}: expected one anchor for {old.splitlines()[0]!r}")
    return source.replace(old, new, 1)


def patch_source(source):
    if BI_MARKER not in source.splitlines():
        raise ValueError(f"{RELATIVE}: install patch_vllm_bi.py first")
    marked = MARKER in source.splitlines()
    new = MARKER + "\n" + NEW_PAD + CAN_SKIP
    return replace_once(source, new if marked else OLD_PAD, new, RELATIVE)


def patch_skinny(source):
    if BI_MARKER not in source.splitlines():
        raise ValueError(f"{SKINNY}: install patch_vllm_bi.py first")
    marked = MARKER in source
    for old, new in (
        (SKINNY_IMPORT, "    _fi_bi_can_skip_pack,\n" + SKINNY_IMPORT),
        (SKINNY_BRANCH, SKINNY_BRANCH + f"            {MARKER}\n" + SKINNY_DIRECT),
    ):
        source = replace_once(source, new if marked else old, new, SKINNY)
    return source


def install(root):
    sources = {}
    for relative, patch in ((RELATIVE, patch_source), (SKINNY, patch_skinny)):
        path = root / relative
        original = path.read_bytes()
        updated = patch(original.decode("utf-8")).encode("utf-8")
        compile(updated, str(path), "exec")
        sources[path] = original, updated, path.stat().st_mode
    if all(original == updated for original, updated, _ in sources.values()):
        print("FI_BI_NOPAD already installed")
        return
    if any(original == updated for original, updated, _ in sources.values()):
        raise ValueError("mixed FI_BI_NOPAD markers on the installed wheel")
    staged = {}
    backups = {}
    committed = []
    try:
        for path, (original, updated, mode) in sources.items():
            staged[path] = stage(path, updated, mode)
            backups[path] = stage(path, original, mode)
        try:
            for path, tmp in staged.items():
                os.replace(tmp, path)
                committed.append(path)
        except BaseException:
            for path in reversed(committed):
                os.replace(backups[path], path)
            raise
    finally:
        for tmp in (*staged.values(), *backups.values()):
            tmp.unlink(missing_ok=True)
    print("Installed FI_BI_NOPAD for fixed-M padding and packed M=8 skinny inputs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="vLLM package root")
    args = parser.parse_args()
    root = args.root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            parser.error("vLLM package not found")
        root = Path(spec.origin).resolve().parent
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        install(root)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
