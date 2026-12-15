#!/usr/bin/env python3
"""Install the single-CTA E=256 MoE candidate and its small-row dispatch.

The pinned Marlin path uses the shared moe_align_block_size wrapper. In the
E=256 stock CUDA path a global atomic assigns each expert's within-bucket order.
Router top-k IDs are distinct within each token. At most block_size token
rows therefore put each expert in a single M-block, where the pinned Marlin
GEMMs write route-major outputs independently of within-block order.
"""

from importlib.util import find_spec
from pathlib import Path

TARGET = Path("model_executor/layers/fused_moe/moe_align_block_size.py")
KERNEL = TARGET.with_name("fi_moe_align1cta.py")
MARKER = "# fastinfer: FI_MOE_ALIGN1CTA (32f238dfd)"
IMPORT = "import torch\n"
AUDIT = '_fi_moe_audit_pending = _fi_moe_os.environ.get("FI_PLAN") in ("run38", "run39")\n\n'
CALL = """    ops.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        expert_map if ignore_invalid_experts else None,
        scatter_idx,
    )
"""
OLD_PREDICATE = """        # A single route cannot race in the stock expert's atomic scatter.
        and topk_ids.numel() == 1
"""
PREDICATE = """        # Distinct top-k IDs per row keep each expert within one M-block.
        and topk_ids.dim() == 2
        and topk_ids.shape[0] <= block_size
        and 1 <= topk_ids.numel() <= 512
"""
BRANCH = f"""    {MARKER}
    if (
        _fi_moe_os.environ.get("FI_MOE_ALIGN1CTA") == "1"
        and torch.version.cuda is not None
        and topk_ids.is_cuda
        and topk_ids.is_contiguous()
        and topk_ids.dtype in (torch.int32, torch.int64)
        and num_experts == 256
        and 1 <= block_size <= 64
        and expert_map is None
        and scatter_idx is None
{PREDICATE}    ):
        from .fi_moe_align1cta import align

        global _fi_moe_audit_pending
        if _fi_moe_audit_pending:
            print("FI_MOE_ALIGN1CTA dispatched", flush=True)
            _fi_moe_audit_pending = False
        align(topk_ids, block_size, sorted_ids, expert_ids, num_tokens_post_pad)
        return sorted_ids, expert_ids, num_tokens_post_pad

"""
EDITS = ((IMPORT, "import os as _fi_moe_os\n\n" + AUDIT + IMPORT), (CALL, BRANCH + CALL))


def patch(source):
    marked = MARKER in source or "import os as _fi_moe_os" in source
    old_branch = BRANCH.replace(PREDICATE, OLD_PREDICATE)
    if marked and source.count(old_branch + CALL) == 1:
        source = source.replace(old_branch + CALL, BRANCH + CALL, 1)
    for before, after in EDITS:
        anchor = after if marked else before
        if source.count(anchor) != 1:
            raise ValueError(f"MoE align anchor mismatch: {before!r}")
    if not marked:
        for before, after in EDITS:
            source = source.replace(before, after, 1)
    compile(source, str(TARGET), "exec")
    return source


def main():
    spec = find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found")
    package = Path(next(iter(spec.submodule_search_locations)))
    path, kernel = package / TARGET, package / KERNEL
    original = path.read_text()
    result = patch(original)
    script = Path(__file__).resolve()
    candidates = (
        script.parent / "fi_moe_align1cta.py",
        script.parent.parent / "engine/kernels/fi_moe_align1cta.py",
    )
    source_path = next((p for p in candidates if p.is_file()), None)
    if source_path is None:
        raise ValueError(
            "missing fi_moe_align1cta.py beside patch or under engine/kernels"
        )
    code = source_path.read_text()
    compile(code, str(kernel), "exec")
    if kernel.exists() and kernel.read_text() != code:
        raise ValueError(f"{kernel}: existing kernel differs from patch payload")
    if MARKER in original and not kernel.exists():
        raise ValueError(f"{kernel}: missing installed kernel")
    if not kernel.exists():
        kernel.write_text(code)
        print(f"Installed {kernel}: stable E=256 single-CTA candidate")
    if result != original:
        path.write_text(result)
        print(f"Patched {path}: at most one M-block per expert for distinct top-k IDs")
    else:
        print(f"Already patched: {path}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        raise SystemExit(f"FI_MOE_ALIGN1CTA patch failed: {error}")
