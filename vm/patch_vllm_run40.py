"""Extend the pinned HC Triton kernels with optional symmetric int8 group-64 weights."""
from importlib.util import find_spec
from pathlib import Path

DISPATCH = "models/qwen4_exp/nvidia/hyperconnection.py"
OPS = "models/qwen4_exp/nvidia/ops/hc.py"
LOADER = "model_executor/model_loader/utils.py"
MARK = "# fastinfer: FI_HC_INT8G64"

DOWN_DISPATCH = """        if getattr(self, "_fi_hc_int8g64", False):
            down = (self.input_mix_weight_down_block_inject if self.use_combine
                    else self.input_mix_weight_down)
            return hc_down_silu_triton(
                xn, down.weight, self.hc_lowrank, self.hc_count,
                weight_scale=down._fi_hc_g64_scale, has_injection=self.use_combine,
            )
"""
UP_DISPATCH = """        if getattr(self, "_fi_hc_int8g64", False):
            if lora:
                raise RuntimeError("FI_HC_INT8G64 does not support LoRA")
            global _fi_hc_int8g64_audit_pending
            if _fi_hc_int8g64_audit_pending:
                print("FI_HC_INT8G64 dispatched", flush=True)
                _fi_hc_int8g64_audit_pending = False
            return hc_up_gate_mix_triton(
                lowrank, xn, w_up, self.input_mix_weight_up._fi_hc_g64_scale,
            )

"""


def before(anchor, added):
    return anchor, added + anchor


def after(anchor, added):
    return anchor, anchor + added


EDITS = {
    OPS: (
        before("    ws_ptr,\n    num_tokens,\n    stride_x,\n", "    scale_ptr,\n"),
        before("    K_SPLIT: tl.constexpr,\n", "    INT8_G64: tl.constexpr,\n"),
        before("        acc = tl.dot(a, tl.trans(b), acc)\n", """        if INT8_G64:
            scale = tl.load(
                scale_ptr + offs_n[:, None] * (K // 64) + (k + offs_k)[None, :] // 64,
                mask=offs_n[:, None] < N,
                other=0.0,
            )
            b = (b.to(tl.float32) * scale).to(a.dtype)
"""),
        after("    SPLIT_K: tl.constexpr,\n", "    HAS_INJECTION: tl.constexpr,\n"),
        ("    tl.store(inj_ptr + row * HC + offs - RANK, v, (offs >= RANK) & (offs < N))\n",
         "    if HAS_INJECTION:\n"
         "        tl.store(inj_ptr + row * HC + offs - RANK, v, (offs >= RANK) & (offs < N))\n"),
        ("    xn: torch.Tensor, w_down: torch.Tensor, rank: int, hc_count: int\n"
         ") -> tuple[torch.Tensor, torch.Tensor]:\n"
         '    """Split-K down+inject GEMM',
         """    xn: torch.Tensor, w_down: torch.Tensor, rank: int, hc_count: int,
    *, weight_scale: torch.Tensor | None = None, has_injection: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    \"\"\"Split-K down+inject GEMM"""),
        ("    n = rank + hc_count\n    split_k,", "    n = rank + hc_count if has_injection else rank\n    split_k,"),
        ("""    ws = xn.new_empty(split_k, num_tokens, n, dtype=torch.float32)
    lowrank = xn.new_empty(num_tokens, rank)
    injection = xn.new_empty(num_tokens, hc_count)
""",
         """    lowrank = xn.new_empty(num_tokens, rank)
    injection = xn.new_empty(num_tokens, hc_count) if has_injection else None
    if not num_tokens:
        return lowrank, injection
    if current_platform.is_device_capability_family(120):
        # Use at least one MMA M tile on SM120. M < 16 is still a single row tile.
        block_m = max(16, block_m)
    ws = xn.new_empty(split_k, num_tokens, n, dtype=torch.float32)
"""),
        ("        w_down,\n        ws,\n", "        w_down,\n        weight_scale,\n        ws,\n"),
        after("        K=K,\n        K_SPLIT=K // split_k,\n", "        INT8_G64=weight_scale is not None,\n"),
        after("        SPLIT_K=split_k,\n", "        HAS_INJECTION=has_injection,\n"),
        after("    lowrank,\n    weight,\n", "    scales,\n"),
        after("    stride_xn_n: tl.constexpr,\n", "    INT8_G64: tl.constexpr,\n"),
        before("        acc = tl.dot(a, tl.trans(w), acc)\n", """        if INT8_G64:
            scale = tl.load(scales + gate_cols[:, None] * (RANK // 64) + offset[None, :] // 64)
            w = (w.to(tl.float32) * scale).to(a.dtype)
"""),
        ("    lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor\n"
         ") -> torch.Tensor:\n"
         '    """Triton up projection',
         """    lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor,
    weight_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    \"\"\"Triton up projection"""),
        after("    out = xn.new_empty(xn.shape[0], hidden)\n", "    if not xn.shape[0]:\n        return out\n"),
        after("        lowrank,\n        w_up,\n", "        weight_scale,\n"),
        after("        *xn.stride(),\n", "        weight_scale is not None,\n"),
    ),
    DISPATCH: (
        after("from vllm.platforms import current_platform\n",
              '\n_fi_hc_audit_pending |= _fi_hc_os.environ.get("FI_PLAN") == "run40"\n'
              "_fi_hc_int8g64_audit_pending = True\n"),
        before("        if not self.use_combine:\n            return hc_silu(", DOWN_DISPATCH),
        before("        if not lora and sm100 and self._use_hc_up_gate_mix_tcgen05:\n", UP_DISPATCH),
    ),
    LOADER: (
        after("    finalize_model_weights(model, target_device)\n",
              "    from vllm.fi_run40_hc_int8g64 import prepare_model\n\n    prepare_model(model)\n"),
    ),
}


def install(root, helpers):
    updates = {}
    for name, edits in EDITS.items():
        path = root / name
        source = path.read_text()
        if MARK in source:
            continue
        for anchor, replacement in edits:
            if source.count(anchor) != 1:
                raise ValueError(f"{name}: anchor mismatch {anchor!r}")
            source = source.replace(anchor, replacement, 1)
        updates[path] = source + f"\n{MARK}\n"
    align = root / "model_executor/layers/fused_moe/moe_align_block_size.py"
    source = align.read_text()
    audit = '_fi_moe_audit_pending |= _fi_moe_os.environ.get("FI_PLAN") == "run40"\n'
    if audit not in source:
        anchor = "from vllm.utils.math_utils import round_up\n"
        if "_fi_moe_audit_pending =" not in source or source.count(anchor) != 1:
            raise ValueError(f"{align}: MoE align audit anchor mismatch")
        updates[align] = source.replace(anchor, anchor + "\n" + audit, 1)
    for name, dest in (("run39_hc_quant.py", "run39_hc_quant.py"),
                       ("run40_hc_int8g64.py", "fi_run40_hc_int8g64.py")):
        updates[root / dest] = (helpers / name).read_text()
    for path, source in updates.items():
        compile(source, str(path), "exec")
    for path, source in updates.items():
        if not path.exists() or path.read_text() != source:
            path.write_text(source)


if __name__ == "__main__":
    spec = find_spec("vllm")
    install(Path(next(iter(spec.submodule_search_locations))), Path(__file__).resolve().parent)
