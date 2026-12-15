#!/usr/bin/env python3
"""Install experimental DFlash2 verify-row masking for NVFP4 Marlin."""

from importlib.util import find_spec
from pathlib import Path

PIN = "32f238dfd7"
MARKER = f"# fastinfer: FI_MOE_ROWMASK ({PIN})"
GPU = Path("v1/worker/gpu")
MOE = Path("model_executor/layers/fused_moe")
RUNNER = GPU / "model_runner.py"
GRAPHS = GPU / "cudagraph_utils.py"
MARLIN = MOE / "experts/marlin_moe.py"
ADAPT = GPU / "spec_decode/dflash2/fi_adapt.py"
RUNTIME = MOE / "fi_moe_rowmask.py"

RUNTIME_SOURCE = (
    f"{MARKER}\n"
    + '''"""Fixed-shape, device-only routing mask for eight-row target graphs."""

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

ROWS = 8
CONTEXT_KEY = "fi_moe_rowmask"
logger = init_logger(__name__)
_announced = False


@triton.jit
def _prepare(keep, widths, slots, queries, logits, num_reqs, rows: tl.constexpr):
    row = tl.arange(0, rows)
    req = tl.arange(0, rows)
    q_end = tl.load(queries + req + 1, req < num_reqs, 0)
    q_start = tl.load(queries + req, req < num_reqs, 0)
    l_end = tl.load(logits + req + 1, req < num_reqs, 0)
    l_start = tl.load(logits + req, req < num_reqs, 0)
    slot = tl.load(slots + req, req < num_reqs, 0)
    width = tl.load(widths + slot, req < num_reqs, 0)
    # Logit rows are a suffix of the request's query rows. Position zero
    # predicts draft token zero; position width supplies the bonus token.
    local = row[:, None] - (q_end - (l_end - l_start))[None, :]
    discard = (
        (req[None, :] < num_reqs)
        & (l_end - l_start > 1)[None, :]
        & (row[:, None] >= q_start[None, :])
        & (row[:, None] < q_end[None, :])
        & (local > width[None, :])
    )
    dead = tl.max(discard.to(tl.int32), axis=1)
    tl.store(keep + row, dead == 0)


def prepare_mask(keep, batch):
    widths = batch.fi_adapt_widths
    if widths is None or batch.has_prefill or not batch.num_draft_tokens:
        keep.fill_(True)
        return
    _prepare[(1,)](
        keep, widths, batch.idx_mapping, batch.query_start_loc,
        batch.cu_num_logits, batch.num_reqs, ROWS, num_warps=1,
    )


@triton.jit
def _mask_routes(keep, ids, weights, masked_ids, masked_weights, k: tl.constexpr):
    route = tl.arange(0, 8 * k)
    live = tl.load(keep + route // k)
    expert = tl.load(ids + route, live, -1)
    weight = tl.load(weights + route, live, 0.0)
    tl.store(masked_ids + route, expert)
    tl.store(masked_weights + route, weight)


def mask_routes(topk_ids, topk_weights):
    from torch import empty_like
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return topk_ids, topk_weights
    keep = get_forward_context().additional_kwargs.get(CONTEXT_KEY)
    if (
        keep is None
        or topk_ids.shape != (ROWS, 8)
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
    ):
        return topk_ids, topk_weights

    ids, weights = empty_like(topk_ids), empty_like(topk_weights)
    _mask_routes[(1,)](keep, topk_ids, topk_weights, ids, weights, 8, num_warps=1)
    global _announced
    if not _announced:
        # Host-only, at capture: proof for the run audit that the hook is live.
        _announced = True
        logger.info("FI_MOE_ROWMASK active: Marlin routes masked in 8-row FULL graph")
    return ids, weights
'''
)

INIT = "        self.fast_prefill: FastPrefillHelper | None = None\n"
REPLAY = """            self.kv_connector.pre_forward(
                scheduler_output, input_batch, attn_metadata=attn_metadata
            )
"""
CAPTURE = """                    is_padding=is_padding,
                ):
                    if cg_mode == CUDAGraphMode.PIECEWISE:
"""
SIGNATURE = """    mul_topk_weights_in_gemm2: bool = True,
) -> torch.Tensor:
    \"\"\"This function computes a Mixture of Experts"""
ALIGN = """    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        topk_ids,
        block_size_m,
        global_num_experts,
        expert_map,
        ignore_invalid_experts=True,
    )
"""
FINALIZE = """    if moe_sum is None:
        if expert_map is not None:
"""
APPLY = "                mul_topk_weights_in_gemm2=not hooked,\n"


def before(anchor, insertion):
    return anchor, insertion + anchor


EDITS = {
    RUNNER: (
        before(
            INIT,
            f"""        {MARKER}
        from os import getenv as fi_rowmask_getenv

        self.input_buffers.fi_moe_rowmask = None
        if fi_rowmask_getenv("FI_MOE_ROWMASK") == "1":
            if (fi_rowmask_getenv("FI_DFL_ADAPT") != "1"
                    or self.device.type != "cuda"
                    or self.compilation_config.mode != CompilationMode.NONE):
                raise ValueError(
                    "FI_MOE_ROWMASK requires FI_DFL_ADAPT=1, CUDA and CompilationMode.NONE"
                )
            from vllm.model_executor.layers.fused_moe.fi_moe_rowmask import ROWS

            self.input_buffers.fi_moe_rowmask = torch.ones(
                ROWS, dtype=torch.bool, device=self.device
            )
""",
        ),
        before(
            REPLAY,
            """            fi_keep = self.input_buffers.fi_moe_rowmask
            if fi_keep is not None and batch_desc.num_tokens == fi_keep.numel():
                from vllm.model_executor.layers.fused_moe.fi_moe_rowmask import prepare_mask

                # Refresh on every replay of this size, including dummy and
                # non-verification batches that reuse the graph.
                if dummy_run:
                    fi_keep.fill_(True)
                else:
                    prepare_mask(fi_keep, input_batch)
""",
        ),
    ),
    GRAPHS: (
        (
            CAPTURE,
            CAPTURE.replace(
                "                ):\n",
                """                ):
                    # Use the descriptor, since the same forward also runs the
                    # warmup with runtime mode NONE.
                    fi_keep = getattr(input_buffers, "fi_moe_rowmask", None)
                    if (
                        fi_keep is not None
                        and desc.cg_mode == CUDAGraphMode.FULL
                        and num_tokens == fi_keep.numel()
                    ):
                        from vllm.forward_context import get_forward_context
                        from vllm.model_executor.layers.fused_moe.fi_moe_rowmask import CONTEXT_KEY

                        get_forward_context().additional_kwargs[CONTEXT_KEY] = fi_keep
""",
                1,
            ),
        ),
    ),
    MARLIN: (
        (
            SIGNATURE,
            SIGNATURE.replace(
                ") -> torch.Tensor:",
                "    fi_rowmask_eligible: bool = False,\n) -> torch.Tensor:",
            ),
        ),
        before(
            ALIGN,
            """    fi_masked = False
    if (
        fi_rowmask_eligible
        and M == topk == block_size_m == 8
        and E == global_num_experts == 256
        and expert_map is None
        and quant_type == scalar_types.float4_e2m1f
    ):
        from vllm.model_executor.layers.fused_moe.fi_moe_rowmask import mask_routes

        ids, weights = mask_routes(topk_ids, topk_weights)
        fi_masked = ids is not topk_ids
        topk_ids, topk_weights = ids, weights

""",
        ),
        before(
            FINALIZE,
            """    if fi_masked:
        # GEMM2 deliberately leaves dropped route slots unwritten. The
        # pad-aware reducer skips those slots before reading scratch.
        ops.moe_sum(moe_output, output, topk_ids)
        return output
""",
        ),
        (APPLY, APPLY + "                fi_rowmask_eligible=not hooked,\n"),
    ),
}


def require(path, source, anchor):
    if source.count(anchor) != 1:
        raise ValueError(f"{path}: anchor mismatch for {anchor!r}")


def package_edits(package):
    require(
        ADAPT,
        (package / ADAPT).read_text() if (package / ADAPT).exists() else "",
        "# fastinfer: FI_DFL_ADAPT (32f238dfd7)",
    )
    runtime = package / RUNTIME
    installed = runtime.exists()
    if installed and runtime.read_text() != RUNTIME_SOURCE:
        raise ValueError(f"{runtime}: anchor mismatch in installed runtime")

    pending = {}
    for name, edits in EDITS.items():
        path = package / name
        source = path.read_text()
        for before, after in edits:
            if installed:
                require(path, source, after)
            else:
                if after in source:
                    raise ValueError(f"{path}: anchor mismatch, partial installation")
                require(path, source, before)
                source = source.replace(before, after, 1)
        if not installed:
            pending[path] = source
    if not installed:
        pending[runtime] = RUNTIME_SOURCE

    for path, source in pending.items():
        compile(source, str(path), "exec")
    return pending


def main():
    spec = find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found")
    package = Path(next(iter(spec.submodule_search_locations)))
    pending = package_edits(package)
    for path, source in pending.items():
        path.write_text(source)
        print(f"Patched {path}")
    if not pending:
        print(f"Already patched: {package}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        raise SystemExit(f"FI_MOE_ROWMASK patch failed: {error}")
