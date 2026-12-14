"""FI_MOE_ROUTE=1 on the pinned vLLM wheel: one routing launch on small BF16 Triton MoE.

Stock topkGating already fuses scoring, top-k, renormalization and optional bias/
scale. On discrete sm_120, top-8 of 256 at M<=8 uses one expert tile per route,
in token-major order. The Triton grid already has exactly one M tile per route.
Pass None as the count pointer so both GEMMs skip the redundant scalar fill/load.
The FlashInfer CUTLASS path owns its own maps, expand and finalize internally.
"""

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import stat
import tempfile

RELATIVE = Path("model_executor/layers/fused_moe/fused_moe.py")
MARKER = "# fastinfer: FI_MOE_ROUTE (32f238dfd)"
COUNT_LOAD = """    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    if not naive_block_assignment:
"""
COUNT_FUSED = """    if num_tokens_post_padded_ptr is not None:
        num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
        if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
            return
    else:
        tl.static_assert(naive_block_assignment)
    if not naive_block_assignment:
"""
ASSIGNMENT = """    if naive_block_assignment:
        return (
            None,
            topk_ids.view(-1),
            torch.full(
"""
ASSIGNMENT_FUSED = """    if fi_route_bf16 and _fi_route_os.environ.get("FI_MOE_TRACE") == "1":
        width = str(num_tokens) if num_tokens <= 32 else ">32"
        logger.info_once("FI_MOE_TRACE effective M=%s", width, scope="local")
    if naive_block_assignment:
        if (
            _fi_route_os.environ.get("FI_MOE_ROUTE") == "1"
            and current_platform.is_cuda()
            and current_platform.is_device_capability(120, device_idx)
            and global_num_experts == 256
            and top_k_num == 8
            and 1 <= num_tokens <= 8
            and not (use_int8_w8a16 or use_int4_w4a16 or block_shape)
            and fi_route_bf16
        ):
            logger.info_once("FI_MOE_ROUTE implicit assignment M=%d", num_tokens, scope="local")
            return None, topk_ids.view(-1), None
        return (
            None,
            topk_ids.view(-1),
            torch.full(
"""
# Gate only the modular serving implementation. Functional and quantized callers
# may use a different launcher that expects a real count tensor.
EXPERTS = Path("model_executor/layers/fused_moe/experts/triton_moe.py")
CALL = """        num_align_experts = w1.shape[0] if expert_map is None else global_num_experts
        sorted_token_ids, expert_ids, num_tokens_post_padded = (
            _prepare_expert_assignment(
                topk_ids,
                config,
                num_tokens,
                top_k_num,
                num_align_experts,
                expert_map,
"""
CALL_FUSED = CALL.replace(
    "                expert_map,",
    """                expert_map,
                fi_route_bf16=(
                    hidden_states.dtype == w1.dtype == w2.dtype == torch.bfloat16
                    and self.quant_dtype is None and self._lora_context is None
                ),""",
)


def replace_once(source, old, new):
    count = source.count(old)
    if count != 1:
        raise ValueError(f"pinned route anchor matched {count} times: {old.splitlines()[0]}")
    return source.replace(old, new, 1)


def patch_fused_moe(source):
    source = replace_once(source, "import torch\n", "import torch\nimport os as _fi_route_os\n")
    source = replace_once(source, COUNT_LOAD, COUNT_FUSED)
    source = replace_once(source, ASSIGNMENT, ASSIGNMENT_FUSED)
    annotated_return = (
        "    weights_host_resident: bool = False,\n"
        ") -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:\n"
        '    """Prepare expert assignments'
    )
    source = replace_once(
        source, annotated_return, annotated_return.replace(
            ") ->", "    fi_route_bf16: bool = False,\n) ->",
        ).replace("torch.Tensor]:", "torch.Tensor | None]:"),
    )
    launcher = source.index("def invoke_fused_moe_triton_kernel(")
    tail = source.index("\ndef ", launcher + 1)
    signature = "    num_tokens_post_padded: torch.Tensor,\n"
    section = replace_once(source[launcher:tail], signature, signature.replace("Tensor,", "Tensor | None,"))
    return source[:launcher] + section + source[tail:]


def install(root):
    paths = (root / RELATIVE, root / EXPERTS)
    originals = [path.read_text() for path in paths]
    marked = [MARKER in source.splitlines() for source in originals]
    if all(marked):
        print("FI_MOE_ROUTE already installed")
        return
    if any(marked):
        raise ValueError("mixed FI_MOE_ROUTE markers on the installed wheel")
    updated = (
        patch_fused_moe(originals[0]),
        replace_once(originals[1], CALL, CALL_FUSED),
    )
    updated = [source.rstrip() + "\n\n" + MARKER + "\n" for source in updated]
    for path, source in zip(paths, updated):
        compile(source, str(path), "exec")

    staged = []

    def stage(path, source):
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
            staged.append(Path(tmp.name))
            os.fchmod(tmp.fileno(), stat.S_IMODE(path.stat().st_mode))
            tmp.write(source)
        return staged[-1]

    try:
        replacements = [stage(path, source) for path, source in zip(paths, updated)]
        backup = stage(paths[0], originals[0])
        os.replace(replacements[0], paths[0])
        try:
            os.replace(replacements[1], paths[1])
        except OSError:
            os.replace(backup, paths[0])
            raise
    finally:
        for path in staged:
            path.unlink(missing_ok=True)
    print("FI_MOE_ROUTE installed: stock topkGating + implicit Triton expert assignment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="vLLM package directory (defaults to installed package)")
    root = parser.parse_args().root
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
