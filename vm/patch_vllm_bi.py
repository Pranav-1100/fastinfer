#!/usr/bin/env python3
"""Install the FI_BI_M8 source patches with the VM's venv Python."""

import ast
import fcntl
import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile
from textwrap import dedent, indent

MARKER = "# fastinfer: FI_BI_M8 v1"
LAYERS = "model_executor/layers/"
NVIDIA = "models/qwen4_exp/nvidia/"

# Installed in layers/utils.py before the first patched GEMM entry point.
DENSE_HELPERS = '''
FI_BI_M8 = os.environ.get("FI_BI_M8") == "1"
_fi_bi_zeros = {}


def fi_bi_linear_enabled(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        FI_BI_M8
        and not envs.VLLM_BATCH_INVARIANT
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and x.dim() == weight.dim() == 2
        and 1 <= x.shape[0] <= 8
    )


def _fi_bi_pad_rows(x: torch.Tensor) -> torch.Tensor:
    # The cache holds only immutable zeros, initialized on the consuming stream.
    # The GEMM input has its own storage, including during graph replay.
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        key = (stream, x.dtype, x.shape[1])
        zeros = _fi_bi_zeros.get(key)
        if zeros is None:
            zeros = x.new_zeros((8, x.shape[1]))
            # A cold capture owns this allocation. Never cache graph memory.
            if not torch.cuda.is_current_stream_capturing():
                _fi_bi_zeros[key] = zeros
        return torch.cat((x, zeros[: 8 - x.shape[0]]), dim=0)


def _fi_bi_pad_rows_fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((8, x.shape[1]))


def _fi_bi_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    return torch.nn.functional.linear(_fi_bi_pad_rows(x), weight, bias)[: x.shape[0]]


def _fi_bi_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    return x.new_empty((x.shape[0], weight.shape[0]))


direct_register_custom_op(
    op_name="fi_bi_pad_rows",
    op_func=_fi_bi_pad_rows,
    fake_impl=_fi_bi_pad_rows_fake,
)
direct_register_custom_op(
    op_name="fi_bi_linear",
    op_func=_fi_bi_linear,
    fake_impl=_fi_bi_linear_fake,
)


'''.lstrip()

MOE_ENTRY = '''
if (
    _fi_bi_os.environ.get("FI_BI_M8") == "1"
    and current_platform.is_cuda()
    and dtype is None
    and not block_shape
    and w2_shape[0] in (256, 257)
    and w2_shape[-1] == 512
    and top_k in (8, 9)
    and 1 <= M <= 8
):
    M = 8
'''

GATE_WRAPPER = '''
def forward(self, x: torch.Tensor):
    if FI_BI_M8 and self.is_unquantized and fi_bi_linear_enabled(x, self.weight):
        output = self._fi_bi_forward(torch.ops.vllm.fi_bi_pad_rows(x))
        if isinstance(output, tuple):
            logits, bias = output
            return logits[: x.shape[0]], bias
        return output[: x.shape[0]]
    return self._fi_bi_forward(x)

'''


class Patch:
    def __init__(self, path, source):
        self.path = path
        self.source = source
        self.changes = []

    def replace(self, label, old, new):
        count = self.source.count(old)
        if count != 1:
            raise ValueError(f"{self.path}: {label}: expected one anchor, found {count}")
        if old == new:
            raise ValueError(f"{self.path}: {label}: anchor has an unexpected form")
        offset = self.source.index(old)
        line = self.source.count("\n", 0, offset) + 1
        self.source = self.source.replace(old, new, 1)
        self.changes.append(f"{self.path}:{line}: {label}")

    def before(self, label, anchor, insertion):
        self.replace(label, anchor, insertion + anchor)

    def function(self, name, args, cls=None):
        nodes = ast.parse(self.source, filename=self.path).body
        if cls is not None:
            nodes = next(
                (node.body for node in nodes
                 if isinstance(node, ast.ClassDef) and node.name == cls),
                [],
            )
        matches = [node for node in nodes
                   if isinstance(node, ast.FunctionDef) and node.name == name]
        if len(matches) == 1:
            node = matches[0]
            actual = [arg.arg for arg in (*node.args.posonlyargs, *node.args.args,
                                          *node.args.kwonlyargs)]
            if actual == args and not node.args.vararg and not node.args.kwarg:
                return node
        raise ValueError(f"{self.path}: missing {name} with parameters {args}")

    def insert_line(self, label, line, insertion):
        lines = self.source.splitlines(keepends=True)
        lines.insert(line - 1, insertion)
        self.source = "".join(lines)
        self.changes.append(f"{self.path}:{line}: {label}")


def patch_dense(p):
    p.before("import environment support", "from collections.abc import Callable\n", "import os\n")
    p.before("register graph-safe padding and fixed-M linear",
             "def cuda_flashinfer_bf16_gemm_impl(\n", DENSE_HELPERS)
    p.before(
        "route explicit FlashInfer BF16 linear through fixed-M fallback",
        "    backend_spec = _get_flashinfer_bf16_backend(vllm_backend)\n",
        "    if fi_bi_linear_enabled(x, weight):\n"
        "        return _fi_bi_linear(x, weight, bias)\n",
    )
    p.before(
        "route generic CUDA linear and lm_head through fixed-M cuBLAS",
        "    # The op picks the config from the token count at runtime, so the choice\n",
        "    if fi_bi_linear_enabled(x, weight):\n"
        "        return torch.ops.vllm.fi_bi_linear(x, weight, bias)\n",
    )


def patch_skinny(p):
    p.before(
        "import the common small-M linear helpers",
        "from vllm.model_executor.layers.vocab_parallel_embedding import (\n",
        "from vllm.model_executor.layers.utils import (\n"
        "    _fi_bi_linear,\n"
        "    _fi_bi_pad_rows,\n"
        "    fi_bi_linear_enabled,\n"
        ")\n",
    )
    p.before(
        "pin Qwen4 sm_120 GEMMs to their M=8 plan or fixed-M cuBLAS",
        "    config = None if plan is None else plan.get(x.shape[0])\n",
        indent(dedent('''
            if fi_bi_linear_enabled(x, weight):
                config = (
                    plan.get(8)
                    if current_platform.get_device_capability() == (12, 0)
                    and plan is not None
                    else None
                )
                if config is not None and shape_dynamic_skinny_gemm.is_available():
                    padded = _fi_bi_pad_rows(x)
                    if _runtime_ok(padded, weight, config):
                        result = shape_dynamic_skinny_gemm(padded, weight, config)
                        return result[: x.shape[0]]
                return _fi_bi_linear(x, weight, None)
        ''').lstrip("\n"), "    "),
    )


def patch_hc_triton(p):
    p.before("import environment support", "from dataclasses import dataclass\n", "import os\n")
    p.replace(
        "pin Triton hc_down_silu BLOCK_M and split-K selection",
        "    block_m = min(triton.next_power_of_2(num_tokens), 32)\n",
        '    if os.environ.get("FI_BI_M8") == "1" and 1 <= num_tokens <= 8:\n'
        "        num_tokens = 8\n"
        "        block_m = 16\n"
        "    else:\n"
        "        block_m = min(triton.next_power_of_2(num_tokens), 32)\n",
    )


def patch_hc_cute(p):
    p.before(
        "import the common runtime flag", "from vllm.platforms import current_platform\n",
        "from vllm.model_executor.layers.utils import FI_BI_M8\n",
    )
    p.before(
        "share the sm_120 CuTe dispatch and warmup predicate",
        "# FMA: (backend, M, K, threadblock_size); MMA:",
        "def _fi_bi_hc_down(m: int, k: int) -> bool:\n"
        "    return (\n"
        "        FI_BI_M8 and 1 <= m <= 8 and k >= 2048\n"
        "        and current_platform.is_device_capability_family(120)\n"
        "    )\n\n\n",
    )
    p.before(
        "pin the sm_120 CuTe compile key",
        "        if m <= 4 or self.k < 2048:\n",
        '        if _fi_bi_hc_down(m, self.k):\n'
        '            return ("mma", *self._splitk_plans[8])\n',
    )
    p.replace(
        "launch the fixed CuTe shape and trim both results",
        "    kernel = _get_kernel(rank, hc, weight.shape[1], x.shape[0] <= 3)\n"
        "    output = kernel(x, weight)\n",
        "    m = x.shape[0]\n"
        "    k = weight.shape[1]\n"
        "    if _fi_bi_hc_down(m, k):\n"
        "        x = torch.ops.vllm.fi_bi_pad_rows(x)\n"
        "        output = _get_kernel(rank, hc, k, False)(x, weight)[:m]\n"
        "    else:\n"
        "        output = _get_kernel(rank, hc, k, m <= 3)(x, weight)\n",
    )
    p.replace(
        "warm up the same CuTe cache instance used at runtime",
        "    prefetch_ms = {1, 2, 3}\n",
        "    prefetch_ms = {m for m in (1, 2, 3) if not _fi_bi_hc_down(m, k)}\n",
    )


def patch_moe(p):
    p.before("import the runtime gate", "import torch\n", "import os as _fi_bi_os\n")
    node = p.function("try_get_optimal_moe_config",
                      ["w1_shape", "w2_shape", "top_k", "dtype", "M", "block_shape"])
    first = node.body[1] if ast.get_docstring(node) is not None else node.body[0]
    p.insert_line("use the M=8 Triton MoE config for M=1..8", first.lineno,
                  indent(MOE_ENTRY.lstrip("\n"), "    "))


def patch_gate(p):
    p.replace("import the common small-M linear predicate", "import torch\n",
              "import torch\n\n"
              "from vllm.model_executor.layers.utils import (\n"
              "    FI_BI_M8,\n"
              "    fi_bi_linear_enabled,\n"
              ")\n")
    node = p.function("forward", ["self", "x"], cls="GateLinear")
    if node.decorator_list:
        raise ValueError(f"{p.path}: expected an undecorated GateLinear.forward")
    header = p.source.splitlines(keepends=True)[node.lineno - 1]
    p.replace("retain the router's original dispatch", header,
              header.replace("def forward(", "def _fi_bi_forward(", 1))
    p.insert_line("run router projection at M=8 before returning live logits",
                  node.lineno, indent(GATE_WRAPPER.lstrip("\n"), "    ") + "\n")


def patch_qsa_indexer(p):
    p.before("import the common runtime flag", "from vllm.model_executor.warmup.",
             "from vllm.model_executor.layers.utils import FI_BI_M8\n")
    p.before(
        "add the padded query tile constexpr to the uniform scorer",
        "    DECODE_QUERY_LEN: tl.constexpr,\n",
        "    FI_BI_QUERY_TILE: tl.constexpr,\n",
    )
    p.replace(
        "pin the QSA indexer dot-product tile for small single-request decode",
        "    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)\n",
        "    DECODE_QUERY_LEN_PADDED: tl.constexpr = (\n"
        "        8 if FI_BI_QUERY_TILE else triton.next_power_of_2(DECODE_QUERY_LEN)\n"
        "    )\n",
    )
    for spaces in (12, 8):
        anchor = " " * spaces + "DECODE_QUERY_LEN=decode_query_len,"
        # Include the leading newline so the 8-space anchor cannot match 12 spaces.
        p.before(
            "apply the QSA tile predicate in " + ("warmup" if spaces == 12 else "decode"),
            "\n" + anchor + "\n",
            "\n" + " " * spaces + "FI_BI_QUERY_TILE=(\n"
            + " " * (spaces + 4) + "FI_BI_M8 and num_requests == 1\n"
            + " " * (spaces + 4) + "and 1 <= decode_query_len <= 8\n"
            + " " * (spaces + 4) + "and k_cache.dtype == torch.bfloat16\n"
            + " " * spaces + "),",
        )


PATCHES = {
    LAYERS + "utils.py": patch_dense,
    NVIDIA + "low_latency_gemm.py": patch_skinny,
    NVIDIA + "ops/hc.py": patch_hc_triton,
    NVIDIA + "ops/cute_dsl/hc_down_silu.py": patch_hc_cute,
    LAYERS + "fused_moe/fused_moe.py": patch_moe,
    LAYERS + "fused_moe/router/gate_linear.py": patch_gate,
    NVIDIA + "ops/qsa_indexer.py": patch_qsa_indexer,
}


def stage(path, data, mode):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.fi-bi-", delete=False
    ) as tmp:
        staged = Path(tmp.name)
        try:
            tmp.write(data)
            tmp.flush()
            os.fchmod(tmp.fileno(), stat.S_IMODE(mode))
        except BaseException:
            staged.unlink()
            raise
    return staged


def install(root):
    prepared = {}
    for relative in PATCHES:
        path = root / relative
        prepared[relative] = (path, path.read_bytes(), path.stat().st_mode)

    marked = [name for name, (_, data, _) in prepared.items()
              if MARKER.encode() in data.splitlines()]
    if marked:
        if len(marked) != len(PATCHES):
            raise ValueError("mixed FI_BI_M8 markers in installed files; restore the pinned wheel")
        for name in marked:
            print(f"Already patched {prepared[name][0]}")
        return

    # Validate all anchors and all resulting Python before touching any file.
    patched = {}
    for name, change in PATCHES.items():
        path, original, _ = prepared[name]
        patch = Patch(name, original.decode("utf-8"))
        change(patch)
        updated = (patch.source.rstrip("\n") + "\n\n" + MARKER + "\n").encode("utf-8")
        compile(updated, str(path), "exec")
        patched[name] = (updated, patch.changes)

    staged = {}
    backups = {}
    committed = []
    try:
        for name, (updated, _) in patched.items():
            path, original, mode = prepared[name]
            staged[name] = stage(path, updated, mode)
            backups[name] = stage(path, original, mode)
        try:
            for name, (path, _, _) in prepared.items():
                os.replace(staged[name], path)
                committed.append(name)
        except BaseException:
            for name in reversed(committed):
                os.replace(backups[name], prepared[name][0])
            raise
    finally:
        for tmp in (*staged.values(), *backups.values()):
            tmp.unlink(missing_ok=True)

    for _, changes in patched.values():
        for change in changes:
            print(change)
    print(f"Patched {len(patched)} files under {root}")


def main():
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found; use the venv Python after installing vLLM")
    root = Path(spec.origin).resolve().parent
    # Serialize cooperating installers without adding a lock file to the wheel.
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        install(root)
    finally:
        os.close(fd)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, SyntaxError) as exc:
        print(f"FI_BI_M8 patch failed: {exc}", file=sys.stderr)
        sys.exit(1)
