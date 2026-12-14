#!/usr/bin/env python3
"""Enable env-gated online FP8 quantization of the DFlash2 drafter body in vLLM 0.35.0rc1.dev647 (32f238dfd).

Env var (inactive when unset / empty / 0 / off / bf16):
  FI_DFL_BODY=fp8  At DFlash/DFlash2 drafter load (process_weights_after_loading),
                   quantize model.fc and every decoder layer's qkv_proj, o_proj,
                   gate_up_proj, and down_proj from BF16 to per-output-channel FP8
                   with dynamic per-token activation scaling, giving each layer its
                   own quant_method/kernel instance. Also builds a single fused FP8
                   context K/V projection so context commit stays 1 GEMM instead of
                   5 full QKV GEMMs. Target model, embed_tokens, lm_head, dynamic
                   conv projections, and candidate_selector stay untouched.
  FI_DFL_BODY=fp8_nofc  Same, but model.fc stays BF16: its input is the raw
                   concatenation of 5 target residual streams (activation
                   outliers), the riskiest per-token activation scale, and it is
                   only 21 MB of the 262 MB saved per round.
"""

import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile


MARKER = "# fastinfer: FI_DFL_BODY (32f238dfd)"
MODEL = "model_executor/models/qwen3_dflash.py"


BODY_FP8_RUNTIME = '''
# fastinfer: FI_DFL_BODY (32f238dfd)
_FI_DFL_BODY_FP8_DTYPES = tuple(
    dt
    for dt in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
    )
    if dt is not None
)


def _fi_dfl_body_parse_env() -> str | None:
    raw = os.environ.get("FI_DFL_BODY", "").strip()
    if not raw:
        return None
    mode = raw.lower()
    if mode in ("0", "off", "false", "no", "none", "bf16"):
        return None
    if mode in ("fp8", "fp8_nofc"):
        return mode
    raise ValueError(
        f"FI_DFL_BODY must be empty, bf16/off, fp8, or fp8_nofc; got {raw!r}"
    )


def _fi_dfl_body_is_unquantized_linear(layer: nn.Module) -> bool:
    weight = getattr(layer, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        return False
    if weight.dtype not in (torch.bfloat16, torch.float16):
        return False
    qmethod = getattr(layer, "quant_method", None)
    return qmethod is None or isinstance(qmethod, UnquantizedLinearMethod)


def _fi_dfl_body_target_linears(
    draft_model: nn.Module,
    include_fc: bool = True,
) -> list[tuple[str, nn.Module]]:
    inner = getattr(draft_model, "model", draft_model)
    targets: list[tuple[str, nn.Module]] = []
    if include_fc and getattr(inner, "use_aux_hidden_state", False):
        fc = getattr(inner, "fc", None)
        if fc is not None:
            targets.append(("model.fc", fc))
    layers = getattr(inner, "layers", None)
    if layers is None:
        return targets
    for idx, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for attr in ("qkv_proj", "o_proj"):
                mod = getattr(attn, attr, None)
                if mod is not None:
                    targets.append((f"model.layers.{idx}.self_attn.{attr}", mod))
        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            for attr in ("gate_up_proj", "down_proj"):
                mod = getattr(mlp, attr, None)
                if mod is not None:
                    targets.append((f"model.layers.{idx}.mlp.{attr}", mod))
    return targets


def _fi_dfl_body_make_quant_method() -> Any:
    """A fresh per-layer online PTPC FP8 method (never shared between layers).

    Fp8PtpcOnlineLinearMethod = per-output-channel weight scales (amax over the
    input dim of the [N, K] weight) + dynamic per-token activation scales; on
    sm_89+ CUDA it picks CutlassFp8LinearKernel, the same method and kernel as
    draft_lm_head_quantization="fp8". There is deliberately no fallback: at
    32f238dfd Fp8Config(is_checkpoint_fp8_serialized=False) raises, and a
    silent per-tensor fallback would hide a vLLM drift.
    """
    try:
        from vllm.model_executor.layers.quantization.online.fp8 import (
            Fp8PtpcOnlineLinearMethod,
        )
    except ImportError as error:
        raise RuntimeError(
            "FI_DFL_BODY=fp8 needs vLLM's online Fp8PtpcOnlineLinearMethod "
            "(vllm.model_executor.layers.quantization.online.fp8)"
        ) from error
    return Fp8PtpcOnlineLinearMethod()


def _fi_dfl_body_quantize_linear(
    name: str,
    layer: nn.Module,
    quant_method_factory: Callable[[], Any],
) -> tuple[int, int]:
    orig_weight = layer.weight.detach()
    if orig_weight.ndim != 2:
        raise ValueError(
            f"FI_DFL_BODY=fp8: expected 2D weight for {name}, "
            f"got {tuple(orig_weight.shape)}"
        )
    n_out, k_in = int(orig_weight.shape[0]), int(orig_weight.shape[1])
    bf16_bytes = orig_weight.numel() * orig_weight.element_size()
    params_dtype = getattr(layer, "params_dtype", orig_weight.dtype)

    extra_attrs: dict[str, Any] = {}
    weight_loader = getattr(layer, "weight_loader", None)
    if weight_loader is not None:
        extra_attrs["weight_loader"] = weight_loader

    # Online methods take out_dtype from the default dtype (see vLLM's
    # online/lm_head.py _quantize_copy): pin it to the weight's dtype.
    prev_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(orig_weight.dtype)
    try:
        qm = quant_method_factory()
        with torch.device(orig_weight.device):
            qm.create_weights(
                layer,
                k_in,
                [n_out],
                int(getattr(layer, "input_size", k_in)),
                int(getattr(layer, "output_size", n_out)),
                params_dtype,
                **extra_attrs,
            )
    finally:
        torch.set_default_dtype(prev_default_dtype)

    created_weight = getattr(layer, "weight", None)
    restored = nn.Parameter(orig_weight, requires_grad=False)
    if created_weight is not None:
        for attr, val in created_weight.__dict__.items():
            if not hasattr(restored, attr):
                setattr(restored, attr, val)
    layer.register_parameter("weight", restored)
    del created_weight, restored, orig_weight
    layer.quant_method = qm
    qm.process_weights_after_loading(layer)

    qweight = getattr(layer, "weight", None)
    if not isinstance(qweight, torch.Tensor) or (
        _FI_DFL_BODY_FP8_DTYPES and qweight.dtype not in _FI_DFL_BODY_FP8_DTYPES
    ):
        raise RuntimeError(
            f"FI_DFL_BODY=fp8: {name} weight did not convert to FP8 "
            f"(got dtype={getattr(qweight, 'dtype', None)})"
        )
    scale = getattr(layer, "weight_scale", None)
    if not isinstance(scale, torch.Tensor):
        raise RuntimeError(
            f"FI_DFL_BODY=fp8: {name} missing FP8 weight_scale after conversion"
        )
    # Per-output-channel: one scale per weight row ([N, 1]; CUTLASS may pad N
    # to a multiple of 16). Rejects per-tensor and per-input-channel scales.
    n_padded = (n_out + 15) // 16 * 16
    if (
        scale.ndim == 0
        or int(scale.shape[0]) not in (n_out, n_padded)
        or scale.numel() != int(scale.shape[0])
    ):
        raise RuntimeError(
            f"FI_DFL_BODY=fp8: {name} weight_scale shape {tuple(scale.shape)} is "
            f"not per-output-channel for {n_out} output rows"
        )
    # The kernel caches its output width.
    kern = getattr(qm, "fp8_linear", None)
    logical_n = getattr(kern, "logical_output_size", None)
    if logical_n is not None and int(logical_n) != n_out:
        raise RuntimeError(
            f"FI_DFL_BODY=fp8: {name} kernel logical_output_size={logical_n} "
            f"!= {n_out}"
        )
    fp8_bytes = (
        qweight.numel() * qweight.element_size() + scale.numel() * scale.element_size()
    )
    return bf16_bytes, fp8_bytes


def _fi_dfl_body_build_context_kv_proj(
    inner: nn.Module,
    quant_method_factory: Callable[[], Any],
) -> nn.Module | None:
    if getattr(inner, "_context_kv_proj", None) is not None:
        return None
    layers = getattr(inner, "layers", None)
    if not layers:
        return None
    layers_attn = [getattr(layer, "self_attn", None) for layer in layers]
    if any(
        attn is None
        or not hasattr(attn, "qkv_proj")
        or not hasattr(attn, "q_size")
        or not hasattr(attn, "kv_size")
        or not _fi_dfl_body_is_unquantized_linear(attn.qkv_proj)
        or int(attn.qkv_proj.weight.shape[0]) != int(attn.q_size) + 2 * int(attn.kv_size)
        for attn in layers_attn
    ):
        return None

    first = layers_attn[0].qkv_proj
    has_bias = getattr(first, "bias", None) is not None
    if any(
        (getattr(a.qkv_proj, "bias", None) is not None) != has_bias for a in layers_attn
    ):
        return None

    kv_weights = [
        a.qkv_proj.weight.detach()[a.q_size : a.q_size + 2 * a.kv_size]
        for a in layers_attn
    ]
    fused_kv_weight = torch.cat(kv_weights, dim=0).contiguous()
    fused_kv_bias = None
    if has_bias:
        kv_biases = [
            a.qkv_proj.bias.detach()[a.q_size : a.q_size + 2 * a.kv_size]
            for a in layers_attn
        ]
        fused_kv_bias = torch.cat(kv_biases, dim=0).contiguous()

    input_size = int(fused_kv_weight.shape[1])
    output_size = int(fused_kv_weight.shape[0])
    with torch.device(fused_kv_weight.device):
        proj = ReplicatedLinear(
            input_size,
            output_size,
            bias=has_bias,
            params_dtype=fused_kv_weight.dtype,
            quant_config=None,
            prefix=maybe_prefix(getattr(first, "prefix", ""), "fi_context_kv_proj"),
            return_bias=False,
            disable_tp=True,
        )
    proj.register_parameter(
        "weight", nn.Parameter(fused_kv_weight, requires_grad=False)
    )
    if has_bias and fused_kv_bias is not None:
        proj.register_parameter(
            "bias", nn.Parameter(fused_kv_bias, requires_grad=False)
        )
    _fi_dfl_body_quantize_linear("model._context_kv_proj", proj, quant_method_factory)
    inner._context_kv_proj = proj
    return proj


def _fi_dfl_body_maybe_quantize(
    draft_model: nn.Module,
    *,
    quant_method_factory: Callable[[], Any] | None = None,
) -> int:
    mode = _fi_dfl_body_parse_env()
    if mode is None:
        return 0

    targets = _fi_dfl_body_target_linears(draft_model, include_fc=mode == "fp8")
    if not targets:
        raise RuntimeError(
            "FI_DFL_BODY=fp8: no drafter body linear layers found to quantize"
        )

    factory = quant_method_factory or _fi_dfl_body_make_quant_method
    inner = getattr(draft_model, "model", draft_model)

    # Build the fused FP8 context K/V projection before quantizing qkv_proj
    # so context commit stays 1 FP8 GEMM instead of 5 full QKV GEMMs.
    ctx_proj = _fi_dfl_body_build_context_kv_proj(inner, factory)

    converted = 0
    skipped_already_fp8 = 0
    total_bf16_bytes = 0
    total_fp8_bytes = 0
    seen_method_ids: set[int] = set()
    seen_kernel_ids: set[int] = set()

    def _record_isolation(layer_name: str, mod: nn.Module) -> None:
        qm = getattr(mod, "quant_method", None)
        if qm is None:
            raise RuntimeError(f"FI_DFL_BODY=fp8: {layer_name} has no quant_method")
        qm_id = id(qm)
        if qm_id in seen_method_ids:
            raise RuntimeError(
                f"FI_DFL_BODY=fp8: {layer_name} reused a quant_method instance"
            )
        seen_method_ids.add(qm_id)
        kern = getattr(qm, "fp8_linear", None)
        if kern is not None:
            kern_id = id(kern)
            if kern_id in seen_kernel_ids:
                raise RuntimeError(
                    f"FI_DFL_BODY=fp8: {layer_name} reused an fp8_linear kernel instance"
                )
            seen_kernel_ids.add(kern_id)

    if ctx_proj is not None:
        _record_isolation("model._context_kv_proj", ctx_proj)

    last_method_name = "unknown"
    last_kernel_name = "none"
    for name, mod in targets:
        if _fi_dfl_body_is_unquantized_linear(mod):
            bf16_b, fp8_b = _fi_dfl_body_quantize_linear(name, mod, factory)
            total_bf16_bytes += bf16_b
            total_fp8_bytes += fp8_b
            converted += 1
            _record_isolation(name, mod)
            qm = mod.quant_method
            last_method_name = type(qm).__name__
            kern = getattr(qm, "fp8_linear", None)
            last_kernel_name = type(kern).__name__ if kern is not None else "none"
        else:
            w = getattr(mod, "weight", None)
            if isinstance(w, torch.Tensor) and w.dtype in _FI_DFL_BODY_FP8_DTYPES:
                skipped_already_fp8 += 1
            else:
                logger.warning(
                    "FI_DFL_BODY=fp8: skipping non-BF16/FP16 or already-quantized "
                    "layer %s (quant_method=%s, weight_dtype=%s)",
                    name,
                    type(getattr(mod, "quant_method", None)).__name__,
                    getattr(w, "dtype", None),
                )

    if converted == 0 and skipped_already_fp8 == 0:
        raise RuntimeError(
            "FI_DFL_BODY=fp8: expected unquantized BF16/FP16 drafter body linears "
            "but converted 0 layers"
        )

    if converted > 0:
        logger.info(
            "FI_DFL_BODY=%s quantized %d drafter body linears "
            "(fused_context_kv=%s, method=%s, kernel=%s, bf16=%.1f MiB -> fp8=%.1f MiB)",
            mode,
            converted,
            ctx_proj is not None,
            last_method_name,
            last_kernel_name,
            total_bf16_bytes / (1024 * 1024),
            total_fp8_bytes / (1024 * 1024),
        )
    return converted
'''


EDITS = {
    MODEL: (
        (
            "import stdlib helpers for FI_DFL_BODY in qwen3_dflash",
            "import io\n"
            "from collections.abc import Iterable\n",
            "import io\n"
            "import os\n"
            "from collections.abc import Callable, Iterable\n"
            "from typing import Any\n",
        ),
        (
            "install FI_DFL_BODY online FP8 drafter body runtime helpers",
            "logger = init_logger(__name__)\n"
            "\n"
            "\n"
            '_SLIDING_ATTENTION = "sliding_attention"\n',
            "logger = init_logger(__name__)\n"
            "\n"
            + BODY_FP8_RUNTIME.lstrip("\n")
            + "\n\n"
            + '_SLIDING_ATTENTION = "sliding_attention"\n',
        ),
        (
            "restrict MXFP8 _tee_context_kv in load_weights to MXFP8 offsets",
            "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
            "        proj = self._context_kv_proj\n"
            "        if proj is not None:\n"
            "            weights = self._tee_context_kv(weights)\n"
            "        loader = AutoWeightsLoader(self)\n"
            "        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)\n"
            "        if proj is not None:\n"
            "            loaded |= {\n"
            '                f"_context_kv_proj.{name}" for name, _ in proj.named_parameters()\n'
            "            }\n"
            "        return loaded\n",
            "    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:\n"
            "        proj = self._context_kv_proj\n"
            '        tee_ctx_kv = proj is not None and hasattr(self, "_context_kv_offsets")\n'
            "        if tee_ctx_kv:\n"
            "            weights = self._tee_context_kv(weights)\n"
            "        loader = AutoWeightsLoader(self)\n"
            "        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)\n"
            "        if tee_ctx_kv:\n"
            "            loaded |= {\n"
            '                f"_context_kv_proj.{name}" for name, _ in proj.named_parameters()\n'
            "            }\n"
            "        return loaded\n",
        ),
        (
            "quantize DFlash/DFlash2 body linears before building fused KV buffers",
            "    def process_weights_after_loading(self) -> None:\n"
            "        self.model._build_fused_kv_buffers()\n",
            "    def process_weights_after_loading(self) -> None:\n"
            "        _fi_dfl_body_maybe_quantize(self)\n"
            "        self.model._build_fused_kv_buffers()\n",
        ),
    ),
}


def patched_source(path, source, edits):
    marker_count = source.count(MARKER)
    if marker_count > 1:
        raise ValueError(f"{path}: expected exactly one patch marker")
    for description, before, after in edits:
        anchor = after if marker_count else before
        matches = source.count(anchor)
        if matches != 1:
            state = "patched" if marker_count else "original"
            raise ValueError(
                f"{path}: {state} anchor for '{description}' matched {matches} "
                f"times (expected 1). Anchor: {anchor!r}"
            )
    if marker_count:
        return source
    for _, before, after in edits:
        source = source.replace(before, after, 1)
    compile(source, str(path), "exec")
    return source


def replace_source(path, content):
    """Write through a sibling temp file to avoid truncating live source."""
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), stat.S_IMODE(path.stat().st_mode))
            stream.write(content)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def main():
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found. Run with the VM venv's Python.")
    package = Path(next(iter(spec.submodule_search_locations))).resolve()

    pending = []
    for relative_path, edits in EDITS.items():
        path = package / relative_path
        original = path.read_bytes()
        updated = patched_source(path, original.decode("utf-8"), edits).encode("utf-8")
        if updated != original:
            pending.append((path, original, updated, edits))

    applied = []
    try:
        for path, original, updated, _ in pending:
            replace_source(path, updated)
            applied.append((path, original))
    except OSError:
        for path, original in reversed(applied):
            try:
                replace_source(path, original)
            except OSError as error:
                print(f"Rollback failed for {path}: {error}", file=sys.stderr)
        raise

    if not pending:
        print(f"Already patched: {package}. No files changed.")
    for path, _, _, edits in pending:
        for description, _, _ in edits:
            print(f"Patched {path}: {description}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        sys.exit(f"DFlash2 draft body FP8 patch failed: {error}")
