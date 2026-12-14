#!/usr/bin/env python3
"""CPU unit tests for FI_DFL_BODY=fp8 drafter body online FP8 quantization.

Proves on CPU with a stateful Cutlass-like PTPC FP8 mock:
  1. Unset / off / bf16 env makes zero changes; invalid env raises ValueError.
  2. Every targeted layer (fc + 5x qkv_proj/o_proj/gate_up_proj/down_proj + fused
     _context_kv_proj) gets its own distinct quant_method and kernel instance,
     preventing V1 CutlassFp8LinearKernel logical_output_size collisions.
  3. Non-targeted drafter modules (attention_conv, mlp_conv, candidate_selector,
     embed_tokens, lm_head) and the target model remain completely untouched.
  4. FP8 weight/scale shapes, forward output shapes, and fused _context_kv_proj
     equivalence with per-layer qkv_proj K/V slices hold across batch sizes.
  5. Per-output-channel FP8 roundtrip + dynamic per-token activation scaling
     stay within tight numeric tolerance even with 100x heterogeneous row scales.
  6. vm/patch_vllm_dflash_body.py anchors apply cleanly, compile, are idempotent,
     fail loudly on missing anchors, and sort/compose cleanly with sibling patches.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
import inspect
import logging
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

VM_DIR = Path(__file__).resolve().parent
REPO_ROOT = VM_DIR.parent
if str(VM_DIR) not in sys.path:
    sys.path.insert(0, str(VM_DIR))

import patch_vllm_dflash  # noqa: E402
import patch_vllm_dflash_body  # noqa: E402
import patch_vllm_dflash_head  # noqa: E402
import patch_vllm_dflash_suffix  # noqa: E402
import patch_vllm_dflash_vocab  # noqa: E402
import patch_vllm_dflash_width  # noqa: E402


_FP8_E4M3_MAX = 448.0


class _StubQuantizationConfig:
    pass


class _StubUnquantizedLinearMethod:
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)


class _MockLinear(nn.Module):
    """Minimal LinearBase stand-in supporting Replicated/QKV/Merged/Row shapes."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        *,
        bias: bool = False,
        params_dtype: torch.dtype = torch.bfloat16,
        quant_config: object = None,
        prefix: str = "",
        return_bias: bool = True,
        disable_tp: bool = False,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.input_size_per_partition = input_size
        self.output_size = output_size
        self.output_size_per_partition = output_size
        self.output_partition_sizes = [output_size]
        self.params_dtype = params_dtype
        self.quant_config = quant_config
        self.prefix = prefix
        self.return_bias = return_bias
        self.disable_tp = disable_tp
        self.quant_method: object = _StubUnquantizedLinearMethod()
        self.weight = nn.Parameter(
            torch.empty(output_size, input_size, dtype=params_dtype),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(
                torch.zeros(output_size, dtype=params_dtype),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor):
        out = self.quant_method.apply(self, x, self.bias)
        if self.return_bias:
            return out, None
        return out


class _MockCutlassFp8Kernel:
    """Stateful kernel mirroring CutlassFp8LinearKernel (fp8/cutlass.py:31-141).

    Like the real kernel it sets logical_output_size from weight_shape[0] at
    construction and again from weight.shape[1] in process_weights_after_loading
    (the weight arrives transposed, [K, N] col-major), and apply_weights reshapes
    the output with that cached width: the V1 hazard when shared across layers.
    """

    def __init__(self, weight_shape: tuple[int, int] | None = None) -> None:
        self.logical_output_size: int | None = (
            int(weight_shape[0]) if weight_shape is not None else None
        )
        self.processed = False

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        w = layer.weight
        assert w.ndim == 2
        self.logical_output_size = int(w.shape[1])
        self.processed = True

    def apply_weights(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.processed:
            raise RuntimeError("Kernel process_weights_after_loading was not called")
        w = layer.weight
        w_scale = layer.weight_scale
        assert w.dtype == torch.float8_e4m3fn
        assert w.stride(0) == 1, f"expected col-major stride (1, K), got {w.stride()}"
        k_in = int(w.shape[0])
        x_2d = x.reshape(-1, k_in)
        # Dynamic per-token symmetric FP8 E4M3 activation quantization.
        a_amax = x_2d.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-12)
        a_scale = (a_amax / _FP8_E4M3_MAX).to(torch.float32)
        q_x = (
            (x_2d.float() / a_scale)
            .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
            .to(torch.float8_e4m3fn)
        )
        deq_x = q_x.float() * a_scale
        deq_w = w.float() * w_scale.float().t()  # [K, N]
        out = deq_x @ deq_w
        if bias is not None:
            out = out + bias.float()
        # Mirrors CutlassFp8LinearKernel.apply_scaled_mm reshape using cached width.
        return out.view(*x.shape[:-1], self.logical_output_size).to(x.dtype)


def _git_show_ref_vllm(rel_path: str) -> str | None:
    repo = REPO_ROOT / "ref_repos" / "vllm"
    if not (repo / ".git").exists():
        return None
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "show", f"HEAD:{rel_path}"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _local_replace_parameter(
    layer: nn.Module, name: str, new: torch.Tensor | None
) -> None:
    if new is None:
        setattr(layer, name, None)
        return
    if isinstance(new, nn.Parameter):
        new = new.data
    layer.register_parameter(name, nn.Parameter(new, requires_grad=False))


def _load_vllm_ptpc_math() -> tuple[Callable[..., None] | None, str]:
    """Execute vLLM's own PTPC process_weights_after_loading on CPU.

    Pulls Fp8PtpcOnlineLinearMethod.process_weights_after_loading and its
    helpers (_fp8_max/_fp8_scale/_fp8_channel_scale/_fp8_quant_per_channel,
    quant_utils.weight_amax) verbatim from ref_repos/vllm at the VM commit, so
    the numerics tests below check the real scale axis and rounding, not a
    re-implementation. TP all-reduce, pre-processed-weights and
    replace_parameter are stubbed (TP=1, cold load).
    """
    fp8_src = _git_show_ref_vllm(
        "vllm/model_executor/layers/quantization/online/fp8.py"
    )
    qu_src = _git_show_ref_vllm(
        "vllm/model_executor/layers/quantization/utils/quant_utils.py"
    )
    if fp8_src is None or qu_src is None:
        return None, "ref_repos/vllm git objects unavailable"
    fp8_tree = ast.parse(fp8_src)
    qu_tree = ast.parse(qu_src)
    wanted = {
        "_fp8_max",
        "_fp8_scale",
        "_fp8_channel_scale",
        "_fp8_quant_per_channel",
        "_QUANT_CHUNK_ELEMS",
    }
    nodes: list[ast.stmt] = []
    method_node = None
    for node in fp8_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            nodes.append(node)
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id in wanted for t in node.targets
        ):
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "Fp8PtpcOnlineLinearMethod":
            for item in node.body:
                if (
                    isinstance(item, ast.FunctionDef)
                    and item.name == "process_weights_after_loading"
                ):
                    method_node = item
    for node in qu_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "weight_amax":
            nodes.append(node)
    if method_node is None or len(nodes) != 6:
        return None, "vLLM PTPC source layout drifted"
    nodes.append(method_node)
    module = ast.Module(body=nodes, type_ignores=[])
    ns: dict[str, object] = {
        "torch": torch,
        "Module": nn.Module,
        "get_fp8_min_max": lambda: (-_FP8_E4M3_MAX, _FP8_E4M3_MAX),
        "current_platform": types.SimpleNamespace(
            fp8_dtype=lambda: torch.float8_e4m3fn
        ),
        "is_weights_pre_processed": lambda: False,
        "amax_for_tp_weight_quant": lambda amax, is_sharded: amax,
        "_is_tp_sharded": lambda layer, *, reduces_output_dim=True: False,
        "replace_parameter": _local_replace_parameter,
        "expose_input_quant_key": lambda layer, kernel: None,
    }
    exec(compile(module, "vllm_online_fp8_ptpc", "exec"), ns)
    return ns["process_weights_after_loading"], ast.unparse(method_node)  # type: ignore[return-value]


_VLLM_PTPC_PROCESS, _VLLM_PTPC_SRC = _load_vllm_ptpc_math()


def _fallback_ptpc_process(self, layer: nn.Module) -> None:
    """Same math as vLLM 32f238dfd PTPC, used only if ref git objects are absent."""
    w = layer.weight.detach()
    amax = w.float().abs().amax(dim=-1, keepdim=True)
    scale = (amax / _FP8_E4M3_MAX).clamp_min(1.0 / (_FP8_E4M3_MAX * 512))
    q_w = (w.float() / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    _local_replace_parameter(layer, "weight", q_w.t())
    _local_replace_parameter(layer, "weight_scale", scale)
    self.fp8_linear.process_weights_after_loading(layer)


class _MockFp8PtpcOnlineLinearMethod:
    """CPU stand-in for vLLM's Fp8PtpcOnlineLinearMethod.

    create_weights mirrors OnlineLinearBase (meta weight) and builds a fresh
    kernel from the weight shape, as the real method does; the quantization
    itself runs vLLM's own process_weights_after_loading source.
    """

    process_weights_after_loading = _VLLM_PTPC_PROCESS or _fallback_ptpc_process

    def __init__(self, *, shared_kernel: _MockCutlassFp8Kernel | None = None) -> None:
        self._shared_kernel = shared_kernel
        self.fp8_linear: _MockCutlassFp8Kernel | None = shared_kernel
        self.out_dtype = torch.get_default_dtype()
        self.create_weights_calls: list[tuple[int, list[int], torch.dtype]] = []

    def get_weight_for_quantization(self, layer: nn.Module) -> torch.Tensor:
        return layer.weight

    def release_requantization_source_weights(self, layer: nn.Module) -> None:
        pass

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: object,
    ) -> None:
        self.create_weights_calls.append(
            (input_size_per_partition, list(output_partition_sizes), params_dtype)
        )
        n_out = sum(output_partition_sizes)
        # Allocate on meta device to mirror vLLM's online-method uses_meta_device path.
        meta_w = nn.Parameter(
            torch.empty(n_out, input_size_per_partition, dtype=params_dtype, device="meta"),
            requires_grad=False,
        )
        for key, val in extra_weight_attrs.items():
            setattr(meta_w, key, val)
        layer.register_parameter("weight", meta_w)
        self.fp8_linear = self._shared_kernel or _MockCutlassFp8Kernel(
            tuple(meta_w.shape)
        )

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.fp8_linear.apply_weights(layer, x, bias=bias)


class _WrongAxisPtpcMethod(_MockFp8PtpcOnlineLinearMethod):
    """Mutant: amax over the output dim -> per-input-channel scales [1, K]."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        w = layer.weight.detach().float()
        scale = (w.abs().amax(dim=0, keepdim=True) / _FP8_E4M3_MAX).clamp_min(1e-12)
        q_w = (w / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        _local_replace_parameter(layer, "weight", q_w.t())
        _local_replace_parameter(layer, "weight_scale", scale)
        self.fp8_linear.process_weights_after_loading(layer)


class _PerTensorMethod(_MockFp8PtpcOnlineLinearMethod):
    """Mutant: one scalar weight scale (what Fp8PerTensorOnlineLinearMethod does)."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        w = layer.weight.detach().float()
        scale = (w.abs().amax() / _FP8_E4M3_MAX).clamp_min(1e-12).reshape(1)
        q_w = (w / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        _local_replace_parameter(layer, "weight", q_w.t())
        _local_replace_parameter(layer, "weight_scale", scale)
        self.fp8_linear.process_weights_after_loading(layer)


class _PerTensorBroadcastMethod(_MockFp8PtpcOnlineLinearMethod):
    """Mutant with a valid [N, 1] scale shape but per-tensor values."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        w = layer.weight.detach().float()
        amax = w.abs().amax().clamp(min=1e-12)
        scale = (amax / _FP8_E4M3_MAX).expand(w.shape[0], 1).contiguous()
        q_w = (w / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
        _local_replace_parameter(layer, "weight", q_w.t())
        _local_replace_parameter(layer, "weight_scale", scale)
        self.fp8_linear.process_weights_after_loading(layer)


class _StaleKernelMethod(_MockFp8PtpcOnlineLinearMethod):
    """Mutant: the kernel keeps a stale output width after processing (V1)."""

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        type(self).__mro__[1].process_weights_after_loading(self, layer)
        self.fp8_linear.logical_output_size = 7


def _load_body_runtime() -> dict[str, object]:
    """Execute the exact BODY_FP8_RUNTIME from vm/patch_vllm_dflash_body.py on CPU."""
    ns: dict[str, object] = {
        "__builtins__": __builtins__,
        "inspect": inspect,
        "os": os,
        "Callable": Callable,
        "Any": Any,
        "torch": torch,
        "nn": nn,
        "logger": logging.getLogger("test_dflash_body"),
        "ReplicatedLinear": _MockLinear,
        "UnquantizedLinearMethod": _StubUnquantizedLinearMethod,
        "QuantizationConfig": _StubQuantizationConfig,
        "maybe_prefix": lambda prefix, name: name if not prefix else f"{prefix}.{name}",
    }
    exec(compile(patch_vllm_dflash_body.BODY_FP8_RUNTIME, "BODY_FP8_RUNTIME", "exec"), ns)
    return ns


def _stub_module_tree(
    dotted_name: str, leaf_module: types.ModuleType
) -> dict[str, types.ModuleType]:
    """Build a complete sys.modules parent-package hierarchy for offline import tests."""
    parts = dotted_name.split(".")
    mods: dict[str, types.ModuleType] = {}
    for idx in range(1, len(parts)):
        pkg_name = ".".join(parts[:idx])
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = []  # type: ignore[attr-defined]
        mods[pkg_name] = pkg
    mods[dotted_name] = leaf_module
    for idx in range(1, len(parts)):
        parent_name = ".".join(parts[:idx])
        child_name = ".".join(parts[: idx + 1])
        setattr(mods[parent_name], parts[idx], mods[child_name])
    return mods


RT = _load_body_runtime()


def _init_linear(
    linear: _MockLinear,
    *,
    std: float = 0.25,
    row_scales: torch.Tensor | None = None,
    bias_std: float = 0.0,
) -> None:
    w = torch.randn(linear.output_size, linear.input_size, dtype=torch.float32) * std
    if row_scales is not None:
        w = w * row_scales.view(-1, 1)
    linear.weight.data.copy_(w.to(linear.params_dtype))
    if linear.bias is not None and bias_std > 0.0:
        b = torch.randn(linear.output_size, dtype=torch.float32) * bias_std
        linear.bias.data.copy_(b.to(linear.params_dtype))


class _MockAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        q_size: int,
        kv_size: int,
        *,
        bias: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.q_size = q_size
        self.kv_size = kv_size
        self.qkv_proj = _MockLinear(
            hidden_size,
            q_size + 2 * kv_size,
            bias=bias,
            prefix=f"{prefix}.qkv_proj",
            return_bias=True,
        )
        self.o_proj = _MockLinear(
            q_size,
            hidden_size,
            bias=bias,
            prefix=f"{prefix}.o_proj",
            return_bias=True,
        )
        _init_linear(self.qkv_proj, bias_std=0.05 if bias else 0.0)
        _init_linear(self.o_proj, bias_std=0.05 if bias else 0.0)


class _MockMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, prefix: str = "") -> None:
        super().__init__()
        self.gate_up_proj = _MockLinear(
            hidden_size,
            2 * intermediate_size,
            bias=False,
            prefix=f"{prefix}.gate_up_proj",
            return_bias=True,
        )
        self.down_proj = _MockLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            prefix=f"{prefix}.down_proj",
            return_bias=True,
        )
        _init_linear(self.gate_up_proj)
        _init_linear(self.down_proj)


class _MockGroupedConv(nn.Module):
    def __init__(self, hidden_size: int, conv_out: int, prefix: str = "") -> None:
        super().__init__()
        self.kernel_projection = _MockLinear(
            hidden_size,
            conv_out,
            bias=False,
            prefix=f"{prefix}.kernel_projection",
            return_bias=False,
        )
        _init_linear(self.kernel_projection)


class _MockDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        q_size: int,
        kv_size: int,
        intermediate_size: int,
        *,
        bias: bool = False,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = _MockAttention(
            hidden_size, q_size, kv_size, bias=bias, prefix=f"{prefix}.self_attn"
        )
        self.mlp = _MockMLP(hidden_size, intermediate_size, prefix=f"{prefix}.mlp")
        self.attention_conv = _MockGroupedConv(
            hidden_size, 32, prefix=f"{prefix}.attention_conv"
        )
        self.mlp_conv = _MockGroupedConv(hidden_size, 32, prefix=f"{prefix}.mlp_conv")


class _MockCandidateSelector(nn.Module):
    def __init__(self, hidden_size: int, rank: int = 16) -> None:
        super().__init__()
        self.hidden_projection = _MockLinear(
            hidden_size,
            rank,
            bias=False,
            prefix="model.candidate_selector.hidden_projection",
            return_bias=False,
        )
        _init_linear(self.hidden_projection)


class _MockTargetModel(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed_tokens = _MockLinear(
            hidden_size, vocab_size, bias=False, return_bias=False
        )
        self.lm_head = _MockLinear(
            hidden_size, vocab_size, bias=False, return_bias=False
        )
        self.dense_proj = _MockLinear(
            hidden_size, hidden_size, bias=False, return_bias=False
        )
        _init_linear(self.embed_tokens)
        _init_linear(self.lm_head)
        _init_linear(self.dense_proj)


class _MockDFlash2Inner(nn.Module):
    def __init__(
        self,
        target: _MockTargetModel,
        *,
        num_layers: int = 5,
        hidden_size: int = 64,
        q_size: int = 128,
        kv_size: int = 32,
        intermediate_size: int = 144,
        num_aux_layers: int = 5,
        attention_bias: bool = False,
    ) -> None:
        super().__init__()
        self.use_aux_hidden_state = True
        self._context_kv_proj: nn.Module | None = None
        self.embed_tokens = target.embed_tokens
        self.fc = _MockLinear(
            hidden_size * num_aux_layers,
            hidden_size,
            bias=False,
            prefix="model.fc",
            return_bias=False,
        )
        _init_linear(self.fc)
        self.layers = nn.ModuleList(
            [
                _MockDecoderLayer(
                    hidden_size,
                    q_size,
                    kv_size,
                    intermediate_size,
                    bias=attention_bias,
                    prefix=f"model.layers.{i}",
                )
                for i in range(num_layers)
            ]
        )
        self.candidate_selector = _MockCandidateSelector(hidden_size)


class _MockDFlash2Model(nn.Module):
    def __init__(self, target: _MockTargetModel, **kwargs: object) -> None:
        super().__init__()
        self.model = _MockDFlash2Inner(target, **kwargs)
        self.lm_head = target.lm_head


class DFlashBodyFP8Test(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(12345)

    def _build_pair(
        self, *, attention_bias: bool = False
    ) -> tuple[_MockTargetModel, _MockDFlash2Model]:
        target = _MockTargetModel(vocab_size=256, hidden_size=64)
        draft = _MockDFlash2Model(target, attention_bias=attention_bias)
        return target, draft

    def test_env_unset_and_disabled_values_leave_model_untouched(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        target_linears = RT["_fi_dfl_body_target_linears"]
        for value in (None, "", "0", "off", "false", "no", "none", "bf16", " BF16 "):
            _, draft = self._build_pair()
            snap = {
                name: mod.weight.detach().clone()
                for name, mod in target_linears(draft)
            }
            env = {} if value is None else {"FI_DFL_BODY": value}
            with patch.dict(os.environ, env, clear=False):
                if value is None:
                    os.environ.pop("FI_DFL_BODY", None)
                converted = maybe_quantize(
                    draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod
                )
            self.assertEqual(converted, 0)
            self.assertIsNone(draft.model._context_kv_proj)
            for name, mod in target_linears(draft):
                self.assertIsInstance(mod.quant_method, _StubUnquantizedLinearMethod)
                self.assertEqual(mod.weight.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(mod.weight.detach(), snap[name]))

    def test_invalid_env_raises_value_error(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        _, draft = self._build_pair()
        for bad in ("1", "int8", "nvfp4", "fp8_bad"):
            with patch.dict(os.environ, {"FI_DFL_BODY": bad}):
                with self.assertRaisesRegex(ValueError, "FI_DFL_BODY"):
                    maybe_quantize(
                        draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod
                    )

    def test_every_targeted_layer_gets_unique_quant_method_and_kernel(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        target_linears = RT["_fi_dfl_body_target_linears"]
        target, draft = self._build_pair()

        target_snap = {
            k: v.detach().clone() for k, v in target.state_dict().items()
        }
        untouched_mods = [
            draft.lm_head,
            draft.model.embed_tokens,
            draft.model.candidate_selector.hidden_projection,
            *[layer.attention_conv.kernel_projection for layer in draft.model.layers],
            *[layer.mlp_conv.kernel_projection for layer in draft.model.layers],
        ]
        untouched_snap = [m.weight.detach().clone() for m in untouched_mods]

        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            converted = maybe_quantize(
                draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod
            )

        # 1 fc + 5 layers * (qkv_proj, o_proj, gate_up_proj, down_proj) = 21 layers.
        self.assertEqual(converted, 21)
        self.assertIsNotNone(draft.model._context_kv_proj)

        all_fp8: list[tuple[str, nn.Module, int]] = []
        for name, mod in target_linears(draft):
            all_fp8.append((name, mod, mod.output_size))
        ctx_proj = draft.model._context_kv_proj
        all_fp8.append(("model._context_kv_proj", ctx_proj, ctx_proj.output_size))
        self.assertEqual(len(all_fp8), 22)

        method_ids = set()
        kernel_ids = set()
        for name, mod, expected_out in all_fp8:
            self.assertIsInstance(mod.quant_method, _MockFp8PtpcOnlineLinearMethod)
            self.assertNotIn(id(mod.quant_method), method_ids, f"shared method on {name}")
            method_ids.add(id(mod.quant_method))

            kern = mod.quant_method.fp8_linear
            self.assertNotIn(id(kern), kernel_ids, f"shared kernel on {name}")
            kernel_ids.add(id(kern))
            self.assertEqual(kern.logical_output_size, expected_out, name)

        # Non-targeted drafter modules remain BF16 unquantized.
        for mod, orig_w in zip(untouched_mods, untouched_snap, strict=True):
            self.assertIsInstance(mod.quant_method, _StubUnquantizedLinearMethod)
            self.assertEqual(mod.weight.dtype, torch.bfloat16)
            self.assertTrue(torch.equal(mod.weight.detach(), orig_w))

        # Target model is 100% untouched.
        for k, orig_v in target_snap.items():
            self.assertTrue(torch.equal(target.state_dict()[k], orig_v), k)

    def test_fp8_nofc_keeps_fc_bf16_and_quantizes_the_rest(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        _, draft = self._build_pair()
        fc_w = draft.model.fc.weight.detach().clone()
        with patch.dict(os.environ, {"FI_DFL_BODY": " FP8_NoFC "}):
            converted = maybe_quantize(
                draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod
            )
        self.assertEqual(converted, 20)
        self.assertIsInstance(draft.model.fc.quant_method, _StubUnquantizedLinearMethod)
        self.assertTrue(torch.equal(draft.model.fc.weight.detach(), fc_w))
        self.assertIsNotNone(draft.model._context_kv_proj)
        for name, mod in RT["_fi_dfl_body_target_linears"](draft, include_fc=False):
            self.assertEqual(mod.weight.dtype, torch.float8_e4m3fn, name)

    def test_shared_quant_method_or_kernel_rejected_and_v1_reproduced(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]

        # 1) Directly reproduce V1: applying a kernel sized for qkv_proj (192) to
        #    gate_up_proj (288) fails with a reshape RuntimeError.
        _, draft = self._build_pair()
        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            maybe_quantize(draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod)
        qkv = draft.model.layers[0].self_attn.qkv_proj
        gate_up = draft.model.layers[0].mlp.gate_up_proj
        x = torch.randn(7, 64, dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "shape"):
            qkv.quant_method.apply(gate_up, x)

        # 2) A broken factory returning the same quant_method is rejected at load.
        _, draft2 = self._build_pair()
        shared_method = _MockFp8PtpcOnlineLinearMethod()
        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            with self.assertRaisesRegex(RuntimeError, "reused a quant_method"):
                maybe_quantize(draft2, quant_method_factory=lambda: shared_method)

        # 3) A broken factory returning distinct methods sharing one kernel is rejected.
        _, draft3 = self._build_pair()
        shared_kernel = _MockCutlassFp8Kernel()
        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            with self.assertRaisesRegex(RuntimeError, "reused an fp8_linear kernel"):
                maybe_quantize(
                    draft3,
                    quant_method_factory=lambda: _MockFp8PtpcOnlineLinearMethod(
                        shared_kernel=shared_kernel
                    ),
                )

    def test_shapes_and_fused_context_kv_equivalence(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        _, draft = self._build_pair()

        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            maybe_quantize(draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod)

        # Check exact FP8 col-major weight [K, N], scale [N, 1], and forward shapes.
        expected_shapes = [
            (draft.model.fc, 320, 64, False),
            (draft.model.layers[0].self_attn.qkv_proj, 64, 192, True),
            (draft.model.layers[0].self_attn.o_proj, 128, 64, True),
            (draft.model.layers[0].mlp.gate_up_proj, 64, 288, True),
            (draft.model.layers[0].mlp.down_proj, 144, 64, True),
            (draft.model._context_kv_proj, 64, 5 * 2 * 32, False),
        ]
        for mod, k_in, n_out, returns_tuple in expected_shapes:
            self.assertEqual(mod.weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(tuple(mod.weight.shape), (k_in, n_out))
            self.assertEqual(mod.weight.stride(), (1, k_in))
            self.assertEqual(mod.weight_scale.dtype, torch.float32)
            self.assertEqual(tuple(mod.weight_scale.shape), (n_out, 1))
            for m_toks in (1, 7, 8):
                x = torch.randn(m_toks, k_in, dtype=torch.bfloat16)
                out = mod(x)
                if returns_tuple:
                    out = out[0]
                self.assertEqual(tuple(out.shape), (m_toks, n_out))
                self.assertEqual(out.dtype, torch.bfloat16)

        # Fused FP8 _context_kv_proj weights and scales must be bit-identical to the
        # concatenated per-layer K/V rows of qkv_proj, and forward outputs must agree.
        ctx_proj = draft.model._context_kv_proj
        expected_w = torch.cat(
            [
                layer.self_attn.qkv_proj.weight.detach()[:, 128:]
                for layer in draft.model.layers
            ],
            dim=1,
        )
        expected_s = torch.cat(
            [
                layer.self_attn.qkv_proj.weight_scale.detach()[128:, :]
                for layer in draft.model.layers
            ],
            dim=0,
        )
        self.assertTrue(
            torch.equal(
                ctx_proj.weight.detach().contiguous().view(torch.uint8),
                expected_w.contiguous().view(torch.uint8),
            )
        )
        self.assertTrue(torch.equal(ctx_proj.weight_scale.detach(), expected_s))

        x_ctx = torch.randn(8, 64, dtype=torch.bfloat16)
        fused_kv = ctx_proj(x_ctx).view(8, 5, 2, 32)
        per_layer_kv = torch.stack(
            [
                layer.self_attn.qkv_proj(x_ctx)[0][:, 128:].reshape(8, 2, 32)
                for layer in draft.model.layers
            ],
            dim=1,
        )
        torch.testing.assert_close(fused_kv, per_layer_kv, atol=2e-2, rtol=2e-2)

    def _quantize_with(
        self,
        method_cls: type,
        *,
        row_lo: float,
        std: float,
    ) -> dict[str, float]:
        """Quantize fc + layer-0 gate_up with log-spaced row magnitudes [row_lo, 1].

        Returns the worst relative error of the smallest-magnitude output row
        (FP8 vs BF16), the same row's error under a per-tensor scale, the whole-
        weight error, and the end-to-end linear output error and cosine.
        """
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        _, draft = self._build_pair()
        mods = [draft.model.fc, draft.model.layers[0].mlp.gate_up_proj]
        refs = []
        for mod in mods:
            rs = torch.logspace(
                float(torch.log10(torch.tensor(row_lo))), 0.0, mod.output_size
            )
            _init_linear(mod, std=std, row_scales=rs)
            w = mod.weight.detach().clone()
            x = torch.randn(8, mod.input_size, dtype=torch.bfloat16)
            refs.append((mod, w, x, F.linear(x.float(), w.float())))

        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            maybe_quantize(draft, quant_method_factory=method_cls)

        out = {"row0": 0.0, "row0_pt": 0.0, "w": 0.0, "y": 0.0, "cos": 1.0}
        for mod, bf16_w, x, ref_y in refs:
            w32 = bf16_w.float()
            deq_w = (mod.weight.float() * mod.weight_scale.float().t()).t()  # [N, K]
            out["w"] = max(out["w"], ((deq_w - w32).norm() / w32.norm()).item())
            out["row0"] = max(
                out["row0"], ((deq_w[0] - w32[0]).norm() / w32[0].norm()).item()
            )
            pt_scale = w32.abs().amax() / _FP8_E4M3_MAX
            pt_row0 = (
                (w32[0] / pt_scale)
                .clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
                .to(torch.float8_e4m3fn)
                .float()
                * pt_scale
            )
            out["row0_pt"] = max(
                out["row0_pt"], ((pt_row0 - w32[0]).norm() / w32[0].norm()).item()
            )
            y = mod(x)
            y = (y[0] if isinstance(y, tuple) else y).float()
            out["y"] = max(out["y"], ((y - ref_y).norm() / ref_y.norm()).item())
            out["cos"] = min(
                out["cos"],
                F.cosine_similarity(y.reshape(-1), ref_y.reshape(-1), dim=0).item(),
            )
        return out

    def test_vllm_ptpc_source_scales_per_output_row(self) -> None:
        # Guards the axis in vLLM's own code: amax over dim=-1 of the [N, K]
        # weight (one scale per output row), true-division quant, then the
        # transposed [K, N] weight handed to the kernel.
        if _VLLM_PTPC_PROCESS is None:
            self.skipTest(_VLLM_PTPC_SRC)
        src = _VLLM_PTPC_SRC
        self.assertIn("weight_amax(weight, dim=-1, keepdim=True)", src)
        self.assertIn("_fp8_channel_scale(amax)", src)
        self.assertIn("_fp8_quant_per_channel(weight, weight_scale)", src)
        self.assertIn("replace_parameter(layer, 'weight', qweight.t())", src)
        self.assertIs(
            _MockFp8PtpcOnlineLinearMethod.process_weights_after_loading,
            _VLLM_PTPC_PROCESS,
        )

    def test_per_channel_fp8_roundtrip_numerics_and_heterogeneous_rows(self) -> None:
        # 100x row spread (a realistic upper bound for one drafter projection):
        # FP8 E4M3 is floating point with ~2^15 normal range, so per-channel and
        # per-tensor scales are both accurate here (about 2-3% per row). The old
        # assertion "per-channel < per-tensor / 3 at 100x" was false for E4M3.
        r = self._quantize_with(_MockFp8PtpcOnlineLinearMethod, row_lo=1e-2, std=0.5)
        self.assertLess(r["w"], 0.04)
        self.assertLess(r["row0"], 0.05)
        self.assertLess(r["row0_pt"], 0.06)
        self.assertLess(r["y"], 0.06)
        self.assertGreater(r["cos"], 0.998)

        # 5e4x row spread: a per-tensor scale pushes the smallest rows into E4M3
        # subnormals; per-output-channel scales keep them at full precision.
        # std=100 keeps every row amax above vLLM's channel-scale floor
        # (_fp8_channel_scale clamps at 1 / (448 * 512), i.e. amax ~2e-3).
        r = self._quantize_with(_MockFp8PtpcOnlineLinearMethod, row_lo=2e-5, std=100.0)
        self.assertLess(r["row0"], 0.05)
        self.assertGreater(r["row0_pt"], 0.15)
        self.assertLess(r["row0"], r["row0_pt"] / 3.0)
        self.assertLess(r["y"], 0.06)
        self.assertGreater(r["cos"], 0.998)

    def test_mutation_per_tensor_values_caught_by_numerics(self) -> None:
        # A method with a valid [N, 1] scale shape but per-tensor values passes
        # the shape guard; the 5e4x numerics check must catch it.
        good = self._quantize_with(
            _MockFp8PtpcOnlineLinearMethod, row_lo=2e-5, std=100.0
        )
        bad = self._quantize_with(_PerTensorBroadcastMethod, row_lo=2e-5, std=100.0)
        self.assertLess(good["row0"], 0.05)
        self.assertGreater(bad["row0"], 0.15)
        self.assertGreater(bad["row0"], 3.0 * good["row0"])

    def test_mutation_wrong_axis_per_tensor_and_stale_kernel_rejected(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        for method_cls, pattern in (
            (_WrongAxisPtpcMethod, "not per-output-channel"),
            (_PerTensorMethod, "not per-output-channel"),
            (_StaleKernelMethod, "logical_output_size"),
        ):
            _, draft = self._build_pair()
            with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
                with self.assertRaisesRegex(RuntimeError, pattern, msg=method_cls.__name__):
                    maybe_quantize(draft, quant_method_factory=method_cls)

    def test_methods_built_under_weight_dtype_and_default_restored(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        _, draft = self._build_pair()
        self.assertEqual(torch.get_default_dtype(), torch.float32)
        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            maybe_quantize(draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod)
        self.assertEqual(torch.get_default_dtype(), torch.float32)
        mods = [m for _, m in RT["_fi_dfl_body_target_linears"](draft)]
        mods.append(draft.model._context_kv_proj)
        for mod in mods:
            self.assertEqual(mod.quant_method.out_dtype, torch.bfloat16)

        # A factory that raises must not leak the pinned default dtype.
        _, draft2 = self._build_pair()

        def _boom() -> object:
            raise RuntimeError("factory boom")

        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            with self.assertRaisesRegex(RuntimeError, "factory boom"):
                maybe_quantize(draft2, quant_method_factory=_boom)
        self.assertEqual(torch.get_default_dtype(), torch.float32)

    def test_bias_preserved_through_fp8_conversion(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        _, draft = self._build_pair(attention_bias=True)
        qkv0 = draft.model.layers[0].self_attn.qkv_proj
        orig_bias = qkv0.bias.detach().clone()
        x = torch.randn(7, 64, dtype=torch.bfloat16)
        ref_out = qkv0(x)[0]

        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            maybe_quantize(draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod)

        self.assertIsNotNone(qkv0.bias)
        self.assertTrue(torch.equal(qkv0.bias.detach(), orig_bias))
        fp8_out = qkv0(x)[0]
        rel_err = (fp8_out.float() - ref_out.float()).norm() / ref_out.float().norm()
        self.assertLess(rel_err.item(), 0.06)

        # Fused context KV projection also preserves and matches per-layer K/V biases.
        fused_kv = draft.model._context_kv_proj(x).view(7, 5, 2, 32)
        per_layer_kv = torch.stack(
            [
                layer.self_attn.qkv_proj(x)[0][:, 128:].reshape(7, 2, 32)
                for layer in draft.model.layers
            ],
            dim=1,
        )
        torch.testing.assert_close(fused_kv, per_layer_kv, atol=2e-2, rtol=2e-2)

    def test_idempotent_second_call_does_not_double_quantize(self) -> None:
        maybe_quantize = RT["_fi_dfl_body_maybe_quantize"]
        _, draft = self._build_pair()
        with patch.dict(os.environ, {"FI_DFL_BODY": "fp8"}):
            first = maybe_quantize(
                draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod
            )
            fc_w = draft.model.fc.weight.detach().contiguous().view(torch.uint8).clone()
            fc_s = draft.model.fc.weight_scale.detach().clone()
            fc_qm = draft.model.fc.quant_method
            second = maybe_quantize(
                draft, quant_method_factory=_MockFp8PtpcOnlineLinearMethod
            )
        self.assertEqual(first, 21)
        self.assertEqual(second, 0)
        self.assertIs(draft.model.fc.quant_method, fc_qm)
        self.assertTrue(
            torch.equal(
                draft.model.fc.weight.detach().contiguous().view(torch.uint8), fc_w
            )
        )
        self.assertTrue(torch.equal(draft.model.fc.weight_scale.detach(), fc_s))

    def test_make_quant_method_is_ptpc_fresh_and_never_falls_back(self) -> None:
        make_qm = RT["_fi_dfl_body_make_quant_method"]
        stub_online_mod = types.ModuleType(
            "vllm.model_executor.layers.quantization.online.fp8"
        )
        stub_online_mod.Fp8PtpcOnlineLinearMethod = _MockFp8PtpcOnlineLinearMethod
        online_tree = _stub_module_tree(
            "vllm.model_executor.layers.quantization.online.fp8", stub_online_mod
        )
        with patch.dict(sys.modules, online_tree):
            m1 = make_qm()
            m2 = make_qm()
        self.assertIsInstance(m1, _MockFp8PtpcOnlineLinearMethod)
        self.assertIsNot(m1, m2)

        # No PTPC method -> fail loudly (the old Fp8LinearMethod(Fp8Config(
        # is_checkpoint_fp8_serialized=False)) fallback raises at 32f238dfd).
        with patch.dict(
            sys.modules,
            {
                **online_tree,
                "vllm.model_executor.layers.quantization.online.fp8": None,
            },
        ):
            with self.assertRaisesRegex(RuntimeError, "Fp8PtpcOnlineLinearMethod"):
                make_qm()

    def test_ref_vllm_online_fp8_api_matches_patch_assumptions(self) -> None:
        src = _git_show_ref_vllm(
            "vllm/model_executor/layers/quantization/online/fp8.py"
        )
        fp8_cfg = _git_show_ref_vllm("vllm/model_executor/layers/quantization/fp8.py")
        if src is None or fp8_cfg is None:
            self.skipTest("ref_repos/vllm git objects unavailable")
        tree = ast.parse(src)
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "Fp8PtpcOnlineLinearMethod"
        )
        init = next(
            n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"
        )
        # Zero required constructor args (activation key defaults to per-token).
        self.assertEqual(len(init.args.args) - 1, len(init.args.defaults))
        # The kernel is built per create_weights call (fresh per layer).
        cw = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "create_weights"
        )
        self.assertIn("self.fp8_linear = init_fp8_linear_kernel(", ast.unparse(cw))
        # The removed fallback could never have worked at this commit.
        self.assertIn("no longer supports online", fp8_cfg)

    def test_patch_anchors_idempotency_and_composition_on_ref_vllm(self) -> None:
        # 1) Verify sorted apply order matches smoke_vllm.py's sorted() loop.
        patch_names = [
            "patch_vllm_bi.py",
            "patch_vllm_dflash.py",
            "patch_vllm_dflash_body.py",
            "patch_vllm_dflash_head.py",
            "patch_vllm_dflash_suffix.py",
            "patch_vllm_dflash_vocab.py",
            "patch_vllm_dflash_width.py",
            "patch_vllm_gdn_replay.py",
        ]
        ordered = sorted(patch_names)
        self.assertLess(
            ordered.index("patch_vllm_dflash.py"),
            ordered.index("patch_vllm_dflash_body.py"),
        )
        self.assertLess(
            ordered.index("patch_vllm_dflash_body.py"),
            ordered.index("patch_vllm_dflash_head.py"),
        )

        # 2) Zero file overlap with all sibling DFlash patches.
        body_files = set(patch_vllm_dflash_body.EDITS)
        for sibling in (
            patch_vllm_dflash,
            patch_vllm_dflash_head,
            patch_vllm_dflash_suffix,
            patch_vllm_dflash_vocab,
            patch_vllm_dflash_width,
        ):
            self.assertEqual(
                body_files & set(sibling.EDITS),
                set(),
                f"unexpected file overlap with {sibling.__name__}",
            )
            checks = getattr(sibling, "CHECKS", {})
            self.assertEqual(
                body_files & set(checks),
                set(),
                f"unexpected CHECKS overlap with {sibling.__name__}",
            )

        # 3) Apply anchors to ref_repos/vllm, verify compile, idempotency, and fail-loud.
        vllm_root = REPO_ROOT / "ref_repos" / "vllm" / "vllm"
        if not vllm_root.is_dir():
            self.skipTest("ref_repos/vllm/vllm not present")

        for rel_path, edits in patch_vllm_dflash_body.EDITS.items():
            src_path = vllm_root / rel_path
            if not src_path.is_file():
                self.fail(f"Expected reference vLLM file missing: {src_path}")
            original = src_path.read_text(encoding="utf-8")

            patched = patch_vllm_dflash_body.patched_source(src_path, original, edits)
            self.assertNotEqual(patched, original)
            self.assertEqual(patched.count(patch_vllm_dflash_body.MARKER), 1)

            repatched = patch_vllm_dflash_body.patched_source(src_path, patched, edits)
            self.assertEqual(repatched, patched)

            for desc, before, _ in edits:
                corrupted = original.replace(before, "# drifted anchor\n", 1)
                with self.assertRaises(ValueError, msg=f"anchor '{desc}' did not raise"):
                    patch_vllm_dflash_body.patched_source(src_path, corrupted, edits)


if __name__ == "__main__":
    unittest.main(verbosity=2)
