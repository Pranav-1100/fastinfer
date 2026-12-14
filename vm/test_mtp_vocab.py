#!/usr/bin/env python3
"""CPU unit tests for FI_MTP_VOCAB shortlist runtime, MTPSpeculator wiring, and patch composition.

Proves on CPU with mock BF16, Qwen4 low-latency BF16, and FP8 (row-major, col-major,
and stateful CUTLASS PTPC) lm_heads:
  1. Shortlist computes only S rows (never full V) and maps local argmax back to
     exact full-vocab IDs; unused/padding rows stay -inf even under soft_cap/scale.
  2. Prompt and dynamic anchor context rows are always included (no duplicates on
     repeated note_tokens, latest-K kept on long prompts, FIFO eviction on wrap,
     fixed-address CUDA-graph safety, and in-place weight reload refresh).
  3. With K == vocab_size, shortlist output and scatter_to_full_logits match the
     original full head exactly (for both multiple and non-multiple of 64).
  4. FP8 heads (row-major [V, H], col-major [H, V], and stateful CutlassFp8LinearKernel
     with per-head logical_output_size — V1 regression) compose cleanly without
     mutating the full draft head or target lm_head.
  5. Patched MTPSpeculator wires load_draft_model, draft_logits_spec, add_request,
     reset_state, propose (with 2D [max_num_reqs, 1] last_sampled — V2 regression),
     and sample_draft (both greedy draft_logits=None and probabilistic
     draft_logits!=None without -1 column aliasing), leaving FI_MTP_VOCAB unset
     on the stock path.
  6. FI_MTP_VOCAB / FI_MTP_VOCAB_CTX / FI_MTP_VOCAB_FILE validation fails loudly
     when misconfigured (V3 regression).
  7. vm/patch_vllm_mtp_vocab.py anchors apply cleanly, compile, are idempotent,
     fail loudly on missing anchor, and compose cleanly in sorted filename order
     with all vm/patch_vllm_*.py patches.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
import io
import json
import logging
import os
from pathlib import Path
import py_compile
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

VM_DIR = Path(__file__).resolve().parent
REPO_ROOT = VM_DIR.parent
if str(VM_DIR) not in sys.path:
    sys.path.insert(0, str(VM_DIR))

import patch_vllm_mtp_vocab  # noqa: E402


class _StubUnquantizedEmbeddingMethod:
    pass


class _StubQwen4LowLatencyEmbeddingMethod(_StubUnquantizedEmbeddingMethod):
    """Mimics Qwen4ExpLowLatencyEmbeddingMethod (subclass of UnquantizedEmbeddingMethod)."""

    pass


class _StubUnquantizedLinearMethod:
    pass


class _StubLogitsProcessor:
    def __init__(
        self,
        vocab_size: int,
        scale: float = 1.0,
        soft_cap: float | None = None,
        head_dtype: torch.dtype | None = None,
    ) -> None:
        self.vocab_size = vocab_size
        self.org_vocab_size = vocab_size
        self.scale = scale
        self.soft_cap = soft_cap
        self.head_dtype = head_dtype

    def reference_logits(
        self, lm_head: nn.Module, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if getattr(lm_head, "quant_method", None) is not None and hasattr(
            lm_head.quant_method, "apply"
        ):
            logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=lm_head.bias)
        else:
            logits = F.linear(hidden_states, lm_head.weight, lm_head.bias)
        logits = logits[..., : self.org_vocab_size].clone()
        if self.soft_cap is not None:
            logits.div_(self.soft_cap)
            logits.tanh_().mul_(self.soft_cap)
        if self.scale != 1.0:
            logits.mul_(self.scale)
        return logits


class _MockBF16Head(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        low_latency: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight.clone(), requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias.clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self.num_embeddings = weight.shape[0]
        self.num_embeddings_per_partition = weight.shape[0]
        self.org_vocab_size = weight.shape[0]
        self.embedding_dim = weight.shape[1]
        self.tp_size = 1
        if low_latency:
            self.quant_method = _StubQwen4LowLatencyEmbeddingMethod()
            self._skinny_gemm_plan = {"sentinel": True}
        else:
            self.quant_method = _StubUnquantizedEmbeddingMethod()


class _MockFP8QuantMethod:
    """Mimics Fp8PtpcOnlineLinearMethod.apply on CPU for row-major or col-major FP8."""

    def __init__(self, col_major: bool) -> None:
        self.col_major = col_major
        self.last_weight_shape: tuple[int, ...] | None = None
        self.last_weight_stride: tuple[int, ...] | None = None

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w = layer.weight
        scale = layer.weight_scale
        self.last_weight_shape = tuple(w.shape)
        self.last_weight_stride = tuple(w.stride())
        if self.col_major:
            assert w.stride(0) == 1, f"expected col-major stride (1, H), got {w.stride()}"
            w_f = w.t().float() * scale.t().float()
        else:
            w_f = w.float() * scale.float()
        out = F.linear(
            x.float(),
            w_f,
            bias.float() if bias is not None else None,
        )
        return out.to(x.dtype)


class _MockFP8Head(nn.Module):
    def __init__(
        self,
        bf16_weight: torch.Tensor,
        *,
        col_major: bool = False,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        v_rows, h_dim = bf16_weight.shape
        amax = bf16_weight.float().abs().amax(dim=1, keepdim=True).clamp(min=1e-6)
        row_scale = (amax / 448.0).to(torch.float32)
        q_row = (
            (bf16_weight.float() / row_scale)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        if col_major:
            w_param = q_row.contiguous().t()  # [H, V] with stride (1, H)
            s_param = row_scale.t().contiguous()  # [1, V]
        else:
            w_param = q_row.contiguous()  # [V, H]
            s_param = row_scale.contiguous()  # [V, 1]
        self.weight = nn.Parameter(w_param, requires_grad=False)
        self.weight_scale = nn.Parameter(s_param, requires_grad=False)
        if bias is not None:
            self.bias = nn.Parameter(bias.clone(), requires_grad=False)
        else:
            self.register_parameter("bias", None)
        self.num_embeddings = v_rows
        self.num_embeddings_per_partition = v_rows
        self.org_vocab_size = v_rows
        self.embedding_dim = h_dim
        self.tp_size = 1
        self.quant_method = _MockFP8QuantMethod(col_major=col_major)


class _MockCutlassFp8Kernel:
    """Reproduces CutlassFp8LinearKernel.logical_output_size reshape (VERIFY V1)."""

    def __init__(self, output_size: int) -> None:
        self.logical_output_size = output_size
        self.calls: list[tuple[int, ...]] = []

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.calls.append(tuple(layer.weight.shape))
        weight = layer.weight.float() * layer.weight_scale.float().t()
        out = F.linear(x.float(), weight.t(), bias)
        if weight.shape[1] > self.logical_output_size:
            out = out[..., : self.logical_output_size].contiguous()
        return out.view(*x.shape[:-1], self.logical_output_size).to(x.dtype)


class _MockCutlassFP8QuantMethod:
    def __init__(self, output_size: int) -> None:
        self.fp8_linear = _MockCutlassFp8Kernel(output_size)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.fp8_linear.apply(layer, x, bias)


def _load_shortlist_runtime() -> dict[str, object]:
    """Execute the exact SHORTLIST_RUNTIME from vm/patch_vllm_mtp_vocab.py on CPU."""
    stub_triton = types.SimpleNamespace(
        jit=lambda fn=None, **kw: fn if fn is not None else (lambda f: f),
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda n: 1 << (max(1, n) - 1).bit_length(),
    )
    stub_tl = types.SimpleNamespace(constexpr=int)
    stub_envs = types.SimpleNamespace(VLLM_BATCH_INVARIANT=False)

    ns: dict[str, object] = {
        "copy": copy,
        "json": json,
        "os": os,
        "Sequence": Sequence,
        "Path": Path,
        "torch": torch,
        "F": F,
        "nn": nn,
        "envs": stub_envs,
        "init_logger": lambda name: logging.getLogger(name),
        "linear_batch_invariant": F.linear,
        "UnquantizedLinearMethod": _StubUnquantizedLinearMethod,
        "UnquantizedEmbeddingMethod": _StubUnquantizedEmbeddingMethod,
        "LogitsProcessor": _StubLogitsProcessor,
        "VllmConfig": object,
        "triton": stub_triton,
        "tl": stub_tl,
    }
    exec(
        compile(patch_vllm_mtp_vocab.SHORTLIST_RUNTIME, "<MTP_SHORTLIST_RUNTIME>", "exec"),
        ns,
    )
    return ns


RT = _load_shortlist_runtime()
Shortlist = RT["_FiMTPVocabShortlist"]


def _load_patched_mtp_speculator_cls(
    *,
    base_cls: type,
    load_eagle_fn,
    gumbel_fn,
) -> type:
    """Compile and exec the patched MTPSpeculator class on CPU with stubbed vLLM imports."""
    spec_path = (
        REPO_ROOT
        / "ref_repos"
        / "vllm"
        / "vllm"
        / patch_vllm_mtp_vocab.SPECULATOR
    )
    original = spec_path.read_text(encoding="utf-8")
    patched = patch_vllm_mtp_vocab.patched_source(
        spec_path,
        original,
        patch_vllm_mtp_vocab.EDITS[patch_vllm_mtp_vocab.SPECULATOR],
    )

    def _mod(name: str, *, is_pkg: bool = False, **attrs: object) -> types.ModuleType:
        mod = types.ModuleType(name)
        if is_pkg:
            mod.__path__ = []  # type: ignore[attr-defined]
        for k, v in attrs.items():
            setattr(mod, k, v)
        return mod

    stub_modules = {
        "vllm": _mod("vllm", is_pkg=True),
        "vllm.config": _mod("vllm.config", VllmConfig=object),
        "vllm.v1": _mod("vllm.v1", is_pkg=True),
        "vllm.v1.worker": _mod("vllm.v1.worker", is_pkg=True),
        "vllm.v1.worker.gpu": _mod("vllm.v1.worker.gpu", is_pkg=True),
        "vllm.v1.worker.gpu.sample": _mod("vllm.v1.worker.gpu.sample", is_pkg=True),
        "vllm.v1.worker.gpu.sample.greedy_argmax": _mod(
            "vllm.v1.worker.gpu.sample.greedy_argmax",
            greedy_argmax=lambda logits: logits.argmax(dim=-1),
        ),
        "vllm.v1.worker.gpu.sample.gumbel": _mod(
            "vllm.v1.worker.gpu.sample.gumbel",
            gumbel_sample=gumbel_fn,
        ),
        "vllm.v1.worker.gpu.spec_decode": _mod(
            "vllm.v1.worker.gpu.spec_decode", is_pkg=True
        ),
        "vllm.v1.worker.gpu.spec_decode.draft_logits": _mod(
            "vllm.v1.worker.gpu.spec_decode.draft_logits",
            DraftLogitsCache=object,
        ),
        "vllm.v1.worker.gpu.spec_decode.eagle": _mod(
            "vllm.v1.worker.gpu.spec_decode.eagle", is_pkg=True
        ),
        "vllm.v1.worker.gpu.spec_decode.eagle.utils": _mod(
            "vllm.v1.worker.gpu.spec_decode.eagle.utils",
            load_eagle_model=load_eagle_fn,
        ),
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar": _mod(
            "vllm.v1.worker.gpu.spec_decode.target_dependent_ar", is_pkg=True
        ),
        "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator": _mod(
            "vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator",
            TargetDependentARSpeculator=base_cls,
        ),
    }
    ns: dict[str, object] = {}
    with patch.dict(sys.modules, stub_modules):
        exec(compile(patched, str(spec_path), "exec"), ns)
    return ns["MTPSpeculator"]  # type: ignore[return-value]


class _StrictPtpcCutlassKernel:
    """Copies CutlassFp8LinearKernel.apply_weights + apply_scaled_mm shape logic (32f238dfd,
    kernels/linear/fp8/base.py + fp8/cutlass.py) and asserts cutlass_scaled_mm's layout:
    B column-major [K, N] (stride(0) == 1), Bs [N, 1] contiguous, N % 16 == 0 or padded."""

    def __init__(self, n: int) -> None:
        self.logical_output_size = n
        self.layer_param_names = ("weight", "weight_scale", "input_scale", "input_scale_ub")

    def apply_weights(self, layer, x, bias=None):
        w = getattr(layer, "weight")
        w_s = getattr(layer, "weight_scale")
        assert w.stride(0) == 1, f"B must be column-major, got stride {w.stride()}"
        assert w_s.shape == (w.shape[1], 1) and w_s.is_contiguous(), (w_s.shape, w_s.stride())
        assert getattr(layer, "input_scale", None) is None
        x_2d = x.reshape(-1, x.shape[-1])
        output_shape = [*x.shape[:-1], w.shape[1]]
        padded_n = w.shape[1]
        output_size = self.logical_output_size
        pad_n = padded_n - output_size
        out = x_2d.float() @ (w.float() * w_s.float().t())
        if pad_n > 0:
            out = out[..., :output_size].contiguous()
        return out.view(*output_shape[:-1], output_size).to(x.dtype)


class _StrictPtpcQuantMethod:
    """Fp8PtpcOnlineLinearMethod.apply (non-BI path) -> self.fp8_linear.apply_weights."""

    def __init__(self, n: int) -> None:
        self.fp8_linear = _StrictPtpcCutlassKernel(n)

    def apply(self, layer, x, bias=None):
        return self.fp8_linear.apply_weights(layer, x, bias)


def _ptpc_head(vocab_size: int, hidden_size: int) -> nn.Module:
    """Production PTPC layout after process_weights_after_loading:
    weight = qweight.t() -> [H, V] stride (1, H); weight_scale [V, 1] contiguous; input_scale None."""
    head = _MockFP8Head(torch.randn(vocab_size, hidden_size), col_major=True)
    head.weight_scale = nn.Parameter(
        head.weight_scale.detach().t().contiguous(), requires_grad=False
    )
    head.input_scale = None
    head.quant_method = _StrictPtpcQuantMethod(vocab_size)
    return head


def _load_patched_mtp_model_methods() -> type:
    """Exec the Qwen4ExpMTP methods added by EDITS[MODEL] (init_fi_mtp_vocab,
    compute_shortlist_logits, refresh_derived_weights) on a stub class."""
    import ast
    import textwrap

    src_path = REPO_ROOT / "ref_repos" / "vllm" / "vllm" / patch_vllm_mtp_vocab.MODEL
    patched = patch_vllm_mtp_vocab.patched_source(
        src_path,
        src_path.read_text(encoding="utf-8"),
        patch_vllm_mtp_vocab.EDITS[patch_vllm_mtp_vocab.MODEL],
    )
    tree = ast.parse(patched)
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Qwen4ExpMTP"
    )
    wanted = ("init_fi_mtp_vocab", "compute_shortlist_logits", "refresh_derived_weights")
    funcs = [
        textwrap.indent(ast.get_source_segment(patched, f), "    ")
        for f in cls.body
        if isinstance(f, ast.FunctionDef) and f.name in wanted
    ]
    assert len(funcs) == 3, [f.name for f in cls.body if isinstance(f, ast.FunctionDef)]
    ns = dict(RT)
    exec("class _PatchedMTPMethods:\n" + "\n".join(funcs), ns)
    return ns["_PatchedMTPMethods"]


class TestMTPVocabShortlist(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_shortlist_argmax_and_map_local_ids(self) -> None:
        vocab_size, hidden_size = 256, 16
        weight = torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.1
        bias = torch.linspace(-0.2, 0.2, vocab_size, dtype=torch.float32)

        base_ids = [3, 17, 42, 99, 130, 177, 200, 250]
        hidden = torch.zeros(2, hidden_size, dtype=torch.float32)
        hidden[0, 0] = 1.0
        hidden[1, 1] = 1.0
        weight[251, 0] = 50.0  # outside shortlist -> must NOT win
        weight[250, 0] = 20.0  # inside shortlist -> winner for row 0
        weight[17, 1] = 15.0  # inside shortlist -> winner for row 1

        head = _MockBF16Head(weight, bias=bias)
        shortlist = Shortlist(head, base_ids, vocab_size, ctx_cap=16, pad_to=64)

        # Fixed padded shape for CUDA-graph compatibility: ceil((8 + 16)/64)*64 = 64.
        self.assertEqual(shortlist.shortlist_size, 64)
        logits = shortlist.compute_logits(hidden, scale=1.25, soft_cap=30.0)
        self.assertEqual(tuple(logits.shape), (2, 64))

        # Unused context and padding slots stay -inf even after soft_cap and scale.
        self.assertTrue(torch.isneginf(logits[:, len(base_ids) :]).all())

        # Local argmax maps back to exact full-vocab IDs [250, 17].
        local_ids = logits.argmax(dim=-1)
        mapped = shortlist.map_local_ids(local_ids)
        self.assertEqual(mapped.dtype, torch.int64)
        self.assertEqual(mapped.tolist(), [250, 17])

        # Also verify 2D local_ids mapping preserves shape.
        mapped_2d = shortlist.map_local_ids(local_ids.unsqueeze(0))
        self.assertEqual(tuple(mapped_2d.shape), (1, 2))
        self.assertEqual(mapped_2d.tolist(), [[250, 17]])

        # Active shortlist logits match reference LogitsProcessor order (soft_cap then scale).
        lp = _StubLogitsProcessor(vocab_size, scale=1.25, soft_cap=30.0)
        ref_full = lp.reference_logits(head, hidden)
        restricted_ids = torch.tensor(sorted(base_ids), dtype=torch.int64)
        self.assertTrue(
            torch.allclose(
                logits[:, : len(base_ids)],
                ref_full[:, restricted_ids],
                atol=1e-6,
            )
        )

    def test_context_rows_prompt_anchor_dedup_wrap_and_fixed_addresses(self) -> None:
        vocab_size, hidden_size = 300, 16
        weight = torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.05
        base_ids = list(range(32))
        head = _MockBF16Head(weight)
        shortlist = Shortlist(head, base_ids, vocab_size, ctx_cap=8, pad_to=64)

        w_ptr = shortlist.proxy.weight.data_ptr()
        ids_ptr = shortlist.shortlist_ids.data_ptr()

        rare_prompt_tokens = [211, 233, 249]
        hidden = torch.zeros(3, hidden_size, dtype=torch.float32)
        for row_i, tok in enumerate(rare_prompt_tokens):
            hidden[row_i, row_i] = 1.0
            weight[tok, row_i] = 25.0
        head.weight.data.copy_(weight)

        # Before noting prompt, rare tokens are NOT reachable.
        pre_ids = shortlist.map_local_ids(shortlist.compute_logits(hidden).argmax(dim=-1))
        for row_i, tok in enumerate(rare_prompt_tokens):
            self.assertNotEqual(pre_ids[row_i].item(), tok)

        # Note prompt with base tokens, duplicates, OOB values, and rare tokens.
        shortlist.note_prompt([-5, 0, 1, 211, 233, 211, 9999, 249, 233, 5])
        active_ids = [int(t) for t in shortlist.shortlist_ids.tolist() if t >= 0]
        self.assertEqual(len(active_ids), len(set(active_ids)))
        for tok in rare_prompt_tokens:
            self.assertIn(tok, active_ids)

        post_ids = shortlist.map_local_ids(shortlist.compute_logits(hidden).argmax(dim=-1))
        self.assertEqual(post_ids.tolist(), rare_prompt_tokens)

        # Dynamic anchor update: insert 288 once even when repeated in the same and next call (V5a).
        hidden_anchor = torch.zeros(1, hidden_size, dtype=torch.float32)
        hidden_anchor[0, 5] = 1.0
        head.weight.data[288, 5] = 30.0
        shortlist.note_tokens(torch.tensor([288, 288, -1, 0], dtype=torch.int64))
        cursor_after_first = int(shortlist.ctx_cursor.item())
        shortlist.note_tokens(torch.tensor([288], dtype=torch.int64))
        self.assertEqual(int(shortlist.ctx_cursor.item()), cursor_after_first)
        self.assertEqual(shortlist.shortlist_ids.tolist().count(288), 1)
        anchor_id = shortlist.map_local_ids(
            shortlist.compute_logits(hidden_anchor).argmax(dim=-1)
        )
        self.assertEqual(anchor_id[0].item(), 288)

        # Ring wrap (ctx_cap=8): adding 8 more rare tokens evicts oldest while preserving base.
        extra = list(range(150, 158))
        shortlist.note_tokens(torch.tensor(extra, dtype=torch.int64))
        ctx_slice = shortlist.shortlist_ids[32:40].tolist()
        self.assertEqual(set(ctx_slice), set(extra))
        self.assertEqual(int(shortlist.in_shortlist[211].item()), 0)
        for b in base_ids:
            self.assertEqual(int(shortlist.in_shortlist[b].item()), 1)

        # Reset clears context rows in place and keeps fixed buffer addresses.
        shortlist.reset_context()
        self.assertTrue((shortlist.shortlist_ids[32:40] == -1).all())
        self.assertEqual(int((shortlist.in_shortlist == 2).sum().item()), 0)
        self.assertEqual(int(shortlist.ctx_cursor.item()), 0)
        self.assertEqual(shortlist.proxy.weight.data_ptr(), w_ptr)
        self.assertEqual(shortlist.shortlist_ids.data_ptr(), ids_ptr)

    def test_prompt_keeps_latest_distinct_tokens_at_capacity(self) -> None:
        # V5b regression: 2 * ctx_cap novel prompt tokens keeps the latest ctx_cap distinct ones.
        head = _MockBF16Head(torch.randn(64, 8))
        shortlist = Shortlist(head, [0, 1], 64, ctx_cap=4, pad_to=64)
        shortlist.note_prompt([10, 11, 12, 13, 14, 15, 16, 17, 1, 17])
        self.assertEqual(shortlist.shortlist_ids[2:6].tolist(), [14, 15, 16, 17])

    def test_k_equals_vocab_identical_to_original(self) -> None:
        for vocab_size in (128, 100):
            hidden_size = 24
            weight = torch.randn(vocab_size, hidden_size, dtype=torch.float32)
            bias = torch.randn(vocab_size, dtype=torch.float32)
            hidden = torch.randn(7, hidden_size, dtype=torch.float32)
            head = _MockBF16Head(weight, bias=bias)
            lp = _StubLogitsProcessor(vocab_size, scale=0.8, soft_cap=25.0)

            shortlist = Shortlist(
                head,
                list(range(vocab_size)),
                vocab_size,
                ctx_cap=1024,
                pad_to=64,
            )
            self.assertEqual(shortlist.base_len, vocab_size)
            self.assertEqual(shortlist.ctx_cap, 0)

            short_logits = shortlist.compute_logits(
                hidden, scale=lp.scale, soft_cap=lp.soft_cap
            )
            ref_logits = lp.reference_logits(head, hidden)

            self.assertTrue(
                torch.equal(
                    shortlist.map_local_ids(short_logits.argmax(dim=-1)),
                    ref_logits.argmax(dim=-1),
                )
            )
            scattered = shortlist.scatter_to_full_logits(short_logits)
            self.assertTrue(torch.equal(scattered, ref_logits))

    def test_low_latency_embedding_method_subclass_bf16_untouched(self) -> None:
        vocab_size, hidden_size = 192, 16
        weight = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16)
        orig_weight = weight.clone()
        target_head = _MockBF16Head(weight, low_latency=True)

        base_ids = list(range(48)) + [150, 151]
        shortlist = Shortlist(target_head, base_ids, vocab_size, ctx_cap=16, pad_to=64)
        self.assertTrue(shortlist._is_unquantized)
        self.assertFalse(hasattr(shortlist.proxy, "_skinny_gemm_plan"))
        self.assertEqual(shortlist.shortlist_size, 128)

        hidden = torch.randn(3, hidden_size, dtype=torch.bfloat16)
        logits = shortlist.compute_logits(hidden)
        self.assertEqual(tuple(logits.shape), (3, 128))
        # Target head weights and plan remain completely untouched.
        self.assertTrue(torch.equal(target_head.weight.data, orig_weight))
        self.assertEqual(target_head._skinny_gemm_plan, {"sentinel": True})

    def test_fp8_head_row_major_and_col_major_no_source_mutation(self) -> None:
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn unavailable")

        vocab_size, hidden_size = 192, 16
        for col_major in (False, True):
            bf16_w = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16) * 0.2
            bf16_w[120, 0] = 6.0
            bf16_w[185, 1] = 8.0
            fp8_head = _MockFP8Head(bf16_w, col_major=col_major)
            w_rm = fp8_head.weight.data.t() if col_major else fp8_head.weight.data
            orig_w_clone = w_rm.view(torch.uint8).clone()
            orig_s_clone = fp8_head.weight_scale.data.clone()

            base_ids = list(range(60)) + [120, 121, 122, 123]
            shortlist = Shortlist(fp8_head, base_ids, vocab_size, ctx_cap=16, pad_to=64)
            w_ptr = shortlist.proxy.weight.data_ptr()
            s_ptr = shortlist.proxy.weight_scale.data_ptr()

            hidden = torch.zeros(2, hidden_size, dtype=torch.bfloat16)
            hidden[0, 0] = 1.0
            hidden[1, 1] = 1.0

            shortlist.note_prompt([185])
            short_logits = shortlist.compute_logits(hidden)
            winners = shortlist.map_local_ids(short_logits.argmax(dim=-1))

            # Compact FP8 GEMM saw shortlist size (128), never full vocab (192).
            expected_shape = (
                (hidden_size, shortlist.shortlist_size)
                if col_major
                else (shortlist.shortlist_size, hidden_size)
            )
            self.assertEqual(shortlist.proxy.quant_method.last_weight_shape, expected_shape)
            self.assertIsNone(fp8_head.quant_method.last_weight_shape)
            self.assertEqual(winners.tolist(), [120, 185])

            # Active shortlist logits match full FP8 head restricted to active IDs.
            full_fp8_logits = fp8_head.quant_method.apply(fp8_head, hidden, bias=None)
            active_pos = [
                i for i, tid in enumerate(shortlist.shortlist_ids.tolist()) if tid >= 0
            ]
            active_ids = torch.tensor(
                [shortlist.shortlist_ids[i].item() for i in active_pos],
                dtype=torch.int64,
            )
            self.assertTrue(
                torch.allclose(
                    short_logits[:, active_pos].float(),
                    full_fp8_logits[:, active_ids].float(),
                    atol=1e-5,
                )
            )

            # Full FP8 head was never mutated; shortlist buffers stayed at fixed addresses.
            w_rm_after = fp8_head.weight.data.t() if col_major else fp8_head.weight.data
            self.assertTrue(torch.equal(w_rm_after.view(torch.uint8), orig_w_clone))
            self.assertTrue(torch.equal(fp8_head.weight_scale.data, orig_s_clone))
            self.assertEqual(shortlist.proxy.weight.data_ptr(), w_ptr)
            self.assertEqual(shortlist.proxy.weight_scale.data_ptr(), s_ptr)

    def test_fp8_cutlass_keeps_separate_logical_output_width(self) -> None:
        # V1 regression test: CutlassFp8LinearKernel stores per-head logical_output_size.
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn unavailable")

        vocab_size, hidden_size = 512, 32
        head = _MockFP8Head(torch.randn(vocab_size, hidden_size), col_major=True)
        # Match PTPC's CUTLASS layout: [H, N] col-major weight and [N, 1] scales,
        # including non-unit dim-1 stride (1, N) from transposing a (1, N) scale.
        scale_1n = head.weight_scale.detach().clone().reshape(1, vocab_size)
        head.weight_scale = nn.Parameter(scale_1n.t(), requires_grad=False)
        head.quant_method = _MockCutlassFP8QuantMethod(vocab_size)
        shortlist = Shortlist(head, list(range(100)), vocab_size, ctx_cap=16, pad_to=64)
        hidden = torch.randn(7, hidden_size)

        # Sharing the full head's quant_method/kernel on the proxy would fail with shape error.
        with self.assertRaisesRegex(RuntimeError, "shape"):
            head.quant_method.apply(shortlist.proxy, hidden)

        # Shortlist proxy uses its own quant_method + fp8_linear copy with logical_output_size=128.
        # (The shallow kernel copy shares the mock's `calls` list, so count from here.)
        n_calls = len(shortlist.proxy.quant_method.fp8_linear.calls)
        short_logits = shortlist.compute_logits(hidden)
        self.assertEqual(tuple(short_logits.shape), (7, 128))
        self.assertEqual(shortlist.proxy.quant_method.fp8_linear.logical_output_size, 128)
        self.assertEqual(head.quant_method.fp8_linear.logical_output_size, vocab_size)
        self.assertIsNot(shortlist.proxy.quant_method, head.quant_method)
        self.assertIsNot(shortlist.proxy.quant_method.fp8_linear, head.quant_method.fp8_linear)
        self.assertEqual(
            shortlist.proxy.quant_method.fp8_linear.calls[n_calls:],
            [(hidden_size, 128)],
        )

        full_logits = head.quant_method.apply(head, hidden)
        torch.testing.assert_close(short_logits[:, :100], full_logits[:, :100])
        self.assertTrue(
            torch.equal(
                shortlist.map_local_ids(short_logits.argmax(dim=-1)),
                full_logits[:, :100].argmax(dim=-1),
            )
        )

    def test_refresh_derived_weights_updates_in_place(self) -> None:
        vocab_size, hidden_size = 128, 8
        w1 = torch.zeros(vocab_size, hidden_size, dtype=torch.float32)
        w1[5, 0] = 10.0
        head = _MockBF16Head(w1)
        shortlist = Shortlist(head, [0, 5, 10], vocab_size, ctx_cap=4, pad_to=64)
        w_ptr = shortlist.proxy.weight.data_ptr()
        shortlist.note_prompt([99])
        self.assertIn(99, shortlist.shortlist_ids.tolist())

        # Replace head weight tensor completely (simulates weight reload) and refresh.
        w2 = torch.zeros(vocab_size, hidden_size, dtype=torch.float32)
        w2[10, 0] = 20.0
        w2[111, 1] = 30.0
        head.weight = nn.Parameter(w2, requires_grad=False)
        shortlist.refresh_base_rows(head)

        self.assertEqual(shortlist.proxy.weight.data_ptr(), w_ptr)
        self.assertNotIn(99, shortlist.shortlist_ids.tolist())
        hidden = torch.zeros(1, hidden_size, dtype=torch.float32)
        hidden[0, 0] = 1.0
        self.assertEqual(
            shortlist.map_local_ids(shortlist.compute_logits(hidden).argmax(dim=-1)).item(),
            10,
        )
        # Context updates after reload read from the refreshed weight tensor.
        shortlist.note_tokens(torch.tensor([111], dtype=torch.int64))
        hidden2 = torch.zeros(1, hidden_size, dtype=torch.float32)
        hidden2[0, 1] = 1.0
        self.assertEqual(
            shortlist.map_local_ids(shortlist.compute_logits(hidden2).argmax(dim=-1)).item(),
            111,
        )

    def test_scatter_to_full_logits_no_neg1_aliasing(self) -> None:
        vocab_size, hidden_size = 128, 8
        weight = torch.zeros(vocab_size, hidden_size, dtype=torch.float32)
        # Explicitly include vocab_size - 1 (index 127) so naive index_copy_ with -1
        # padding would overwrite column -1 (= 127) with -inf.
        weight[127, 0] = 9.5
        weight[4, 0] = 3.25
        head = _MockBF16Head(weight)
        shortlist = Shortlist(head, [4, 127], vocab_size, ctx_cap=4, pad_to=64)
        self.assertTrue((shortlist.shortlist_ids[2:] == -1).all())

        hidden = torch.zeros(2, hidden_size, dtype=torch.float32)
        hidden[0, 0] = 1.0
        hidden[1, 0] = 2.0
        short_logits = shortlist.compute_logits(hidden)
        full_logits = shortlist.scatter_to_full_logits(short_logits)

        self.assertEqual(tuple(full_logits.shape), (2, vocab_size))
        self.assertAlmostEqual(full_logits[0, 127].item(), 9.5, places=5)
        self.assertAlmostEqual(full_logits[1, 127].item(), 19.0, places=5)
        self.assertAlmostEqual(full_logits[0, 4].item(), 3.25, places=5)
        inactive = [i for i in range(vocab_size) if i not in (4, 127)]
        self.assertTrue(torch.isneginf(full_logits[:, inactive]).all())

    def test_mtp_speculator_integration_greedy_probabilistic_and_v2_anchors(self) -> None:
        vocab_size, hidden_size = 192, 16
        weight = torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.05
        weight[150, 0] = 25.0  # base winner
        weight[180, 1] = 30.0  # prompt rare token
        weight[185, 2] = 35.0  # dynamic anchor token
        weight[189, 2] = 90.0  # masked-out chunked-prefill token (num_sampled=0)
        head = _MockBF16Head(weight)

        class _FakeDraftModel:
            def __init__(self, enable_vocab: bool) -> None:
                self.model = types.SimpleNamespace()
                self.lm_head = head
                self._fi_mtp_vocab = None
                self._enable_vocab = enable_vocab
                self.full_logits_calls = 0
                self.shortlist_logits_calls = 0

            def init_fi_mtp_vocab(self):
                if not self._enable_vocab:
                    self._fi_mtp_vocab = None
                    return None
                self._fi_mtp_vocab = Shortlist(
                    self.lm_head,
                    list(range(32)) + [150],
                    vocab_size,
                    ctx_cap=8,
                    pad_to=64,
                )
                return self._fi_mtp_vocab

            def compute_logits(self, hidden_states, spec_step_idx=0):
                self.full_logits_calls += 1
                return F.linear(hidden_states, self.lm_head.weight, self.lm_head.bias)

            def compute_shortlist_logits(self, hidden_states, spec_step_idx=0):
                self.shortlist_logits_calls += 1
                return self._fi_mtp_vocab.compute_logits(hidden_states)

        gumbel_calls: list[dict[str, object]] = []

        def _fake_gumbel(logits, idx_mapping, temperature, seeds, sample_src_positions, **kw):
            gumbel_calls.append({"logits": logits.clone(), "kw": kw})
            return logits.argmax(dim=-1)

        class _FakeBaseSpeculator:
            def __init__(self) -> None:
                self.vllm_config = types.SimpleNamespace(
                    parallel_config=types.SimpleNamespace(prefill_context_parallel_size=1),
                    speculative_config=None,
                    model_config=types.SimpleNamespace(head_dtype=torch.bfloat16),
                )
                self.last_token_indices = torch.zeros(4, dtype=torch.int64)
                self.draft_watermarker = None
                self.use_fp64_gumbel = False
                self.acceptance_shapes: list[tuple[int, ...]] = []
                self.super_sample_calls = 0
                self.super_propose_calls = 0

            def draft_logits_spec(self, vllm_config):
                return vllm_config.model_config.head_dtype, 0.0

            def add_request(self, req_index, new_req_data):
                pass

            def reset_state(self):
                pass

            def propose(self, *args, **kwargs):
                self.super_propose_calls += 1
                return torch.zeros(1, 3, dtype=torch.int64)

            def sample_draft(self, hidden_states, *args, **kwargs):
                self.super_sample_calls += 1
                return self.model.compute_logits(hidden_states).argmax(dim=-1)

            def _maybe_predict_acceptance(self, logits, idx_mapping, draft_step):
                self.acceptance_shapes.append(tuple(logits.shape))

        # Case 1: FI_MTP_VOCAB disabled -> stock path untouched.
        draft_off = _FakeDraftModel(enable_vocab=False)
        SpecClsOff = _load_patched_mtp_speculator_cls(
            base_cls=_FakeBaseSpeculator,
            load_eagle_fn=lambda target, cfg: draft_off,
            gumbel_fn=_fake_gumbel,
        )
        spec_off = SpecClsOff()
        spec_off.model = spec_off.load_draft_model(None, set())
        self.assertIsNone(spec_off.model._fi_mtp_vocab)
        self.assertEqual(
            spec_off.draft_logits_spec(spec_off.vllm_config),
            (torch.bfloat16, 0.0),
        )
        h0 = torch.zeros(1, hidden_size)
        h0[0, 0] = 1.0
        _ = spec_off.sample_draft(
            h0,
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            None,
        )
        self.assertEqual(spec_off.super_sample_calls, 1)
        self.assertEqual(draft_off.full_logits_calls, 1)
        self.assertEqual(draft_off.shortlist_logits_calls, 0)

        # Case 2: FI_MTP_VOCAB enabled -> greedy, probabilistic, watermarker, and V2 2D anchors.
        draft_on = _FakeDraftModel(enable_vocab=True)
        SpecClsOn = _load_patched_mtp_speculator_cls(
            base_cls=_FakeBaseSpeculator,
            load_eagle_fn=lambda target, cfg: draft_on,
            gumbel_fn=_fake_gumbel,
        )
        spec = SpecClsOn()
        spec.model = spec.load_draft_model(None, set())
        vocab = spec.model._fi_mtp_vocab
        self.assertIsNotNone(vocab)
        self.assertEqual(
            spec.draft_logits_spec(spec.vllm_config),
            (torch.bfloat16, -float("inf")),
        )

        # add_request ingests prompt tokens (both prompt_token_ids and prefill_token_ids).
        spec.add_request(0, types.SimpleNamespace(prompt_token_ids=[180]))
        self.assertIn(180, vocab.shortlist_ids.tolist())
        spec.add_request(1, types.SimpleNamespace(prefill_token_ids=[181]))
        self.assertIn(181, vocab.shortlist_ids.tolist())

        # propose with 2D last_sampled [max_num_reqs, 1] and mixed num_sampled=[1, 0, 1] (V2).
        batch = types.SimpleNamespace(
            num_reqs=3,
            idx_mapping=torch.tensor([2, 0, 3], dtype=torch.int64),
        )
        last_sampled_2d = torch.tensor([[189], [99], [185], [186]], dtype=torch.int64)
        num_sampled = torch.tensor([1, 0, 1], dtype=torch.int64)
        dummy_t = torch.zeros(4, dtype=torch.int64)

        # dummy_run=True and num_speculative_tokens=0 must NOT pollute the context ring.
        spec.propose(
            batch, {}, {}, h0, None, num_sampled, dummy_t, last_sampled_2d,
            dummy_t, torch.zeros(4), dummy_t, dummy_run=True,
        )
        spec.propose(
            batch, {}, {}, h0, None, num_sampled, dummy_t, last_sampled_2d,
            dummy_t, torch.zeros(4), dummy_t, num_speculative_tokens=0,
        )
        self.assertNotIn(185, vocab.shortlist_ids.tolist())
        self.assertNotIn(186, vocab.shortlist_ids.tolist())

        # Real propose inserts req0 (slot 2 -> 185) and req2 (slot 3 -> 186), skips req1 (slot 0 -> 189).
        spec.propose(
            batch, {}, {}, h0, None, num_sampled, dummy_t, last_sampled_2d,
            dummy_t, torch.zeros(4), dummy_t, num_speculative_tokens=3,
        )
        self.assertIn(185, vocab.shortlist_ids.tolist())
        self.assertIn(186, vocab.shortlist_ids.tolist())
        self.assertNotIn(189, vocab.shortlist_ids.tolist())

        # Greedy sample_draft (draft_logits=None): computes shortlist only, maps back exact full IDs.
        hidden = torch.zeros(3, hidden_size, dtype=torch.float32)
        hidden[0, 0] = 1.0  # -> 150 (base)
        hidden[1, 1] = 1.0  # -> 180 (prompt)
        hidden[2, 2] = 1.0  # -> 185 (anchor; 189 was masked out!)
        sampled_greedy = spec.sample_draft(
            hidden,
            torch.zeros(3, dtype=torch.int64),
            torch.arange(3, dtype=torch.int64),
            torch.zeros(3),
            torch.zeros(3, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            None,
        )
        self.assertEqual(sampled_greedy.tolist(), [150, 180, 185])
        self.assertEqual(draft_on.full_logits_calls, 0)
        self.assertEqual(draft_on.shortlist_logits_calls, 1)
        self.assertEqual(spec.acceptance_shapes[-1], (3, 64))

        # Probabilistic sample_draft (draft_logits != None): scatters [3, 64] -> [3, 192] (-inf outside).
        fake_cache = types.SimpleNamespace(
            values=torch.full((4, 3, vocab_size), -float("inf")),
            row_mapping=torch.arange(4, dtype=torch.int64),
        )
        sampled_prob = spec.sample_draft(
            hidden,
            torch.zeros(3, dtype=torch.int64),
            torch.arange(3, dtype=torch.int64),
            torch.ones(3),
            torch.zeros(3, dtype=torch.int64),
            torch.tensor([1], dtype=torch.int64),
            fake_cache,
        )
        self.assertEqual(sampled_prob.tolist(), [150, 180, 185])
        self.assertEqual(draft_on.full_logits_calls, 0)
        self.assertEqual(draft_on.shortlist_logits_calls, 2)
        self.assertEqual(len(gumbel_calls), 1)
        passed_logits = gumbel_calls[0]["logits"]
        self.assertEqual(tuple(passed_logits.shape), (3, vocab_size))
        self.assertTrue(torch.isneginf(passed_logits[:, 189]).all())
        self.assertIs(gumbel_calls[0]["kw"]["logits_cache"], fake_cache.values)
        self.assertIs(gumbel_calls[0]["kw"]["logits_cache_row_mapping"], fake_cache.row_mapping)

        # Watermarker path when draft_watermarker is present.
        wm_calls: list[tuple[int, ...]] = []
        spec.draft_watermarker = types.SimpleNamespace(
            sample=lambda logits, *a, **kw: (
                wm_calls.append(tuple(logits.shape)),
                logits.argmax(dim=-1),
            )[1]
        )
        sampled_wm = spec.sample_draft(
            hidden,
            torch.zeros(3, dtype=torch.int64),
            torch.arange(3, dtype=torch.int64),
            torch.ones(3),
            torch.zeros(3, dtype=torch.int64),
            torch.tensor([2], dtype=torch.int64),
            fake_cache,
            num_steps=3,
        )
        self.assertEqual(sampled_wm.tolist(), [150, 180, 185])
        self.assertEqual(wm_calls, [(3, vocab_size)])
        self.assertEqual(draft_on.full_logits_calls, 0)

        # reset_state clears context rows in place.
        spec.reset_state()
        self.assertNotIn(180, vocab.shortlist_ids.tolist())
        self.assertNotIn(185, vocab.shortlist_ids.tolist())
        self.assertIn(150, vocab.shortlist_ids.tolist())

    def test_fp8_production_ptpc_layout_strict_cutlass(self) -> None:
        # Real G4 layout: [H, V] col-major FP8 weight, [V, 1] fp32 scale, CutlassFp8LinearKernel.
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn unavailable")
        vocab_size, hidden_size = 512, 32
        head = _ptpc_head(vocab_size, hidden_size)
        w_before = head.weight.detach().view(torch.uint8).clone()
        s_before = head.weight_scale.detach().clone()
        base = list(range(0, 400, 4))
        sl = Shortlist(head, base, vocab_size, ctx_cap=16, pad_to=64)
        self.assertEqual(sl.proxy.weight.shape, (hidden_size, sl.shortlist_size))
        self.assertEqual(sl.proxy.weight.stride(), (1, hidden_size))
        self.assertEqual(tuple(sl.proxy.weight_scale.shape), (sl.shortlist_size, 1))
        self.assertIsNone(sl.proxy.input_scale)
        sl.note_tokens(torch.tensor([401, 403, 401], dtype=torch.int64))
        x = torch.randn(3, hidden_size).to(torch.bfloat16)
        short = sl.compute_logits(x)
        self.assertEqual(tuple(short.shape), (3, sl.shortlist_size))
        full = head.quant_method.apply(head, x)
        ids = sl.shortlist_ids
        valid = (ids >= 0).nonzero().squeeze(-1)
        torch.testing.assert_close(short[:, valid], full[:, ids[valid]])
        self.assertTrue(torch.isneginf(short[:, (ids < 0).nonzero().squeeze(-1)]).all())
        allowed = torch.full((vocab_size,), float("-inf"))
        allowed[ids[valid]] = 0
        want = (full.float() + allowed).argmax(dim=-1)
        self.assertEqual(sl.map_local_ids(short.argmax(dim=-1)).tolist(), want.tolist())
        self.assertEqual(head.quant_method.fp8_linear.logical_output_size, vocab_size)
        self.assertTrue(torch.equal(head.weight.detach().view(torch.uint8), w_before))
        self.assertTrue(torch.equal(head.weight_scale.detach(), s_before))

    def test_model_side_methods_from_patched_mtp_source(self) -> None:
        # Executes the real init_fi_mtp_vocab / compute_shortlist_logits /
        # refresh_derived_weights text that the patch inserts into Qwen4ExpMTP.
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn unavailable")
        Methods = _load_patched_mtp_model_methods()
        vocab_size, hidden_size = 512, 32

        def make(head, scale=1.0, soft_cap=None):
            m = Methods()
            m.lm_head = head
            m.logits_processor = _StubLogitsProcessor(
                vocab_size, scale=scale, soft_cap=soft_cap, head_dtype=torch.bfloat16
            )
            return m

        with tempfile.TemporaryDirectory() as tmp:
            vf = Path(tmp) / "v.txt"
            ids = list(range(vocab_size - 1, -1, -3))  # frequency order, not sorted
            vf.write_text("\n".join(map(str, ids)), encoding="utf-8")
            head = _ptpc_head(vocab_size, hidden_size)
            with patch.dict(os.environ, {"FI_MTP_VOCAB": "0", "FI_MTP_VOCAB_FILE": str(vf)}):
                m = make(head)
                self.assertIsNone(m.init_fi_mtp_vocab())
                self.assertIsNone(m._fi_mtp_vocab)
            env = {"FI_MTP_VOCAB": "100", "FI_MTP_VOCAB_FILE": str(vf), "FI_MTP_VOCAB_CTX": "20"}
            with patch.dict(os.environ, env):
                m = make(head, scale=0.5, soft_cap=20.0)
                sl = m.init_fi_mtp_vocab()
                self.assertIs(m._fi_mtp_vocab, sl)
                self.assertEqual((sl.base_len, sl.ctx_cap, sl.shortlist_size), (100, 20, 128))
                self.assertEqual(sorted(sl.shortlist_ids[:100].tolist()), sorted(ids[:100]))
                x = torch.randn(2, hidden_size).to(torch.bfloat16)
                short = m.compute_shortlist_logits(x, spec_step_idx=2)
                ref = _StubLogitsProcessor(vocab_size, scale=0.5, soft_cap=20.0).reference_logits(head, x)
                valid = (sl.shortlist_ids >= 0).nonzero().squeeze(-1)
                torch.testing.assert_close(short[:, valid], ref[:, sl.shortlist_ids[valid]])
                self.assertTrue(torch.isneginf(short[:, 100:]).all())
                # refresh_derived_weights re-reads the (in-place refreshed) head and clears context.
                sl.note_tokens(torch.tensor([1], dtype=torch.int64))
                head.weight.data.copy_(torch.zeros_like(head.weight.data))
                m.refresh_derived_weights()
                self.assertEqual(int(sl.proxy.weight.view(torch.uint8)[:, :100].count_nonzero()), 0)
                self.assertNotIn(1, sl.shortlist_ids.tolist())
            # K > vocab clamps to the full vocab (ctx 0) and keeps every id.
            with patch.dict(os.environ, {"FI_MTP_VOCAB": "4096", "FI_MTP_VOCAB_FILE": str(vf)}):
                with self.assertRaisesRegex(ValueError, "usable IDs"):
                    make(head).init_fi_mtp_vocab()  # file has only 171 ids
            vf.write_text("\n".join(map(str, range(vocab_size))), encoding="utf-8")
            with patch.dict(os.environ, {"FI_MTP_VOCAB": "4096", "FI_MTP_VOCAB_FILE": str(vf)}):
                sl = make(head).init_fi_mtp_vocab()
                self.assertEqual((sl.base_len, sl.ctx_cap, sl.shortlist_size), (vocab_size, 0, vocab_size))

    def test_env_and_vocab_file_validation(self) -> None:
        parse_env = RT["_fi_mtp_vocab_parse_env"]
        parse_ctx = RT["_fi_mtp_vocab_parse_ctx"]
        load_base = RT["_fi_mtp_vocab_load_base_ids"]

        for off_val in ("", "0", "off", "false", "no", "none"):
            with patch.dict(os.environ, FI_MTP_VOCAB=off_val):
                self.assertIsNone(parse_env())
        for default_val in ("1", "on", "true", "yes", "default"):
            with patch.dict(os.environ, FI_MTP_VOCAB=default_val):
                self.assertEqual(parse_env(), 32768)
        with patch.dict(os.environ, FI_MTP_VOCAB="16384"):
            self.assertEqual(parse_env(), 16384)
        for bad_val in ("-5", "abc"):
            with patch.dict(os.environ, FI_MTP_VOCAB=bad_val):
                with self.assertRaises(ValueError):
                    parse_env()

        with patch.dict(os.environ, FI_MTP_VOCAB_CTX=""):
            self.assertEqual(parse_ctx(32, 128), 1024)
            self.assertEqual(parse_ctx(128, 128), 0)
        with patch.dict(os.environ, FI_MTP_VOCAB_CTX="-1"):
            with self.assertRaises(ValueError):
                parse_ctx(32, 128)

        # V3 regression: FI_MTP_VOCAB_FILE is strictly required and must supply >= base_k IDs.
        with patch.dict(os.environ, FI_MTP_VOCAB_FILE=""):
            with self.assertRaisesRegex(ValueError, "FI_MTP_VOCAB_FILE is required"):
                load_base(16, 16)
        with tempfile.TemporaryDirectory() as tmp:
            vocab_file = Path(tmp) / "vocab.txt"
            with patch.dict(os.environ, FI_MTP_VOCAB_FILE=str(vocab_file)):
                with self.assertRaises(FileNotFoundError):
                    load_base(3, 16)
                vocab_file.write_text("# header\n10 5 10 8 2\n", encoding="utf-8")
                self.assertEqual(load_base(3, 16), [5, 8, 10])
                with self.assertRaisesRegex(ValueError, "4 usable IDs"):
                    load_base(5, 16)
            json_file = Path(tmp) / "vocab.json"
            json_file.write_text(
                json.dumps({"token_ids": [12, 3, 12, 7, 999]}), encoding="utf-8"
            )
            with patch.dict(os.environ, FI_MTP_VOCAB_FILE=str(json_file)):
                self.assertEqual(load_base(3, 16), [3, 7, 12])

    def test_patch_anchors_idempotency_and_sorted_composition(self) -> None:
        ref_repo = REPO_ROOT / "ref_repos" / "vllm"
        vllm_root = ref_repo / "vllm"
        if not vllm_root.is_dir():
            self.skipTest("ref_repos/vllm/vllm not present")

        # 1. Anchor uniqueness, compilation, idempotency, and missing-anchor failure.
        for rel_path, edits in patch_vllm_mtp_vocab.EDITS.items():
            src_path = vllm_root / rel_path
            self.assertTrue(src_path.is_file(), f"Missing reference file: {src_path}")
            original = src_path.read_text(encoding="utf-8")

            patched = patch_vllm_mtp_vocab.patched_source(src_path, original, edits)
            self.assertNotEqual(patched, original)
            self.assertEqual(patched.count(patch_vllm_mtp_vocab.MARKER), 1)

            repatched = patch_vllm_mtp_vocab.patched_source(src_path, patched, edits)
            self.assertEqual(repatched, patched)

            first_before = edits[0][1]
            corrupted = original.replace(first_before, "# drifted anchor\n", 1)
            with self.assertRaises(ValueError):
                patch_vllm_mtp_vocab.patched_source(src_path, corrupted, edits)

        # 2. Full sorted-order composition of ALL vm/patch_vllm_*.py on a scratch copy + py_compile.
        patch_scripts = sorted(VM_DIR.glob("patch_vllm_*.py"))
        self.assertIn(VM_DIR / "patch_vllm_mtp_vocab.py", patch_scripts)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tar_proc = subprocess.run(
                ["git", "-C", str(ref_repo), "archive", "HEAD", "vllm"],
                capture_output=True,
                check=False,
            )
            if tar_proc.returncode == 0 and tar_proc.stdout:
                with tarfile.open(fileobj=io.BytesIO(tar_proc.stdout), mode="r:") as tf:
                    if hasattr(tarfile, "data_filter"):
                        tf.extractall(tmp_dir, filter="data")
                    else:
                        tf.extractall(tmp_dir)
            else:
                shutil.copytree(vllm_root, tmp_dir / "vllm")
                init_py = tmp_dir / "vllm" / "__init__.py"
                if not init_py.exists():
                    init_py.write_text("", encoding="utf-8")

            tmp_vllm = tmp_dir / "vllm"
            before_hashes = {
                p.relative_to(tmp_vllm): p.read_bytes()
                for p in tmp_vllm.rglob("*.py")
            }

            env = dict(os.environ)
            env["PYTHONPATH"] = (
                f"{tmp_dir}{os.pathsep}{env['PYTHONPATH']}"
                if env.get("PYTHONPATH")
                else str(tmp_dir)
            )
            for script in patch_scripts:
                proc = subprocess.run(
                    [sys.executable, str(script)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    f"{script.name} failed in sorted composition:\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
                )

            # Re-run patch_vllm_mtp_vocab.py CLI to verify idempotency in composed tree.
            reproc = subprocess.run(
                [sys.executable, str(VM_DIR / "patch_vllm_mtp_vocab.py")],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(reproc.returncode, 0, reproc.stderr)
            self.assertIn("Already patched", reproc.stdout)

            # py_compile every created or modified .py file (including both MTP targets).
            touched = set()
            for p in tmp_vllm.rglob("*.py"):
                rel = p.relative_to(tmp_vllm)
                if rel not in before_hashes or p.read_bytes() != before_hashes[rel]:
                    touched.add(rel)
                    py_compile.compile(str(p), doraise=True)

            self.assertIn(Path(patch_vllm_mtp_vocab.MODEL), touched)
            self.assertIn(Path(patch_vllm_mtp_vocab.SPECULATOR), touched)


if __name__ == "__main__":
    unittest.main(verbosity=2)
