#!/usr/bin/env python3
"""CPU unit tests for FI_DFL_VOCAB shortlist runtime, patch anchors, and builder.

Proves on CPU with mock BF16 and FP8 lm_heads:
  1. Argmax and top-k over shortlist logits map back to exact full-vocab IDs.
  2. Prompt and dynamic anchor context tokens are always included (no duplicates,
     FIFO eviction on ring wrap, fixed-address CUDA-graph safety).
  3. With K == vocab_size, shortlist output is identical to the original head.
  4. FP8 heads (both row-major [V, H] and col-major [H, V] cutlass layout) work
     seamlessly with shortlist + context-row updates without mutating the source.
  5. vm/patch_vllm_dflash_vocab.py anchors apply cleanly, compile, are idempotent,
     and fail loudly when an anchor is missing.
  6. vm/build_draft_vocab.py pins controls, ranks held-out text, and fills in
     tokenizer merge order.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import redirect_stdout
from copy import copy
from io import StringIO
import json
import logging
import os
from pathlib import Path
import sys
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

import build_draft_vocab  # noqa: E402
import patch_vllm_dflash_vocab  # noqa: E402


class _StubUnquantizedEmbeddingMethod:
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

    def reference_top_k(
        self, lm_head: nn.Module, hidden_states: torch.Tensor, k: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if getattr(lm_head, "quant_method", None) is not None and hasattr(
            lm_head.quant_method, "apply"
        ):
            logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=lm_head.bias)
        else:
            logits = F.linear(hidden_states, lm_head.weight, lm_head.bias)
        logits = logits[..., : self.org_vocab_size]
        values, ids = torch.topk(logits, k, dim=-1)
        values = values.float()
        if self.scale != 1.0:
            values = values * self.scale
        if self.soft_cap is not None:
            values = torch.tanh(values / self.soft_cap) * self.soft_cap
        return ids.to(torch.int64), values


class _MockBF16Head(nn.Module):
    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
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
            # Col-major [H, N] with stride (1, H), scale [1, N]
            assert w.stride(0) == 1, f"expected col-major stride (1, H), got {w.stride()}"
            w_f = w.t().float() * scale.t().float()
        else:
            # Row-major [N, H], scale [N, 1]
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
    def __init__(self, output_size: int) -> None:
        self.logical_output_size = output_size

    def apply(self, layer, x, bias=None):
        weight = layer.weight.float() * layer.weight_scale.float().t()
        out = F.linear(x.float(), weight.t(), bias)
        if weight.shape[1] > self.logical_output_size:
            out = out[..., :self.logical_output_size].contiguous()
        return out.view(*x.shape[:-1], self.logical_output_size).to(x.dtype)


class _MockCutlassFP8QuantMethod:
    def __init__(self, output_size: int) -> None:
        self.fp8_linear = _MockCutlassFp8Kernel(output_size)

    def apply(self, layer, x, bias=None):
        return self.fp8_linear.apply(layer, x, bias)


def _load_shortlist_runtime() -> dict[str, object]:
    """Execute the exact SHORTLIST_RUNTIME from vm/patch_vllm_dflash_vocab.py on CPU."""
    stub_triton = types.SimpleNamespace(
        jit=lambda fn: fn,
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
        "_topk": lambda scores, k: torch.topk(scores, k, dim=-1),
        "triton": stub_triton,
        "tl": stub_tl,
    }
    exec(compile(patch_vllm_dflash_vocab.SHORTLIST_RUNTIME, "<SHORTLIST_RUNTIME>", "exec"), ns)
    return ns


RT = _load_shortlist_runtime()
Shortlist = RT["_FiDFlashVocabShortlist"]


class TestDraftVocabShortlist(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_argmax_and_topk_map_to_correct_full_ids(self) -> None:
        vocab_size, hidden_size, top_k = 256, 16, 4
        # Orthogonal-ish unit-scale weight rows so we can target exact winners.
        weight = torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.1
        bias = torch.linspace(-0.2, 0.2, vocab_size, dtype=torch.float32)

        base_ids = [3, 17, 42, 99, 130, 177, 200, 250]
        # Construct hidden states:
        #   row 0: full-vocab winner is 251 (NOT in shortlist), shortlist winner is 250
        #   row 1: shortlist winner is 17 (lower ID), runner-up 130, 42, 3
        hidden = torch.zeros(2, hidden_size, dtype=torch.float32)
        hidden[0, 0] = 1.0
        hidden[1, 1] = 1.0
        weight[251, 0] = 50.0  # outside shortlist -> must NOT be selected
        weight[250, 0] = 20.0  # inside shortlist -> argmax must be 250
        weight[99, 0] = 12.0
        weight[42, 0] = 8.0
        weight[17, 0] = 5.0

        weight[17, 1] = 15.0
        weight[130, 1] = 10.0
        weight[42, 1] = 7.0
        weight[3, 1] = 4.0

        head = _MockBF16Head(weight, bias=bias)
        lp = _StubLogitsProcessor(vocab_size, scale=1.25, soft_cap=30.0)
        shortlist = Shortlist(head, base_ids, vocab_size, ctx_cap=16, pad_to=64)

        # Fixed padded shape for CUDA-graph compatibility: ceil((8 + 16)/64)*64 = 64.
        self.assertEqual(shortlist.shortlist_size, 64)
        logits = shortlist.compute_logits(hidden)
        self.assertEqual(tuple(logits.shape), (2, 64))

        # Unused context/padding slots must be -inf and never chosen.
        self.assertTrue(torch.isneginf(logits[:, len(base_ids) :]).all())

        # Argmax over shortlist logits maps back to full-vocab IDs [250, 17].
        argmax_local = logits.argmax(dim=-1)
        argmax_full = shortlist.shortlist_ids[argmax_local]
        self.assertEqual(argmax_full.tolist(), [250, 17])

        # Top-k candidate IDs and values match full logits restricted to base_ids.
        cand_ids, cand_vals = shortlist.compute_candidates(hidden, lp, top_k=top_k)
        full_logits = F.linear(hidden, weight, bias)
        restricted_ids = torch.tensor(sorted(base_ids), dtype=torch.int64)
        ref_vals, ref_local = torch.topk(full_logits[:, restricted_ids], top_k, dim=-1)
        ref_ids = restricted_ids[ref_local]
        ref_vals = torch.tanh((ref_vals.float() * lp.scale) / lp.soft_cap) * lp.soft_cap

        self.assertTrue(torch.equal(cand_ids, ref_ids))
        self.assertTrue(torch.allclose(cand_vals, ref_vals, atol=1e-6))

    def test_context_tokens_always_included_and_fixed_addresses(self) -> None:
        vocab_size, hidden_size, top_k = 300, 16, 4
        weight = torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.05
        base_ids = list(range(32))  # only 0..31 in base shortlist
        head = _MockBF16Head(weight)
        lp = _StubLogitsProcessor(vocab_size)
        shortlist = Shortlist(head, base_ids, vocab_size, ctx_cap=8, pad_to=64)

        # Record device buffer addresses to verify CUDA-graph in-place updates.
        w_ptr = shortlist.proxy.weight.data_ptr()
        ids_ptr = shortlist.shortlist_ids.data_ptr()

        rare_prompt_tokens = [211, 233, 249]
        hidden = torch.zeros(3, hidden_size, dtype=torch.float32)
        for row_i, tok in enumerate(rare_prompt_tokens):
            hidden[row_i, row_i] = 1.0
            weight[tok, row_i] = 25.0
        # Copy mutated mock weights onto head before noting prompt (simulates target head).
        head.weight.data.copy_(weight)

        # Before noting prompt, rare tokens are NOT reachable.
        pre_ids, _ = shortlist.compute_candidates(hidden, lp, top_k=top_k)
        for row_i, tok in enumerate(rare_prompt_tokens):
            self.assertNotIn(tok, pre_ids[row_i].tolist())

        # Note prompt containing base tokens, duplicates, OOB tokens, and rare tokens.
        shortlist.note_prompt([-5, 0, 1, 211, 233, 211, 9999, 249, 233, 5])

        # Every rare prompt token is included strictly once, and argmax hits it!
        active_ids = [
            int(t) for t in shortlist.shortlist_ids.tolist() if t >= 0
        ]
        self.assertEqual(len(active_ids), len(set(active_ids)))
        for tok in rare_prompt_tokens:
            self.assertIn(tok, active_ids)

        post_ids, _ = shortlist.compute_candidates(hidden, lp, top_k=top_k)
        self.assertEqual(post_ids[:, 0].tolist(), rare_prompt_tokens)

        # Dynamic anchor update during decode (note_tokens) adds a new rare token.
        hidden_anchor = torch.zeros(1, hidden_size, dtype=torch.float32)
        hidden_anchor[0, 5] = 1.0
        head.weight.data[288, 5] = 30.0
        shortlist.note_tokens(torch.tensor([288, 288, -1, 0], dtype=torch.int64))
        self.assertEqual(shortlist.shortlist_ids.tolist().count(288), 1)
        anchor_ids, _ = shortlist.compute_candidates(hidden_anchor, lp, top_k=top_k)
        self.assertEqual(anchor_ids[0, 0].item(), 288)

        # Ring wrap (ctx_cap=8): adding 8 more rare tokens evicts the oldest (211)
        # while keeping base tokens intact and keeping the newest 8 context tokens.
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
        self.assertTrue((shortlist.in_shortlist == 2).sum().item() == 0)
        self.assertEqual(shortlist.proxy.weight.data_ptr(), w_ptr)
        self.assertEqual(shortlist.shortlist_ids.data_ptr(), ids_ptr)

    def test_prompt_keeps_latest_distinct_tokens_at_capacity(self) -> None:
        head = _MockBF16Head(torch.randn(64, 8))
        shortlist = Shortlist(head, [0, 1], 64, ctx_cap=4, pad_to=64)
        shortlist.note_prompt([10, 11, 12, 13, 14, 15, 16, 17, 1, 17])
        self.assertEqual(shortlist.shortlist_ids[2:6].tolist(), [14, 15, 16, 17])

    def test_k_equals_vocab_identical_to_original(self) -> None:
        # Test both exact multiple of 64 (V=128) and non-multiple requiring padding (V=100).
        for vocab_size in (128, 100):
            hidden_size, top_k = 24, 8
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

            got_ids, got_vals = shortlist.compute_candidates(hidden, lp, top_k=top_k)
            ref_ids, ref_vals = lp.reference_top_k(head, hidden, k=top_k)

            self.assertTrue(torch.equal(got_ids, ref_ids))
            self.assertTrue(torch.equal(got_vals, ref_vals))

            # Argmax over shortlist logits == argmax over full head logits.
            full_logits = F.linear(hidden, weight, bias)
            short_logits = shortlist.compute_logits(hidden)
            self.assertTrue(
                torch.equal(
                    shortlist.shortlist_ids[short_logits.argmax(dim=-1)],
                    full_logits.argmax(dim=-1),
                )
            )

    def test_fp8_head_row_major_and_col_major(self) -> None:
        if not hasattr(torch, "float8_e4m3fn"):
            self.skipTest("torch.float8_e4m3fn unavailable")

        vocab_size, hidden_size, top_k = 192, 16, 4
        for col_major in (False, True):
            bf16_w = torch.randn(vocab_size, hidden_size, dtype=torch.bfloat16) * 0.2
            # Plant strong base winner (120) and rare context winner (185).
            bf16_w[120, 0] = 6.0
            bf16_w[185, 1] = 8.0
            fp8_head = _MockFP8Head(bf16_w, col_major=col_major)
            w_rm = fp8_head.weight.data.t() if col_major else fp8_head.weight.data
            orig_w_clone = w_rm.view(torch.uint8).clone()
            orig_s_clone = fp8_head.weight_scale.data.clone()

            base_ids = list(range(60)) + [120, 121, 122, 123]
            lp = _StubLogitsProcessor(vocab_size)
            shortlist = Shortlist(fp8_head, base_ids, vocab_size, ctx_cap=16, pad_to=64)
            w_ptr = shortlist.proxy.weight.data_ptr()
            s_ptr = shortlist.proxy.weight_scale.data_ptr()

            hidden = torch.zeros(2, hidden_size, dtype=torch.bfloat16)
            hidden[0, 0] = 1.0
            hidden[1, 1] = 1.0

            # Note rare prompt token 185 -> updates both FP8 weight row and FP32 scale row.
            shortlist.note_prompt([185])
            cand_ids, cand_vals = shortlist.compute_candidates(hidden, lp, top_k=top_k)

            # Verify compact FP8 GEMM saw shortlist size (128), NOT full vocab (192).
            expected_shape = (
                (hidden_size, shortlist.shortlist_size)
                if col_major
                else (shortlist.shortlist_size, hidden_size)
            )
            self.assertEqual(shortlist.proxy.quant_method.last_weight_shape, expected_shape)
            self.assertIsNone(fp8_head.quant_method.last_weight_shape)
            self.assertEqual(cand_ids[:, 0].tolist(), [120, 185])

            # Compare FP8 shortlist values against full FP8 head restricted to active IDs.
            full_fp8_logits = fp8_head.quant_method.apply(fp8_head, hidden, bias=None)
            active = torch.tensor(
                [t for t in shortlist.shortlist_ids.tolist() if t >= 0],
                dtype=torch.int64,
            )
            ref_vals, ref_local = torch.topk(full_fp8_logits[:, active], top_k, dim=-1)
            ref_ids = active[ref_local]
            self.assertTrue(torch.equal(cand_ids, ref_ids))
            self.assertTrue(torch.allclose(cand_vals, ref_vals.float(), atol=1e-5))

            # Full FP8 head was never mutated; shortlist buffers stayed at fixed addresses.
            w_rm_after = fp8_head.weight.data.t() if col_major else fp8_head.weight.data
            self.assertTrue(
                torch.equal(w_rm_after.view(torch.uint8), orig_w_clone)
            )
            self.assertTrue(torch.equal(fp8_head.weight_scale.data, orig_s_clone))
            self.assertEqual(shortlist.proxy.weight.data_ptr(), w_ptr)
            self.assertEqual(shortlist.proxy.weight_scale.data_ptr(), s_ptr)

    def test_fp8_cutlass_keeps_separate_logical_output_width(self) -> None:
        vocab_size, hidden_size = 512, 32
        head = _MockFP8Head(torch.randn(vocab_size, hidden_size), col_major=True)
        # Match PTPC's CUTLASS layout: [H, N] weight and [N, 1] scales.
        head.weight_scale = nn.Parameter(head.weight_scale.t(), requires_grad=False)
        head.quant_method = _MockCutlassFP8QuantMethod(vocab_size)
        shortlist = Shortlist(head, list(range(100)), vocab_size, ctx_cap=16, pad_to=64)
        hidden = torch.randn(7, hidden_size)

        # The original implementation called the full-head method on this proxy.
        with self.assertRaisesRegex(RuntimeError, "shape"):
            head.quant_method.apply(shortlist.proxy, hidden)
        ids, values = shortlist.compute_candidates(
            hidden, _StubLogitsProcessor(vocab_size), top_k=4
        )
        full_logits = head.quant_method.apply(head, hidden)
        expected_values, expected_ids = full_logits[:, :100].topk(4, dim=-1)
        torch.testing.assert_close(ids, expected_ids)
        torch.testing.assert_close(values, expected_values.float())
        self.assertEqual(shortlist.proxy.quant_method.fp8_linear.logical_output_size, 128)
        self.assertEqual(head.quant_method.fp8_linear.logical_output_size, vocab_size)

    def test_vocab_file_required_and_must_supply_requested_ids(self) -> None:
        load_base = RT["_fi_dfl_vocab_load_base_ids"]
        with patch.dict(os.environ, FI_DFL_VOCAB_FILE=""):
            with self.assertRaisesRegex(ValueError, "FI_DFL_VOCAB_FILE is required"):
                load_base(16, 16)
        with tempfile.TemporaryDirectory() as tmp:
            vocab_file = Path(tmp) / "vocab.txt"
            with patch.dict(os.environ, FI_DFL_VOCAB_FILE=str(vocab_file)):
                with self.assertRaises(FileNotFoundError):
                    load_base(3, 16)
                vocab_file.write_text("10 5 10 8 2\n", encoding="utf-8")
                self.assertEqual(load_base(3, 16), [5, 8, 10])
                with self.assertRaisesRegex(ValueError, "4 usable IDs"):
                    load_base(5, 16)

    def test_patch_anchors_and_idempotency_on_ref_vllm(self) -> None:
        vllm_root = REPO_ROOT / "ref_repos" / "vllm" / "vllm"
        if not vllm_root.is_dir():
            self.skipTest("ref_repos/vllm/vllm not present")

        for rel_path, edits in patch_vllm_dflash_vocab.EDITS.items():
            src_path = vllm_root / rel_path
            if not src_path.is_file():
                self.fail(f"Expected reference vLLM file missing: {src_path}")
            original = src_path.read_text(encoding="utf-8")

            # First apply succeeds and compiles cleanly.
            patched = patch_vllm_dflash_vocab.patched_source(src_path, original, edits)
            self.assertNotEqual(patched, original)
            self.assertEqual(patched.count(patch_vllm_dflash_vocab.MARKER), 1)

            # Second apply is a strict no-op (idempotent).
            repatched = patch_vllm_dflash_vocab.patched_source(src_path, patched, edits)
            self.assertEqual(repatched, patched)

            # Missing anchor fails loudly with ValueError.
            first_before = edits[0][1]
            corrupted = original.replace(first_before, "# drifted anchor\n", 1)
            with self.assertRaises(ValueError):
                patch_vllm_dflash_vocab.patched_source(src_path, corrupted, edits)

    def test_build_draft_vocab_offline(self) -> None:
        vocab_size = 64
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tok_json = tmp_dir / "tokenizer.json"
            tok_json.write_text(
                json.dumps(
                    {
                        "model": {"vocab": {f"tok_{i}": i for i in range(60)}},
                        "added_tokens": [
                            {"id": 60, "content": "<|im_end|>"},
                            {"id": 61, "content": "<|reserved_special_token_0|>"},
                            {"id": 62, "content": "<|reserved_special_token_1|>"},
                            {"id": 63, "content": "<think>"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            ref_jsonl = tmp_dir / "ref.jsonl"
            ref_jsonl.write_text(
                json.dumps(
                    {
                        "prompt_token_ids": [50, 51],
                        "token_ids": [40, 40, 40, 41, 60],
                        "logprobs": [
                            {"top_logprobs": {"40": -0.1, "45": -0.5, "46": -2.0}},
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            tok_v, pinned, reserved, merges = build_draft_vocab.parse_tokenizer_metadata(tmp_dir)
            self.assertEqual(tok_v, vocab_size)
            self.assertIn(60, pinned)
            self.assertIn(63, pinned)
            self.assertEqual(reserved, {61, 62})

            scores, out_counts = build_draft_vocab.count_jsonl_frequencies(
                build_draft_vocab.read_jsonl(ref_jsonl), vocab_size
            )
            self.assertEqual(out_counts.total(), 5)
            self.assertEqual(out_counts[40], 3)
            self.assertGreater(scores[40], scores[41])
            self.assertNotIn(45, scores)

            # K=16: pins 60, 63; ranks scored tokens; skips reserved 61, 62; fills by lowest ID.
            short16, stats16 = build_draft_vocab.build_shortlist(
                16,
                vocab_size,
                scores=scores,
                pinned_ids=pinned,
                reserved_ids=reserved,
                merge_ids=merges,
            )
            self.assertEqual(len(short16), 16)
            self.assertEqual(len(set(short16)), 16)
            self.assertEqual(short16[:2], [60, 63])
            self.assertEqual(short16[2], 40)
            self.assertNotIn(61, short16)
            self.assertNotIn(62, short16)
            self.assertGreater(stats16["merge_fill"], 0)

            # K == vocab_size includes every single ID including reserved.
            full_list, _ = build_draft_vocab.build_shortlist(
                vocab_size,
                vocab_size,
                scores=scores,
                pinned_ids=pinned,
                reserved_ids=reserved,
            )
            self.assertEqual(sorted(full_list), list(range(vocab_size)))

            # Roundtrip save/load in txt and json formats.
            for fmt in ("txt", "json"):
                out_file = tmp_dir / f"vocab.{fmt}"
                build_draft_vocab.save_shortlist(
                    out_file, short16, vocab_size=vocab_size, fmt=fmt
                )
                loaded = build_draft_vocab.load_id_list_file(out_file, vocab_size)
                self.assertEqual(loaded, short16)

    def test_builder_excludes_benchmark_rows_and_pins_added_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tokenizer = root / "tokenizer.json"
            tokenizer.write_text(json.dumps({
                "model": {"vocab": {"a": 0, "b": 1, "aa": 2, "ab": 3},
                          "merges": [["a", "b"], "a a"]},
                "added_tokens": [
                    {"id": 248001, "content": "<new-control>"},
                    {"id": 248002, "content": "<|reserved_special_token_7|>"},
                ],
            }), encoding="utf-8")
            (root / "config.json").write_text(json.dumps({
                "text_config": {"vocab_size": 248320, "eos_token_id": [248003, 248004],
                                "pad_token_id": 248005},
            }), encoding="utf-8")
            prompts = root / "prompts.jsonl"
            prompts.write_text('{"id":"smoke","prompt":"benchmark"}\n', encoding="utf-8")
            benchmark = root / "benchmark.jsonl"
            benchmark.write_text('{"id":"smoke","prompt_token_ids":[200],"token_ids":[90,91]}\n',
                                 encoding="utf-8")
            refs = root / "refs.jsonl"
            refs.write_text(
                '{"id":"smoke","token_ids":[90,90]}\n'
                '{"id":"renamed","prompt":"benchmark","token_ids":[91,91]}\n'
                '{"id":"another","prompt_token_ids":[200],"token_ids":[92,92]}\n'
                '{"id":"heldout","token_ids":[90,95]}\n',
                encoding="utf-8",
            )
            out = root / "shortlist.txt"
            stdout = StringIO()
            with redirect_stdout(stdout):
                build_draft_vocab.main([
                    "--tokenizer", str(tokenizer), "--jsonl", str(refs),
                    "--benchmark-prompts", str(prompts), "--benchmark-outputs", str(benchmark),
                    "-k", "10", "--out", str(out),
                ])
            self.assertEqual(
                build_draft_vocab.load_id_list_file(out, 248320),
                [248001, 248002, 248003, 248004, 248005, 90, 95, 0, 1, 3],
            )
            self.assertIn("excluded 3 benchmark rows", stdout.getvalue())
            self.assertIn("coverage: 1/2 (50.00%)", stdout.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
