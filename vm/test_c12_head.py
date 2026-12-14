#!/usr/bin/env python3
"""CPU + GPU tests for FI_C12_HEAD=1 (vm/patch_vllm_c12_head.py + fi_kernels_v2.cu c12 head kernels).

Covers:
  1. Patch mechanics: string-anchored edits, idempotency, missing-anchor refusal
     with atomic rollback, mixed-marker refusal, and sorted composition of ALL
     vm/patch_vllm_*.py scripts + py_compile.
  2. Lossless c12 encoder/verifier parity vs engine/tests/c12.py across normal,
     subnormal, +-0.0, high-e0, zero-escape, and escape-heavy tensors, plus refusal
     on every 1-bit / escape-bijection corruption mode.
  3. Memory & weight-sharing policy: unshared freeing vs retention under
     tie_word_embeddings, tied embed_tokens storage, shared draft_model.lm_head
     module alias, and draft vocab shortlist _tracked_tensors.
  4. Pure-greedy dispatch truth table across every SamplingParams, LogitsProcessor,
     Sampler, and RejectionSampler guard, plus CPU reference verification of
     64-bit argmax tie-breaking (-0.0 == +0.0, lowest token ID wins) and greedy
     speculative verification.
  5. GPU suite (skips cleanly without CUDA):
     - Cubin load & eager CUfunction resolution + capture-time load refusal.
     - GPU permute + encode + verify round-trip and corrupted-decode refusal.
     - gemv_mma2_c12_bf16 bitwise parity vs gemv_mma2_c12 + BF16 RNE and gemv_mma2.
     - Bitwise batch invariance across M = 1..8 for both BF16 logits and argmax.
     - Fused greedy argmax exactness & engineered tie-breaking (-0.0/+0.0, cross-CTA
       exact ties, all-negative logits, org_vocab_size < N padding mask).
     - c12_greedy_verify_v2 parity (plain, chunked prefill, 0/partial/full spec accept,
       placeholder drafts, mixed int32/int64 index dtypes).
     - CUDA graph capture & 20-step mutated-input replay safety (in-kernel counter reset).
     - End-to-end runner install: VRAM reduction when unshared, M > 8 chunked c12
       fallback after BF16 storage is freed, and safe retention when tied/shared.

Usage:
  python3 vm/test_c12_head.py [--cubin path/to/fi_kernels_v2_sm120a.cubin]
  pytest vm/test_c12_head.py
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import math
import os
from pathlib import Path
import py_compile
import shutil
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import contextlib
import copy
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
VM_DIR = Path(__file__).resolve().parent
if str(VM_DIR) not in sys.path:
    sys.path.insert(0, str(VM_DIR))

import patch_vllm_c12_head as c12_patch  # noqa: E402

BF16 = torch.bfloat16
FP32 = torch.float32


MOCK_VOCAB_SRC = '''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter


class QuantizeMethodBase:
    pass


class UnquantizedEmbeddingMethod(QuantizeMethodBase):
    supports_pre_processed_weights = True

    def create_weights(self, layer, *args, **kwargs):
        return None

    def process_weights_after_loading(self, layer):
        return None

    def apply(self, layer, x, bias=None):
        return F.linear(x, layer.weight, bias)

    def embedding(self, layer, input_):
        return F.embedding(input_, layer.weight)

    def tie_weights(self, layer, embed_tokens):
        layer.weight = embed_tokens.weight
        return layer


class VocabParallelEmbedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, dtype=torch.bfloat16):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.org_vocab_size = num_embeddings
        self.tp_size = 1
        self.quant_method = UnquantizedEmbeddingMethod()
        self.weight = Parameter(torch.empty(num_embeddings, embedding_dim, dtype=dtype), requires_grad=False)


class ParallelLMHead(VocabParallelEmbedding):
    def __init__(self, num_embeddings, embedding_dim, dtype=torch.bfloat16, bias=False):
        super().__init__(num_embeddings, embedding_dim, dtype=dtype)
        self.has_bias = bias
        if bias:
            self.bias = Parameter(torch.zeros(num_embeddings, dtype=dtype), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def tie_weights(self, embed_tokens: VocabParallelEmbedding):
        """Tie the weights with word embeddings."""
        return self.quant_method.tie_weights(self, embed_tokens)

    def forward(self, input_):
        del input_
        raise RuntimeError("LMHead's weights should be used in the sampler.")
'''.lstrip("\n")


MOCK_RUNNER_SRC = '''
from typing import Any
import time
import torch
from vllm.model_executor.layers.quantization.online.lm_head import (
    refresh_quantized_lm_heads,
)


class GPUModelRunner:
    def __init__(self):
        self.sampler: Any = None
        self.rejection_sampler: Any = None
        self.is_pooling_model = False
        self.is_last_pp_rank = True
        self.batch_sharder = None
        self.masked_token_ids = None

    def load_model(self, m):
        time_after_load = time.perf_counter()
        self.model_memory_usage = m.consumed_memory
        if self.is_pooling_model and self.is_last_pp_rank:
            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)
        return time_after_load

    def _remove_request(self, req_id: str) -> bool:
        req_idx = 0
        self.lora_state.remove_request(req_id)
        return True

    def sample(self, hidden_states, input_batch, grammar_output):
        shard_metadata = None
        global_input_batch = input_batch
        if self.batch_sharder is not None:
            logits = hidden_states
            logits = logits[:, : self.vocab_size]
        else:
            sample_hidden_states = hidden_states[input_batch.logits_indices]
            logits = self.model_state.compute_sample_logits(sample_hidden_states)

        sampler_output: SamplerOutput | None
        if input_batch.num_reqs == 0:
            sampler_output = None
        elif input_batch.num_draft_tokens == 0 or self.rejection_sampler is None:
            sampler_output = self.sampler(logits, input_batch)
        else:
            sampler_output = self.rejection_sampler(logits, input_batch, None)
        return sampler_output, global_input_batch, shard_metadata
'''.lstrip("\n")


def _load_runtime_namespace(env_overrides: dict[str, str | None] | None = None) -> dict:
    patched = c12_patch.patch_source(
        "mock_vocab_parallel_embedding.py",
        MOCK_VOCAB_SRC,
        c12_patch.EDITS[c12_patch.VOCAB_REL],
    )
    overrides = env_overrides or {}
    saved = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        ns: dict = {"__name__": "_mock_vocab_parallel_embedding"}
        exec(compile(patched, "<mock_vocab_parallel_embedding>", "exec"), ns)
        return ns
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _load_ref_c12():
    candidates = [
        ROOT / "engine" / "tests" / "c12.py",
        VM_DIR / "engine" / "tests" / "c12.py",
        Path("/content/fi/engine/tests/c12.py"),
    ]
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("_fi_ref_c12", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check_bits(label: str, a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype, (
        f"{label}: shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    )
    view_dt = {
        torch.bfloat16: torch.int16,
        torch.float16: torch.int16,
        torch.float32: torch.int32,
        torch.float64: torch.int64,
    }.get(a.dtype, a.dtype)
    av = a.contiguous().view(view_dt)
    bv = b.contiguous().view(view_dt)
    if not torch.equal(av, bv):
        diff = int((av != bv).sum().item())
        raise AssertionError(f"{label}: {diff}/{a.numel()} elements differ bitwise")


def _cpu_permute_mma_v2(w: torch.Tensor) -> torch.Tensor:
    """Exact CPU mirror of permute_mma_v2 in fi_kernels_v2.cu."""
    N, K = w.shape
    assert K % 16 == 0
    tiles = (N + 15) // 16
    N_pad = tiles * 16
    if N_pad > N:
        w_pad = torch.zeros((N_pad, K), dtype=w.dtype, device=w.device)
        w_pad[:N] = w
    else:
        w_pad = w
    # it = (R * (K/16) + j) * 32 + lane; lane = g * 4 + t
    # r0 = R*16 + g, r1 = r0 + 8; c0 = j*16 + 2*t, c1 = c0 + 8
    # o[0..7] = [W[r0,c0], W[r0,c0+1], W[r1,c0], W[r1,c0+1], W[r0,c1], W[r0,c1+1], W[r1,c1], W[r1,c1+1]]
    kb = K // 16
    wv = w_pad.view(tiles, 2, 8, kb, 2, 4, 2)
    # axes: (R=0, half_r=1, g=2, j=3, half_c=4, t=5, pair_c=6)
    # target: (R, j, g, t, half_c, half_r, pair_c)
    wp = wv.permute(0, 3, 2, 5, 4, 1, 6).contiguous().view(-1)
    return wp


def _cpu_c12_argmax_key(raw_fp32: float, row: int) -> int:
    # Round FP32 -> BF16 RNE -> FP32
    bf16_t = torch.tensor([raw_fp32], dtype=torch.float32).to(torch.bfloat16).to(torch.float32)
    u = struct.unpack("<I", struct.pack("<f", float(bf16_t.item())))[0]
    if u == 0x80000000:
        u = 0
    if (u & 0x7FFFFFFF) > 0x7F800000:
        u = 0xFF800000
    ord32 = (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)
    return (ord32 << 32) | (0xFFFFFFFF - int(row))


def _cpu_greedy_verify_ref(
    target_argmax: list[int],
    idx_mapping: list[int],
    cu_num_logits: list[int],
    logits_indices: list[int],
    input_ids: list[int],
    positions: list[int],
    prefill_len: list[int],
    seq_lens: list[int],
    sampled_cols: int,
) -> tuple[list[list[int]], list[int], list[int]]:
    num_reqs = len(idx_mapping)
    sampled = [[0] * sampled_cols for _ in range(num_reqs)]
    num_sampled = [0] * num_reqs
    num_rejected = [0] * num_reqs
    for req_idx in range(num_reqs):
        req_state_idx = idx_mapping[req_idx]
        if req_state_idx < 0:
            continue
        start_idx = cu_num_logits[req_idx]
        end_idx = cu_num_logits[req_idx + 1]
        req_num_logits = end_idx - start_idx
        if req_num_logits <= 0:
            continue
        p_len = prefill_len[req_state_idx]
        n_samp = 0
        for i in range(req_num_logits):
            targ = target_argmax[start_idx + i]
            sampled[req_idx][i] = targ
            n_samp = i + 1
            if i + 1 >= req_num_logits:
                break
            next_tok_idx = logits_indices[start_idx + i + 1]
            draft_tok = input_ids[next_tok_idx]
            pos_next = positions[next_tok_idx]
            if (pos_next - (i + 1)) < p_len:
                draft_tok = -1
            if draft_tok < 0 or targ != draft_tok:
                break
        if seq_lens[req_idx] < p_len:
            num_sampled[req_idx] = 0
            num_rejected[req_idx] = 0
        else:
            num_sampled[req_idx] = n_samp
            num_rejected[req_idx] = req_num_logits - n_samp
    return sampled, num_sampled, num_rejected


# ---------------------------------------------------------------------------------------------
# Independent emulation of STOCK vLLM 32f238dfd greedy verification, written from
# gather_draft_sampled (rejection_sampler.py:88-154), _rejection_kernel greedy branch
# (rejection_sampler_utils.py:533-780), _insert_resampled_kernel (:1083-1146) and
# _get_num_sampled_and_rejected_kernel (input_batch.py:538-563). Shares no code with the
# c12 reference above, so agreement on random batches is evidence for the kernel spec.
# ---------------------------------------------------------------------------------------------
def _stock_greedy_rejection_emulation(target_argmax, idx_mapping, cu_num_logits, logits_indices,
                                      input_ids, positions, prefill_len, seq_lens, cols):
    num_reqs = len(idx_mapping)
    num_logits = cu_num_logits[-1]
    expanded_idx, local_pos = [], []
    for r in range(num_reqs):
        for i in range(cu_num_logits[r + 1] - cu_num_logits[r]):
            expanded_idx.append(idx_mapping[r]); local_pos.append(i)
    draft_sampled, pos = [], []
    for l in range(num_logits):
        tok = input_ids[logits_indices[l]]; p_ = positions[logits_indices[l]]
        if local_pos[l] > 0 and p_ - local_pos[l] < prefill_len[expanded_idx[l]]:
            tok = -1
        draft_sampled.append(tok); pos.append(p_)
    sampled = [[None] * cols for _ in range(num_reqs)]
    num_sampled = []
    for r in range(num_reqs):
        start, end = cu_num_logits[r], cu_num_logits[r + 1]
        num_draft = end - start - 1
        accepted_length, verifying = 0, True
        for i in range(num_draft):
            if verifying:
                ds = draft_sampled[start + i + 1]
                valid = ds >= 0
                ds = max(0, ds)
                targ = target_argmax[start + i]
                accepted = (targ == ds) and valid
                verifying = accepted
                accepted_length += int(accepted)
                sampled[r][i] = targ if not accepted else ds
        ns = accepted_length
        if start + ns == end - 1:  # bonus row: resampled = greedy argmax of that row
            sampled[r][ns] = target_argmax[start + ns]
        num_sampled.append(ns + 1)
    num_rejected = []
    for r in range(num_reqs):
        n_logits = cu_num_logits[r + 1] - cu_num_logits[r]
        if seq_lens[r] < prefill_len[idx_mapping[r]]:
            num_sampled[r] = 0; num_rejected.append(0)
        else:
            num_rejected.append(n_logits - num_sampled[r])
    return sampled, num_sampled, num_rejected


def _random_verify_case(rng, num_reqs, cols, vocab=6):
    idx_mapping = list(rng.permutation(16)[:num_reqs])
    prefill_len = [int(x) for x in rng.integers(1, 40, size=16)]
    cu, logits_indices, input_ids, positions, seq_lens = [0], [], [], [], []
    tok = 0
    for r in range(num_reqs):
        n = int(rng.integers(1, cols + 1))
        p_len = prefill_len[idx_mapping[r]]
        start_pos = int(rng.integers(max(0, p_len - 3), p_len + 6))
        for i in range(n):
            logits_indices.append(tok)
            input_ids.append(int(rng.integers(0, vocab)))
            positions.append(start_pos + i)
            tok += 1
        cu.append(cu[-1] + n)
        seq_lens.append(start_pos + n)
    target_argmax = [int(x) for x in rng.integers(0, vocab, size=cu[-1])]
    return dict(target_argmax=target_argmax, idx_mapping=idx_mapping, cu_num_logits=cu,
                logits_indices=logits_indices, input_ids=input_ids, positions=positions,
                prefill_len=prefill_len, seq_lens=seq_lens)


def test_verify_reference_matches_stock_emulation_cpu() -> None:
    rng = np.random.default_rng(20261211)
    for trial in range(3000):
        cols = int(rng.integers(1, 9))
        case = _random_verify_case(rng, int(rng.integers(1, 9)), cols, vocab=int(rng.integers(2, 5)))
        s_ref, n_ref, r_ref = _cpu_greedy_verify_ref(**case, sampled_cols=cols)
        s_st, n_st, r_st = _stock_greedy_rejection_emulation(**case, cols=cols)
        assert n_ref == n_st and r_ref == r_st, (trial, case, n_ref, n_st, r_ref, r_st)
        for r in range(len(n_st)):
            assert s_ref[r][: n_st[r]] == s_st[r][: n_st[r]], (trial, r, s_ref[r], s_st[r])


def test_cpu_mutants() -> None:
    """Each mutant of the CPU references / encoder must be caught by a check."""
    ns = _load_runtime_namespace()
    verify_chunked = ns["fi_c12_verify_chunked"]
    encode_chunked = ns["fi_c12_encode_chunked"]
    check_perm = ns["fi_c12_check_permutation_chunked"]
    gen = torch.Generator().manual_seed(7)
    w = (torch.randn((64, 64), generator=gen) * 0.05).to(BF16)
    w.view(torch.int16)[3, 3] = (200 << 7) | 1  # force an escape
    wp = _cpu_permute_mma_v2(w)
    enc = encode_chunked(wp, 64, 64)
    assert enc["n_esc"] >= 1 and verify_chunked(enc, wp, 64, 64)

    # M1 lossy encode: clamp escaped exponents into the window instead of recording them.
    lossy = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}
    e_b = lossy["expn"].to(torch.int32)
    lo, hi = e_b & 15, e_b >> 4
    lossy["expn"] = (torch.where(lo == 15, 14, lo) | (torch.where(hi == 15, 14, hi) << 4)).to(torch.uint8)
    lossy["esc_off"].zero_(); lossy["esc_idx"] = lossy["esc_idx"][:0]; lossy["esc_val"] = lossy["esc_val"][:0]
    assert not verify_chunked(lossy, wp, 64, 64), "M1 lossy encode not caught"
    # M1b lossy encode: truncate one mantissa LSB.
    lossy2 = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}
    lossy2["mant"][17] &= 0xFE
    if int(lossy2["mant"][17]) != int(enc["mant"][17]):
        assert not verify_chunked(lossy2, wp, 64, 64), "M1b mantissa truncation not caught"
    # M2 wrong row / permutation: swap two weights of the permuted buffer.
    bad = wp.clone(); b = bad.view(torch.int16)
    i, j = 5, 6
    while int(b[i]) == int(b[j]):
        j += 1
    b[i], b[j] = b[j].clone(), b[i].clone()
    assert check_perm(w, wp, 64, 64) and not check_perm(w, bad, 64, 64), "M2 permutation swap not caught"

    # M3 wrong tie order: a key that prefers the HIGHER row on equal logits.
    def key_mut(v, row):
        return (_cpu_c12_argmax_key(v, 0) & ~0xFFFFFFFF) | int(row)
    assert _cpu_c12_argmax_key(1.0, 3) > _cpu_c12_argmax_key(1.0, 9)
    assert not (key_mut(1.0, 3) > key_mut(1.0, 9)), "M3 mutant key unexpectedly keeps lowest-id ties"

    # M4 wrong row in verify (compare target[i] with the draft at row i instead of i + 1).
    def verify_mut(**kw):
        kw = dict(kw)
        li = kw["logits_indices"]
        kw["logits_indices"] = [li[max(0, k - 1)] if k > 0 else li[0] for k in range(len(li))]
        return _cpu_greedy_verify_ref(**kw)
    rng = np.random.default_rng(3)
    caught = False
    for _ in range(200):
        case = _random_verify_case(rng, 4, 4, vocab=2)
        _, n_st, _ = _stock_greedy_rejection_emulation(**case, cols=4)
        _, n_mut, _ = verify_mut(**case, sampled_cols=4)
        if n_mut != n_st:
            caught = True
            break
    assert caught, "M4 wrong-row verify mutant not caught by the stock emulation"


def test_patch_mechanics_and_idempotency() -> None:
    with tempfile.TemporaryDirectory(prefix="fi-c12-patch-") as tmp:
        root = Path(tmp)
        vocab_p = root / c12_patch.VOCAB_REL
        runner_p = root / c12_patch.RUNNER_REL
        vocab_p.parent.mkdir(parents=True, exist_ok=True)
        runner_p.parent.mkdir(parents=True, exist_ok=True)

        real_vllm = ROOT / "ref_repos" / "vllm" / "vllm"
        if (real_vllm / c12_patch.VOCAB_REL).is_file() and (real_vllm / c12_patch.RUNNER_REL).is_file():
            shutil.copy2(real_vllm / c12_patch.VOCAB_REL, vocab_p)
            shutil.copy2(real_vllm / c12_patch.RUNNER_REL, runner_p)
        else:
            vocab_p.write_text(MOCK_VOCAB_SRC, encoding="utf-8")
            runner_p.write_text(MOCK_RUNNER_SRC, encoding="utf-8")

        msgs = c12_patch.install(root)
        assert len(msgs) == sum(len(v) for v in c12_patch.EDITS.values())
        v1 = vocab_p.read_bytes()
        r1 = runner_p.read_bytes()
        assert c12_patch.MARKER.encode("utf-8") in v1
        assert c12_patch.MARKER.encode("utf-8") in r1
        py_compile.compile(str(vocab_p), doraise=True)
        py_compile.compile(str(runner_p), doraise=True)

        # Second pass must be idempotent.
        msgs2 = c12_patch.install(root)
        assert msgs2 == []
        assert vocab_p.read_bytes() == v1
        assert runner_p.read_bytes() == r1

        # Mixed marker state must raise loudly without corrupting files.
        vocab_p.write_text(MOCK_VOCAB_SRC, encoding="utf-8")
        try:
            c12_patch.install(root)
        except ValueError as exc:
            assert "Mixed FI_C12_HEAD" in str(exc)
        else:
            raise AssertionError("Expected ValueError on mixed FI_C12_HEAD markers")

        # Missing anchor in second file must raise without touching first file.
        vocab_p.write_text(MOCK_VOCAB_SRC, encoding="utf-8")
        broken_runner = MOCK_RUNNER_SRC.replace("shard_metadata = None", "broken_anchor = None")
        runner_p.write_text(broken_runner, encoding="utf-8")
        try:
            c12_patch.install(root)
        except ValueError:
            assert vocab_p.read_text(encoding="utf-8") == MOCK_VOCAB_SRC
            assert runner_p.read_text(encoding="utf-8") == broken_runner
        else:
            raise AssertionError("Expected ValueError on missing runner anchor")


def _materialize_full_vllm_tree(dest_vllm: Path) -> bool:
    """Populate dest_vllm from ref_repos/vllm git HEAD (including sparse-omitted files) or installed vllm."""
    ref_repo = ROOT / "ref_repos" / "vllm"
    if (ref_repo / ".git").exists() and shutil.which("git"):
        dest_vllm.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            ["git", "-C", str(ref_repo), "archive", "HEAD", "vllm"],
            capture_output=True,
        )
        if proc.returncode == 0 and proc.stdout:
            import io
            import tarfile

            with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
                tf.extractall(path=dest_vllm.parent)
            return (dest_vllm / "__init__.py").is_file()

    spec = importlib.util.find_spec("vllm")
    if spec is not None and spec.submodule_search_locations:
        installed = Path(next(iter(spec.submodule_search_locations))).resolve()
        if (installed / "__init__.py").is_file():
            shutil.copytree(installed, dest_vllm)
            return True
    return False


def test_all_patches_compose_in_sorted_order() -> None:
    """Apply ALL vm/patch_vllm_*.py in sorted filename order to a scratch vLLM copy and py_compile."""
    with tempfile.TemporaryDirectory(prefix="fi-c12-compose-") as tmp:
        pkg_parent = Path(tmp)
        scratch_vllm = pkg_parent / "vllm"
        have_full = _materialize_full_vllm_tree(scratch_vllm)
        if not have_full:
            # Fallback when neither git archive nor installed wheel is present: verify
            # sorted composition on the checked-out runner/vocab files directly.
            checked_out = ROOT / "ref_repos" / "vllm" / "vllm"
            if not (checked_out / c12_patch.RUNNER_REL).is_file():
                print("SKIP: neither ref_repos/vllm nor installed vllm found for full composition test")
                return
            shutil.copytree(checked_out, scratch_vllm)
            c12_patch.install(scratch_vllm)
            py_compile.compile(str(scratch_vllm / c12_patch.VOCAB_REL), doraise=True)
            py_compile.compile(str(scratch_vllm / c12_patch.RUNNER_REL), doraise=True)
            return

        patch_files = sorted(VM_DIR.glob("patch_vllm_*.py"))
        assert any(p.name == "patch_vllm_c12_head.py" for p in patch_files)
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else str(pkg_parent)

        for pass_num in (1, 2):
            for pf in patch_files:
                res = subprocess.run(
                    [sys.executable, str(pf)],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                assert res.returncode == 0, (
                    f"Sorted composition pass {pass_num} failed on {pf.name}:\n"
                    f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )

        compiled_count = 0
        for py_file in scratch_vllm.rglob("*.py"):
            py_compile.compile(str(py_file), doraise=True)
            compiled_count += 1
        assert compiled_count > 20
        assert c12_patch.MARKER in (scratch_vllm / c12_patch.VOCAB_REL).read_text(encoding="utf-8")
        assert c12_patch.MARKER in (scratch_vllm / c12_patch.RUNNER_REL).read_text(encoding="utf-8")


def test_c12_encoder_parity_and_corruption_refusal() -> None:
    ns = _load_runtime_namespace()
    encode_chunked = ns["fi_c12_encode_chunked"]
    verify_chunked = ns["fi_c12_verify_chunked"]
    ref_c12 = _load_ref_c12()

    gen = torch.Generator().manual_seed(20261211)
    N, K = 96, 128
    # Case 1: Normal + injected +-0.0, subnormals, +-inf, and wide exponents forcing escapes.
    w = (torch.randn((N, K), generator=gen) * 0.03).to(BF16)
    w_bits = w.view(torch.int16)
    w_bits[0, 0] = 0x0000  # +0.0
    w_bits[0, 1] = -32768  # -0.0 (0x8000)
    w_bits[0, 2] = 0x0001  # smallest +subnormal
    w_bits[0, 3] = -32767  # smallest -subnormal (0x8001)
    w_bits[1, 5] = 0x7F80  # +inf
    w_bits[2, 7] = -128    # -inf (0xFF80)
    for row in range(0, N, 7):
        w_bits[row, (row * 3) % K] = ((row % 250) << 7) | (row & 0x7F)

    wp = _cpu_permute_mma_v2(w)
    for tile_chunk in (1, 2, 1024):
        enc = encode_chunked(wp, N, K, tile_chunk=tile_chunk)
        assert verify_chunked(enc, wp, N, K, tile_chunk=tile_chunk)
        if ref_c12 is not None:
            ref = ref_c12.encode(wp, N, K)
            assert ref_c12.verify(enc, wp, N, K)
            assert enc["e0"] == ref["e0"]
            assert enc["n_esc"] == ref["n_esc"]
            assert enc["bytes"] == ref["bytes"]
            assert torch.equal(enc["mant"], ref["mant"])
            assert torch.equal(enc["expn"], ref["expn"])
            assert torch.equal(enc["esc_off"], ref["esc_off"])
            assert torch.equal(enc["esc_idx"], ref["esc_idx"])
            assert torch.equal(enc["esc_val"], ref["esc_val"])

    # Case 2: Zero-escape tensor (all exponents identical) & high-e0 (e0 = 241) tensor.
    w_uniform = torch.ones((32, 64), dtype=BF16)
    wp_u = _cpu_permute_mma_v2(w_uniform)
    enc_u = encode_chunked(wp_u, 32, 64, tile_chunk=1)
    assert enc_u["n_esc"] == 0
    assert verify_chunked(enc_u, wp_u, 32, 64, tile_chunk=1)

    # A uniform exponent 250 is covered by windows starting at 236..241 and
    # argmax picks the first (236), as engine/tests/c12.py does. Exponent 255 (Inf/NaN
    # payloads) is only covered by the window starting at 241, so this forces e0 = 241 and
    # also checks NaN payload bits round-trip.
    wp_250 = torch.zeros(32 * 64, dtype=BF16)
    wp_250.view(torch.int16).fill_((250 << 7) | 0x25)
    enc_250 = encode_chunked(wp_250, 32, 64, tile_chunk=1)
    assert enc_250["e0"] == 236 and enc_250["n_esc"] == 0
    assert verify_chunked(enc_250, wp_250, 32, 64)
    wp_hi = torch.zeros(32 * 64, dtype=BF16)
    wp_hi.view(torch.int16).fill_((255 << 7) | 0x25)
    enc_hi = encode_chunked(wp_hi, 32, 64, tile_chunk=1)
    assert enc_hi["e0"] == 241 and enc_hi["n_esc"] == 0
    assert verify_chunked(enc_hi, wp_hi, 32, 64)
    if ref_c12 is not None:
        assert ref_c12.encode(wp_hi, 32, 64)["e0"] == 241
        assert ref_c12.encode(wp_250, 32, 64)["e0"] == 236

    # Case 3: Every corruption mode MUST return False from verify_chunked.
    base = encode_chunked(wp, N, K, tile_chunk=2)
    assert base["n_esc"] >= 2

    def _clone_enc(d):
        return {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in d.items()
        }

    # 3a. 1-bit flip in non-escaped mantissa
    c_mant = _clone_enc(base)
    c_mant["mant"][10] ^= 1
    assert not verify_chunked(c_mant, wp, N, K)

    # 3b. 1-bit flip in exponent nibble
    c_exp = _clone_enc(base)
    c_exp["expn"][5] ^= 0x01
    assert not verify_chunked(c_exp, wp, N, K)

    # 3c. 1-bit flip in esc_val
    c_val = _clone_enc(base)
    c_val["esc_val"][0] ^= 1
    assert not verify_chunked(c_val, wp, N, K)

    # 3d. Out-of-order esc_idx within a tile or shifted index
    c_idx = _clone_enc(base)
    c_idx["esc_idx"][0] = (int(c_idx["esc_idx"][0].item()) + 1) % (16 * K)
    assert not verify_chunked(c_idx, wp, N, K)

    # 3e. Corrupted esc_off total
    c_off = _clone_enc(base)
    c_off["esc_off"][-1] -= 1
    assert not verify_chunked(c_off, wp, N, K)

    # 3f. Escape-bijection attack: weight has exponent e = e0 + 15 (so naive (e0 + 15) << 7
    # would reconstruct e without esc_val!), but escape record is omitted while nibble stays 15.
    # With an all-ones tensor the single e0+15 weight shifts the best window
    # (e0 + 1 then covers everything), so no escape is produced. Pin e0 = 100 with two
    # exponent clusters (100 and 114) instead; one weight at 115 = e0 + 15 must then escape.
    wp_bij = torch.zeros(32 * 64, dtype=BF16)
    bij_bits = wp_bij.view(torch.int16)
    bij_bits[: 32 * 32] = (100 << 7) | 0x11
    bij_bits[32 * 32 :] = (114 << 7) | 0x22
    e_target = 100 + 15
    bij_bits[0] = (e_target << 7) | 0x13
    enc_bij = encode_chunked(wp_bij, 32, 64)
    assert enc_bij["e0"] == 100
    assert enc_bij["n_esc"] == 1
    c_bij = _clone_enc(enc_bij)
    c_bij["esc_off"].zero_()
    c_bij["esc_idx"] = c_bij["esc_idx"][:0]
    c_bij["esc_val"] = c_bij["esc_val"][:0]
    assert not verify_chunked(c_bij, wp_bij, 32, 64), "escape bijection corruption must be refused"


def test_weight_sharing_and_memory_policy_cpu() -> None:
    ns = _load_runtime_namespace()
    ParallelLMHead = ns["ParallelLMHead"]
    VocabParallelEmbedding = ns["VocabParallelEmbedding"]
    find_reason = ns["fi_c12_find_weight_sharing_reason"]

    class DummyTarget(nn.Module):
        def __init__(self, tie_cfg: bool = False, tie_param: bool = False):
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=tie_cfg)
            self.embed_tokens = VocabParallelEmbedding(64, 32)
            self.lm_head = ParallelLMHead(64, 32)
            if tie_param:
                self.lm_head.tie_weights(self.embed_tokens)

    # 1. Unshared
    t_unshared = DummyTarget(tie_cfg=False, tie_param=False)
    assert find_reason(t_unshared, t_unshared.lm_head) == (True, False, "unshared")

    # 2. Config tie_word_embeddings=True
    t_cfg = DummyTarget(tie_cfg=True, tie_param=False)
    can_free, alias_mod, reason = find_reason(t_cfg, t_cfg.lm_head)
    assert not can_free and not alias_mod and "tie_word_embeddings" in reason

    # 3. Actual tied storage even if config flag is False
    t_tied = DummyTarget(tie_cfg=False, tie_param=True)
    can_free, alias_mod, reason = find_reason(t_tied, t_tied.lm_head)
    assert not can_free and not alias_mod and reason.startswith("shared_target_param:")

    # 4. Draft model shares the target ParallelLMHead module directly
    class DraftSharedMod(nn.Module):
        def __init__(self, head):
            super().__init__()
            self.lm_head = head

    d_shared = DraftSharedMod(t_unshared.lm_head)
    can_free, alias_mod, reason = find_reason(t_unshared, t_unshared.lm_head, draft_model=d_shared)
    assert not can_free and alias_mod and reason.startswith("shared_module:")

    # 5. Draft model shortlist helper holds a detached tensor view of target_lm_head.weight
    class DraftShortlist(nn.Module):
        def __init__(self, target_w):
            super().__init__()
            self.lm_head = ParallelLMHead(16, 32)
            self._fi_dflash_vocab = SimpleNamespace(
                _tracked_tensors=[(target_w.detach(), self.lm_head.weight, 0)]
            )

    d_short = DraftShortlist(t_unshared.lm_head.weight)
    can_free, alias_mod, reason = find_reason(t_unshared, t_unshared.lm_head, draft_model=d_short)
    assert not can_free and not alias_mod and "shared_draft:" in reason

    # 6. Draft model has its own independent (e.g. FP8) copy -> target BF16 head CAN be freed
    class DraftOwnCopy(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = ParallelLMHead(64, 32)

    d_own = DraftOwnCopy()
    assert find_reason(t_unshared, t_unshared.lm_head, draft_model=d_own) == (True, False, "unshared")

    # 7. Parameter sharing target storage nested deeper than the object scan's depth limit
    class Leaf(nn.Module):
        def __init__(self, t):
            super().__init__()
            self.w = nn.Parameter(t, requires_grad=False)

    deep = Leaf(t_unshared.lm_head.weight.detach()[:8])
    for _ in range(7):
        wrapper = nn.Module()
        wrapper.child = deep
        deep = wrapper
    can_free, alias_mod, reason = find_reason(t_unshared, t_unshared.lm_head, draft_model=deep)
    assert not can_free and reason.startswith("shared_draft_param:"), reason


def test_pure_greedy_dispatch_truth_table_cpu() -> None:
    ns = _load_runtime_namespace()
    is_pure = ns["_fi_c12_is_pure_greedy_params"]
    prepare_sample = ns["fi_c12_prepare_sample"]
    ParallelLMHead = ns["ParallelLMHead"]

    def _sp(**overrides):
        base = dict(
            temperature=0.0,
            presence_penalty=0.0,
            frequency_penalty=0.0,
            repetition_penalty=1.0,
            min_tokens=0,
            logprobs=None,
            logprob_token_ids=None,
            logit_bias=None,
            allowed_token_ids=None,
            bad_words=None,
            _bad_words_token_ids=None,
            structured_outputs=None,
            trace_decode_token_ids=None,
            thinking_token_budget=None,
            extra_args=None,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    assert is_pure(_sp())
    assert not is_pure(None)
    for bad_kw in (
        {"temperature": 0.6},
        {"presence_penalty": 0.2},
        {"frequency_penalty": -0.1},
        {"repetition_penalty": 1.1},
        {"min_tokens": 5},
        {"logprobs": 1},
        {"logprob_token_ids": [7]},
        {"logit_bias": {3: 2.0}},
        {"allowed_token_ids": [1, 2]},
        {"bad_words": ["stop"]},
        {"_bad_words_token_ids": [[1, 2]]},
        {"structured_outputs": object()},
        {"trace_decode_token_ids": [10]},
        {"thinking_token_budget": 64},  # forced end-of-thinking needs logits
        {"extra_args": {"k": "v"}},
    ):
        assert not is_pure(_sp(**bad_kw)), f"Expected non-pure for {bad_kw}"

    # Also test fi_c12_prepare_sample guards with a mock head & runner.
    class Sampler:
        def __init__(self):
            self.compute_nans = False
            self.return_sampling_mask = False
            self.trace_replay_state = None
            self.sampling_states = SimpleNamespace(
                temperature=SimpleNamespace(np=np.zeros(16, dtype=np.float32))
            )
            self.needs_logits_processing = np.zeros(16, dtype=bool)
            self.may_mask_logits = np.zeros(16, dtype=bool)

        def add_request(self, req_idx, sp):
            self.sampling_states.temperature.np[req_idx] = sp.temperature

        def get_logprobs_dims(self, idx_np):
            return None

    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):  # type: ignore[override]
            return True

    fake_head = SimpleNamespace(
        argmax_enabled=True,
        _sampler_bound=True,
        tp_size=1,
        has_bias=False,
        vocab_limit=128,
        K=32,
        req_pure_greedy=np.array([True, True, False, False], dtype=np.bool_),
        _armed_for_next_apply=False,
        _pending_argmax=None,
    )
    fake_head.disarm = lambda: (
        setattr(fake_head, "_armed_for_next_apply", False),
        setattr(fake_head, "_pending_argmax", None),
    )

    lm_head = ParallelLMHead(128, 32)
    target_model = SimpleNamespace(
        lm_head=lm_head,
        logits_processor=SimpleNamespace(
            logits_as_input=False,
            soft_cap=None,
            scale=1.0,
            head_dtype=None,
        ),
    )
    class RejectionSampler:
        def __init__(self, sampler):
            self.sampler = sampler
            self.watermark_key = None
            self.num_speculative_steps = 3
            self.synthetic_conditional_rates = None
            self.fly_window_size = 0
            self.enable_adaptive_verification = False

    sampler_obj = Sampler()
    runner = SimpleNamespace(
        model=target_model,
        batch_sharder=None,
        masked_token_ids=None,
        vllm_config=SimpleNamespace(watermark_config=None),
        model_config=SimpleNamespace(logits_processors=None),
        sampler=sampler_obj,
        rejection_sampler=RejectionSampler(sampler_obj),
    )
    batch = SimpleNamespace(
        num_reqs=1,
        num_draft_tokens=3,
        has_structured_output_reqs=False,
        idx_mapping_np=np.array([0], dtype=np.intp),
        cu_num_logits_np=np.array([0, 4], dtype=np.int32),
    )
    hs = torch.zeros((4, 32), dtype=BF16).as_subclass(FakeCudaTensor)

    assert prepare_sample(fake_head, runner, batch, None, hs)
    assert fake_head._armed_for_next_apply is True

    # Non-pure slot 2 -> False
    batch_nonpure = SimpleNamespace(**{**batch.__dict__, "idx_mapping_np": np.array([2], dtype=np.intp)})
    assert not prepare_sample(fake_head, runner, batch_nonpure, None, hs)
    assert fake_head._armed_for_next_apply is False

    # M = 9 -> False
    hs9 = torch.zeros((9, 32), dtype=BF16).as_subclass(FakeCudaTensor)
    assert not prepare_sample(fake_head, runner, batch, None, hs9)

    # grammar_output present -> False
    assert not prepare_sample(fake_head, runner, batch, object(), hs)

    # soft_cap present -> False
    target_model.logits_processor.soft_cap = 50.0
    assert not prepare_sample(fake_head, runner, batch, None, hs)
    target_model.logits_processor.soft_cap = None

    # fly_window_size > 0 -> False
    runner.rejection_sampler.fly_window_size = 2
    assert not prepare_sample(fake_head, runner, batch, None, hs)
    runner.rejection_sampler.fly_window_size = 0
    assert prepare_sample(fake_head, runner, batch, None, hs)

    # sampler-side processing flags (thinking budget, penalties, custom procs) -> False
    sampler_obj.needs_logits_processing[0] = True
    assert not prepare_sample(fake_head, runner, batch, None, hs)
    sampler_obj.needs_logits_processing[0] = False
    sampler_obj.may_mask_logits[0] = True
    assert not prepare_sample(fake_head, runner, batch, None, hs)
    sampler_obj.may_mask_logits[0] = False

    # more logits per request than sampled columns -> False (verify kernel would overflow)
    runner.rejection_sampler.num_speculative_steps = 2
    assert not prepare_sample(fake_head, runner, batch, None, hs)
    runner.rejection_sampler.num_speculative_steps = 3

    # cu_num_logits inconsistent with M -> False
    batch_bad_cu = SimpleNamespace(**{**batch.__dict__, "cu_num_logits_np": np.array([0, 3], dtype=np.int32)})
    assert not prepare_sample(fake_head, runner, batch_bad_cu, None, hs)

    # custom / watermark rejection sampler -> False
    runner.rejection_sampler.watermark_key = 7
    assert not prepare_sample(fake_head, runner, batch, None, hs)
    runner.rejection_sampler.watermark_key = None
    real_rs = runner.rejection_sampler
    runner.rejection_sampler = SimpleNamespace(**real_rs.__dict__)
    assert not prepare_sample(fake_head, runner, batch, None, hs)
    runner.rejection_sampler = real_rs

    # plain path: two logits for one request -> False; one logit -> True
    batch_plain = SimpleNamespace(**{**batch.__dict__, "num_draft_tokens": 0,
                                     "cu_num_logits_np": np.array([0, 1], dtype=np.int32)})
    hs1 = torch.zeros((1, 32), dtype=BF16).as_subclass(FakeCudaTensor)
    assert prepare_sample(fake_head, runner, batch_plain, None, hs1)
    hs2 = torch.zeros((2, 32), dtype=BF16).as_subclass(FakeCudaTensor)
    batch_plain2 = SimpleNamespace(**{**batch_plain.__dict__, "cu_num_logits_np": np.array([0, 2], dtype=np.int32)})
    assert not prepare_sample(fake_head, runner, batch_plain2, None, hs2)
    assert prepare_sample(fake_head, runner, batch, None, hs)


def test_cpu_argmax_key_and_greedy_verify_reference() -> None:
    ordered_vals = [
        float("-inf"),
        -3.0e38,
        -100.0,
        -1.0,
        -1.0e-38,
        -9.18355e-41,  # BF16 negative subnormal
        0.0,
        9.18355e-41,   # BF16 positive subnormal
        1.0e-38,
        1.0,
        100.0,
        3.0e38,
        float("inf"),
    ]
    prev_key = 0
    for v in ordered_vals:
        k = _cpu_c12_argmax_key(v, row=17)
        assert k > prev_key, f"Key monotonicity violated at {v}: {k:#x} <= {prev_key:#x}"
        prev_key = k

    # -0.0 and +0.0 MUST map to identical upper 32 bits so lowest row wins regardless of sign!
    k_neg0_low_id = _cpu_c12_argmax_key(-0.0, row=3)
    k_pos0_high_id = _cpu_c12_argmax_key(+0.0, row=9)
    assert k_neg0_low_id > k_pos0_high_id
    assert (k_neg0_low_id & 0xFFFFFFFF) == 0xFFFFFFFF - 3

    k_pos0_low_id = _cpu_c12_argmax_key(+0.0, row=3)
    k_neg0_high_id = _cpu_c12_argmax_key(-0.0, row=9)
    assert k_pos0_low_id > k_neg0_high_id

    # NaN maps to -inf so in-bounds finite values always beat NaN, and all-NaN picks row 0.
    assert _cpu_c12_argmax_key(-1000.0, row=50) > _cpu_c12_argmax_key(float("nan"), row=0)
    all_nan_winner = 0xFFFFFFFF - (max(_cpu_c12_argmax_key(float("nan"), r) for r in range(8)) & 0xFFFFFFFF)
    assert all_nan_winner == 0

    # Greedy verify reference checks:
    # Req 0: 3 drafts [11, 22, 33], target argmax [11, 22, 99, 44] -> 2 drafts accepted + replacement 99 => num_sampled=3, num_rejected=1
    # Req 1: 2 drafts [55, 66], target argmax [55, 66, 77] -> all 2 accepted + bonus 77 => num_sampled=3, num_rejected=0
    # Req 2: chunked prefill (seq_len=4 < prefill_len=10), 1 logit -> num_sampled=0, num_rejected=0
    # Req 3: placeholder draft (pos_next - 1 < prefill_len) -> draft forced to -1 => rejected at i=0 => num_sampled=1, num_rejected=1
    sampled, n_samp, n_rej = _cpu_greedy_verify_ref(
        target_argmax=[11, 22, 99, 44, 55, 66, 77, 88, 12, 34],
        idx_mapping=[0, 1, 2, 3],
        cu_num_logits=[0, 4, 7, 8, 10],
        logits_indices=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        input_ids=[100, 11, 22, 33, 200, 55, 66, 300, 400, 12],
        positions=[10, 11, 12, 13, 20, 21, 22, 3, 5, 6],
        prefill_len=[5, 5, 10, 6],  # For req 3: p_len=6, pos_next=6, i=0 => 6 - 1 = 5 < 6 => placeholder!
        seq_lens=[14, 23, 4, 6],
        sampled_cols=4,
    )
    assert n_samp == [3, 3, 0, 1]
    assert n_rej == [1, 0, 0, 1]
    assert sampled[0][:3] == [11, 22, 99]
    assert sampled[1][:3] == [55, 66, 77]
    assert sampled[3][:1] == [12]


def _resolve_or_compile_cubin(
    explicit_cubin: str | None,
) -> tuple[str, tempfile.TemporaryDirectory | None]:
    for cand in (
        explicit_cubin,
        os.environ.get("FI_C12_CUBIN", "").strip(),
        os.environ.get("FI_MOE_CUBIN", "").strip(),
    ):
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand), None

    cu_candidates = [
        ROOT / "engine" / "kernels" / "fi_kernels_v2.cu",
        VM_DIR / "engine" / "kernels" / "fi_kernels_v2.cu",
        Path("/content/fi/engine/kernels/fi_kernels_v2.cu"),
    ]
    cu_src = next((p for p in cu_candidates if p.is_file()), None)
    nvcc = (
        "/usr/local/cuda/bin/nvcc"
        if os.path.isfile("/usr/local/cuda/bin/nvcc")
        else shutil.which("nvcc")
    )
    if cu_src is None or nvcc is None:
        raise FileNotFoundError(
            f"Cannot compile fi_kernels_v2.cu (cu_src={cu_src}, nvcc={nvcc}); pass --cubin or set FI_C12_CUBIN"
        )
    major, minor = torch.cuda.get_device_capability(0)
    arch_flags = (
        ["-gencode", "arch=compute_120a,code=sm_120a"]
        if (major, minor) == (12, 0)
        else [f"-arch=sm_{major}{minor}"]
    )
    tmpdir = tempfile.TemporaryDirectory(prefix="fi-c12-cubin-")
    cubin_out = str(Path(tmpdir.name) / f"fi_kernels_v2_sm{major}{minor}.cubin")
    cmd = [nvcc, "-O3", "-cubin", *arch_flags, "-o", cubin_out, str(cu_src)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tmpdir.cleanup()
        raise RuntimeError(
            f"nvcc compile failed ({' '.join(cmd)}):\n{proc.stdout}\n{proc.stderr}"
        )
    return cubin_out, tmpdir


# Env the GPU suite needs for its WHOLE duration. fi_c12_install_on_runner reads FI_C12_HEAD,
# FI_C12_CUBIN, FI_C12_ARGMAX and FI_C12_KEEP_BF16 at CALL time, but _load_runtime_namespace restores
# the env as soon as the namespace is built. Without this scope the section-6 install returned None
# (false FAIL on a correct GPU), and mutant subprocesses resolved the CLEAN cubin from the default
# search path instead of the mutant passed via --cubin.
_GPU_SUITE_FORCE_UNSET = ("FI_C12_KEEP_BF16", "FI_MOE_CUBIN")


@contextlib.contextmanager
def _scoped_c12_env(cubin_path: str, keep_bf16: str = "0"):
    want = {"FI_C12_HEAD": "1", "FI_C12_CUBIN": str(cubin_path), "FI_C12_ARGMAX": "1",
            "FI_C12_KEEP_BF16": keep_bf16}
    keys = set(want) | set(_GPU_SUITE_FORCE_UNSET)
    saved = {k: os.environ.get(k) for k in keys}
    try:
        for k in _GPU_SUITE_FORCE_UNSET:
            os.environ.pop(k, None)
        os.environ.update(want)
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_gpu_env_scoping_cpu() -> None:
    """CPU control-flow proof for the run22b-follow-up blocker: outside the scope the installer is a
    no-op (returns None), inside it the installer is enabled and resolves exactly the suite's cubin."""
    with tempfile.TemporaryDirectory(prefix="fi-c12-env-") as td:
        cub = os.path.join(td, "mutant_x.cubin")
        Path(cub).write_bytes(b"\0")
        saved = {k: os.environ.pop(k, None) for k in ("FI_C12_HEAD", "FI_C12_CUBIN", "FI_C12_KEEP_BF16")}
        try:
            ns = _load_runtime_namespace({"FI_C12_HEAD": "1", "FI_C12_CUBIN": cub, "FI_C12_ARGMAX": "1"})
            runner = SimpleNamespace(model=nn.Module(), is_pooling_model=False, is_last_pp_rank=True)
            # Old behaviour: namespace built under the overrides, env already restored -> install is a no-op.
            assert ns["fi_c12_install_on_runner"](runner) is None, "control: expected no-op with env restored"
            with _scoped_c12_env(cub):
                assert ns["fi_c12_enabled"]() and ns["fi_c12_argmax_enabled"]()
                assert ns["_fi_c12_resolve_cubin_path"](torch.device("cpu")) == cub
                try:
                    ns["fi_c12_install_on_runner"](runner)
                    raise AssertionError("installer did not run inside the scope")
                except RuntimeError as exc:  # enabled: proceeds to the head lookup on the bare module
                    assert "could not locate target ParallelLMHead" in str(exc), exc
                os.environ["FI_MOE_CUBIN"] = "/nonexistent"  # must not leak in from an outer scope
            assert os.environ.get("FI_C12_HEAD") is None and os.environ.get("FI_C12_CUBIN") is None
            assert os.environ.get("FI_MOE_CUBIN") is None
            with _scoped_c12_env(cub, keep_bf16="1"):
                assert os.environ["FI_C12_KEEP_BF16"] == "1"
            assert ns["fi_c12_install_on_runner"](runner) is None
        finally:
            for k, v in saved.items():
                if v is not None:
                    os.environ[k] = v


def _sync_outside_capture(device: torch.device, where: str) -> None:
    """Every reference / comparison in the GPU suite runs eagerly, after an explicit device sync."""
    assert not torch.cuda.is_current_stream_capturing(), f"{where}: check computed inside a CUDA graph capture"
    torch.cuda.synchronize(device)


def _nan_filled(shape, dtype, device) -> torch.Tensor:
    """NaN-prefilled output: a launch that writes nothing cannot pass a bitwise check by matching another
    untouched (zero) torch.empty allocation."""
    return torch.full(shape, float("nan"), dtype=dtype, device=device)


def _launch_c12_fp32(cubin, enc: dict, x2d, y, N: int, K: int, grid_x: int, stream_ptr: int) -> None:
    c_void_p, c_int = ctypes.c_void_p, ctypes.c_int
    cubin.launch(cubin.fn_c12_fp32, grid_x, 1, 256, stream_ptr, [
        c_void_p(enc["mant"].data_ptr()), c_void_p(enc["expn"].data_ptr()), c_void_p(enc["esc_off"].data_ptr()),
        c_void_p(enc["esc_idx"].data_ptr()), c_void_p(enc["esc_val"].data_ptr()), c_int(int(enc["e0"])),
        c_void_p(x2d.data_ptr()), c_void_p(y.data_ptr()), c_int(N), c_int(K), c_int(int(x2d.shape[0]))])


def _launch_gemv_mma2(cubin, fn, wp, x2d, y, N: int, K: int, grid_x: int, stream_ptr: int) -> None:
    c_void_p, c_int = ctypes.c_void_p, ctypes.c_int
    cubin.launch(fn, grid_x, 1, 256, stream_ptr, [
        c_void_p(wp.data_ptr()), c_void_p(x2d.data_ptr()), c_void_p(y.data_ptr()),
        c_int(N), c_int(K), c_int(int(x2d.shape[0]))])


def _wp_index_to_rc(i: int, K: int) -> tuple[int, int]:
    """Element i of permute_mma_v2 output -> (row, col) of W (mirror of the kernel's index math)."""
    it, o = divmod(int(i), 8)
    tj, lane = divmod(it, 32)
    R, j = divmod(tj, K // 16)
    g, t = lane >> 2, lane & 3
    r0, c0 = R * 16 + g, j * 16 + 2 * t
    r1, c1 = r0 + 8, c0 + 8
    return ((r0, c0), (r0, c0 + 1), (r1, c0), (r1, c0 + 1), (r0, c1), (r0, c1 + 1), (r1, c1), (r1, c1 + 1))[o]


def _fp64_ref_and_bound(x2d: torch.Tensor, w: torch.Tensor, rows_chunk: int = 32768):
    """FP64 logits (BF16 x BF16 products are exact in FP64) and sum_k |x||w| per logit (for the bound)."""
    xd = x2d.double()
    xa = xd.abs()
    refs, mags = [], []
    for r0 in range(0, int(w.shape[0]), rows_chunk):
        wd = w[r0 : r0 + rows_chunk].double()
        refs.append(xd @ wd.T)
        mags.append(xa @ wd.abs().T)
    return torch.cat(refs, dim=1), torch.cat(mags, dim=1)


def _check_fp32_bound(label: str, y: torch.Tensor, ref64: torch.Tensor, mag64: torch.Tensor, K: int) -> None:
    """|y - exact| <= (K + 16) * 2^-22 * sum|x||w| (any FP32 summation order, generous for tensor-core
    accumulation) + 2^-8 |exact| for a BF16-rounded output + 1e-30 (flushed subnormal products).
    Per logit, in FP64, so it cannot overflow and cannot be satisfied by an all-zero or unwritten output."""
    yd = y.double()
    assert bool(torch.isfinite(yd).all()), f"{label}: non-finite logits"
    tol = (K + 16) * 2.0 ** -22 * mag64 + 1e-30
    if y.dtype == BF16:
        tol = tol + 2.0 ** -8 * ref64.abs()
    err = (yd - ref64).abs()
    bad = err > tol
    if bool(bad.any()):
        i = int(torch.argmax((err / tol).flatten()))
        raise AssertionError(f"{label}: {int(bad.sum())}/{y.numel()} logits outside the FP32 error bound; "
                             f"worst flat={i} got={float(yd.flatten()[i])} want={float(ref64.flatten()[i])}")


def _cos64(a: torch.Tensor, b: torch.Tensor) -> float:
    ad, bd = a.double().flatten(), b.double().flatten()
    return float((ad @ bd) / (ad.norm() * bd.norm()).clamp_min(1e-300))


def _extract_weights_via_kernel(launch_fp32, N: int, K: int, device) -> torch.Tensor:
    """W_dec[n, k] = launch(x = e_k)[n] through the real kernel decode; exact for finite weights
    (one product with 1.0 plus +0 terms). Returns BF16 [N, K]."""
    out = torch.empty((N, K), dtype=BF16, device=device)
    eye = torch.zeros((8, K), dtype=BF16, device=device)
    y = torch.empty((8, N), dtype=FP32, device=device)
    ar = torch.arange(8, device=device)
    for k0 in range(0, K, 8):
        eye.zero_()
        eye[ar, k0 + ar] = 1.0
        y.fill_(float("nan"))
        launch_fp32(eye, y)
        out[:, k0 : k0 + 8] = y.T.to(BF16)
    _sync_outside_capture(device, "one-hot weight extraction")
    return out


def _dump_decoded_bits(cubin, lib, enc: dict, N_padded: int, K: int, device) -> torch.Tensor:
    """Raw c12-decoded BF16 bits (int16 [N_padded*K], permute_mma_v2 order) from c12_decode_dump: the
    same C12Fragments load/decode as the GEMMs, integer-only, so -0.0 / subnormals / inf / NaN payloads
    are visible. Output is prefilled with the sentinel 0x5A5A, so an unwritten slot shows as a mismatch."""
    fn = cubin._resolve(lib, "c12_decode_dump")
    out = torch.full((N_padded * K,), 0x5A5A, dtype=torch.int16, device=device)
    c_void_p, c_int = ctypes.c_void_p, ctypes.c_int
    frags = N_padded * K // 8
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    cubin.launch(fn, min((frags + 255) // 256, 8192), 1, 256, stream_ptr, [
        c_void_p(enc["mant"].data_ptr()), c_void_p(enc["expn"].data_ptr()), c_void_p(enc["esc_off"].data_ptr()),
        c_void_p(enc["esc_idx"].data_ptr()), c_void_p(enc["esc_val"].data_ptr()), c_int(int(enc["e0"])),
        c_void_p(out.data_ptr()), c_int(N_padded), c_int(K)])
    _sync_outside_capture(device, "c12_decode_dump")
    return out


def _check_dump_bitwise(label: str, dumped_i16: torch.Tensor, wp_or_w: torch.Tensor) -> None:
    want = wp_or_w.reshape(-1).view(torch.int16)
    bad = dumped_i16 != want
    if bool(bad.any()):
        idx = torch.nonzero(bad).flatten()[:5].cpu().tolist()
        raise AssertionError(f"{label}: raw decoded BF16 bits differ at {int(bad.sum())}/{want.numel()} slots, "
                             f"first {idx}")


def _cpu_unpermute(wp_flat: torch.Tensor, N: int, K: int) -> torch.Tensor:
    """Inverse of _cpu_permute_mma_v2 (N a multiple of 16)."""
    tiles, kb = N // 16, K // 16
    return wp_flat.reshape(tiles, kb, 8, 4, 2, 2, 2).permute(0, 5, 2, 1, 4, 3, 6).reshape(N, K)


def _cublas_same_input_info(tag: str, x_all: torch.Tensor, w_dec: torch.Tensor, w: torch.Tensor, device) -> None:
    """INFO only: cuBLAS(x, one-hot-extracted W) vs cuBLAS(x, W). w_dec may legitimately differ from W in
    the sign of zero / MMA-flushed subnormals, which cuBLAS may then treat differently."""
    ndiff = []
    for M in range(1, 9):
        xm = x_all[:M].contiguous()
        a, b = F.linear(xm, w_dec), F.linear(xm, w)
        _sync_outside_capture(device, f"{tag}cuBLAS same-input M={M}")
        ndiff.append(int((a.view(torch.int16) != b.view(torch.int16)).sum()))
    print(f"INFO: {tag}cuBLAS(x, one-hot-extracted W) vs cuBLAS(x, W) differing logits per M=1..8 "
          f"(diagnostic, expected all 0): {ndiff}")


def _check_weights_bitwise(label: str, w_dec: torch.Tensor, w_ref: torch.Tensor, w_orig: torch.Tensor):
    """(1) c12-decoded W == W through the unencoded BF16 path, bitwise, everywhere; (2) == original bits,
    except the sign of zero (the MMA accumulator starts at +0, so x=e_k cannot show -0.0; the sign bit
    is proven by fi_c12_verify_chunked and vm/test_c12_numpy_roundtrip.py) and subnormals that BOTH
    MMA paths flush identically (hardware, not decode). Returns (zeros, flushed) counts."""
    _check_bits(f"{label}: c12-decoded W vs BF16-path W (one-hot extraction)", w_dec, w_ref)
    o = w_orig.view(torch.int16).to(torch.int32) & 0xFFFF
    d = w_dec.view(torch.int16).to(torch.int32) & 0xFFFF
    o_zero = (o & 0x7FFF) == 0
    o_sub = ((o & 0x7F80) == 0) & ~o_zero
    d_zero = (d & 0x7FFF) == 0
    flushed = o_sub & d_zero
    canon_o = torch.where(o_zero | flushed, torch.zeros_like(o), o)
    canon_d = torch.where(d_zero, torch.zeros_like(d), d)
    bad = canon_o != canon_d
    if bool(bad.any()):
        rc = torch.nonzero(bad)[:5].cpu().tolist()
        raise AssertionError(f"{label}: kernel-decoded W differs from the original BF16 bits at "
                             f"{int(bad.sum())} positions, first {rc}")
    return int(o_zero.sum()), int(flushed.sum())


def _run_gpu_suite(cubin_path: str) -> None:
    with _scoped_c12_env(cubin_path):
        _run_gpu_suite_body(cubin_path)


def _run_gpu_suite_body(cubin_path: str) -> None:
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")

    ns = _load_runtime_namespace(
        {"FI_C12_HEAD": "1", "FI_C12_CUBIN": cubin_path, "FI_C12_ARGMAX": "1"}
    )
    _FiC12Cubin = ns["_FiC12Cubin"]
    _FiC12Head = ns["_FiC12Head"]
    ParallelLMHead = ns["ParallelLMHead"]
    VocabParallelEmbedding = ns["VocabParallelEmbedding"]
    install_on_runner = ns["fi_c12_install_on_runner"]
    lib = ns["_fi_c12_get_libcuda"]()

    # 1. Verify capture-time cubin load refusal before caching cubin.
    warm_x = torch.zeros((1, 16), dtype=BF16, device=device)
    s_cap = torch.cuda.Stream(device=device)
    s_cap.wait_stream(torch.cuda.current_stream(device))
    g_refuse = torch.cuda.CUDAGraph()
    captured_err = False
    # This capture is EMPTY on purpose: the loader must refuse before enqueueing anything, so torch's
    # "The CUDA Graph is empty" UserWarning is expected here (run22b log line 1) and is silenced.
    with torch.cuda.stream(s_cap), warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The CUDA Graph is empty")
        g_refuse.capture_begin()
        try:
            _FiC12Cubin(cubin_path, device)
        except RuntimeError as exc:
            captured_err = "during CUDA graph capture" in str(exc)
        finally:
            g_refuse.capture_end()
    del warm_x, g_refuse
    torch.cuda.synchronize(device)
    assert captured_err, "Expected _FiC12Cubin to refuse loading during CUDA graph capture"
    assert not torch.cuda.is_current_stream_capturing(), "capture still open after refusal test"
    assert torch.cuda.current_stream(device) == torch.cuda.default_stream(device), "refusal test leaked its stream"
    print("PASS: GPU cubin load refused during CUDA graph capture (empty capture is expected)")

    # 2. Encode + verify + gemv_mma2_c12_bf16 bitwise parity vs gemv_mma2_c12 and gemv_mma2.
    gen = torch.Generator(device="cpu").manual_seed(20261211)
    N, K = 4096, 2048
    w = (torch.randn((N, K), generator=gen) * 0.02).to(BF16).to(device)
    # Inject signed zeros, subnormals, and multi-exponent escapes.
    wb = w.view(torch.int16)
    wb[0, 0] = 0
    wb[0, 1] = -32768
    wb[3, 7] = 1
    wb[19, 11] = (240 << 7) | 0x3A
    wb[2047, 511] = (12 << 7) | 0x55

    head = _FiC12Head.encode_from_weight(w, org_vocab_size=N, cubin_path=cubin_path)
    cubin = head.cubin
    fn_gemv_bf16_orig = cubin._resolve(lib, "gemv_mma2")
    verify_chunked = ns["fi_c12_verify_chunked"]

    # Permute w for gemv_mma2 reference comparison (NaN-prefilled: a no-op permute cannot pass).
    wp = _nan_filled((N * K,), BF16, device)
    c_void_p, c_int = ctypes.c_void_p, ctypes.c_int
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    cubin.launch(
        cubin.fn_permute,
        512,
        1,
        256,
        stream_ptr,
        [c_void_p(w.data_ptr()), c_void_p(wp.data_ptr()), c_int(N), c_int(K)],
    )
    _sync_outside_capture(device, "permute")
    _check_bits("test permute_mma_v2 vs CPU mirror", wp.cpu(), _cpu_permute_mma_v2(w.cpu()))
    enc_ok = {k: getattr(head, k) for k in ("mant", "expn", "esc_off", "esc_idx", "esc_val")} | {"e0": head.e0}
    assert verify_chunked(enc_ok, wp, N, K), "load verify rejects the correct encoding"

    def c12_fp32(x2d, y, enc=None):
        _launch_c12_fp32(cubin, enc or enc_ok, x2d, y, N, K, head.grid_x, stream_ptr)

    def bf16_fp32(x2d, y):
        _launch_gemv_mma2(cubin, fn_gemv_bf16_orig, wp, x2d, y, N, K, head.grid_x, stream_ptr)

    x_all = (torch.randn((8, K), generator=gen) * 0.5).to(BF16).to(device)
    m1_rows_bf16 = []
    m1_rows_argmax = []
    for m in range(8):
        xm = x_all[m : m + 1].contiguous()
        ym = _nan_filled((1, N), BF16, device)
        head.launch_bf16(xm, ym)
        m1_rows_bf16.append(ym[0].clone())
        m1_rows_argmax.append(int(head.launch_argmax(xm)[0].item()))
    _sync_outside_capture(device, "M=1 rows")

    for M in range(1, 9):
        xm = x_all[:M].contiguous()
        y_bf16 = _nan_filled((M, N), BF16, device)
        head.launch_bf16(xm, y_bf16)
        y_c12_fp32 = _nan_filled((M, N), FP32, device)
        c12_fp32(xm, y_c12_fp32)
        y_orig_fp32 = _nan_filled((M, N), FP32, device)
        bf16_fp32(xm, y_orig_fp32)
        # Explicit sync before any read; every reference below is computed eagerly, outside any capture.
        _sync_outside_capture(device, f"c12 launches M={M}")
        assert not bool(torch.isnan(y_orig_fp32).any()), f"gemv_mma2 reference left unwritten logits at M={M}"

        # Lossless c12 FP32 must equal unencoded gemv_mma2 FP32 bit-for-bit, and direct BF16 must equal .to(BF16) bit-for-bit!
        _check_bits(f"c12_fp32 vs gemv_mma2 M={M}", y_c12_fp32, y_orig_fp32)
        _check_bits(f"c12_bf16 vs c12_fp32.to(bf16) M={M}", y_bf16, y_c12_fp32.to(BF16))

        # Numerical sanity vs FP64 and cuBLAS F.linear. (run22b root cause: the old FP32
        # F.cosine_similarity overflowed. w[19, 11] ~ 1.5e34, its logit squared > FLT_MAX, so the
        # L2 norms were inf, x/inf = 0 and cos was exactly 0.0 even for identical vectors.) All
        # numerics below are FP64 and per-logit, with a rigorous FP32-accumulation bound.
        ref64, mag64 = _fp64_ref_and_bound(xm, w)
        y_cublas = F.linear(xm, w)
        _sync_outside_capture(device, f"cuBLAS M={M}")
        _check_fp32_bound(f"c12_fp32 vs FP64 M={M}", y_c12_fp32, ref64, mag64, K)
        _check_fp32_bound(f"c12_bf16 vs FP64 M={M}", y_bf16, ref64, mag64, K)
        _check_fp32_bound(f"cuBLAS vs FP64 M={M}", y_cublas, ref64, mag64, K)
        cos = _cos64(y_bf16, y_cublas)
        assert cos > 0.999999, f"cuBLAS cosine (FP64) too low at M={M}: {cos}"

        # Batch invariance across M=1..8 for both BF16 logits and fused argmax
        argmax_m = head.launch_argmax(xm)
        _sync_outside_capture(device, f"argmax M={M}")
        ref_argmax_m = torch.argmax(y_bf16, dim=-1)
        assert torch.equal(argmax_m, ref_argmax_m), f"argmax mismatch vs torch.argmax at M={M}"
        for m in range(M):
            _check_bits(f"batch_invariance bf16 M={M} row={m}", y_bf16[m], m1_rows_bf16[m])
            assert int(argmax_m[m].item()) == m1_rows_argmax[m], (
                f"batch_invariance argmax M={M} row={m}: {int(argmax_m[m].item())} != {m1_rows_argmax[m]}"
            )
    assert int(head.arrivals.item()) == 0, "arrivals not reset"
    print("PASS: GPU gemv_mma2_c12_bf16 & gemv_mma2_c12_argmax lossless parity + batch invariance (M=1..8)")

    # 2b. Reconstructed weights, bit for bit, through the KERNEL's own decode: one-hot x = e_k gives
    # y[n] = W_dec[n, k] * 1.0 exactly (one exact MMA product plus +0 sums).
    # Hard gate: RAW decoded bits from the kernels' own C12Fragments decode == original W bits, every
    # slot, incl. -0.0 (w[0, 1]), the subnormal w[3, 7] and both escapes; unpermuted == W exactly.
    dumped = _dump_decoded_bits(cubin, lib, enc_ok, N, K, device)
    _check_dump_bitwise("c12_decode_dump vs permute(W)", dumped, wp)
    _check_bits("c12_decode_dump unpermuted vs original W",
                _cpu_unpermute(dumped.cpu().view(BF16), N, K), w.cpu())
    # GPU exhaustive: all 65536 BF16 bit patterns (+-0, subnormals, +-inf, every NaN payload).
    allbits = (torch.randperm(65536, generator=gen) - 32768).to(torch.int16).view(BF16).reshape(64, 1024)
    head_all = _FiC12Head.encode_from_weight(allbits.to(device), org_vocab_size=64, cubin_path=cubin_path)
    enc_all = {k: getattr(head_all, k) for k in ("mant", "expn", "esc_off", "esc_idx", "esc_val")} | {"e0": head_all.e0}
    _check_dump_bitwise("c12_decode_dump all 65536 BF16 patterns",
                        _dump_decoded_bits(cubin, lib, enc_all, 64, 1024, device),
                        _cpu_permute_mma_v2(allbits).to(device))
    del head_all, enc_all
    print(f"PASS: GPU raw c12-decoded BF16 bits == original W bit for bit ({N}x{K} incl. -0.0, subnormal, "
          f"escapes; and all 65536 BF16 patterns incl. +-0, subnormals, +-inf, NaN payloads)")

    # One-hot extraction through the c12 GEMM itself (MMA path): parity with the unencoded BF16 GEMM
    # (hard), and == original W up to the sign of zero and identically-flushed subnormals.
    w_dec = _extract_weights_via_kernel(c12_fp32, N, K, device)
    w_ref = _extract_weights_via_kernel(bf16_fp32, N, K, device)
    n_zero, n_flushed = _check_weights_bitwise("c12 lm_head", w_dec, w_ref, w)
    print(f"PASS: GPU one-hot extraction through gemv_mma2_c12 == through unencoded gemv_mma2 bitwise, and == W "
          f"up to zero sign ({n_zero} zeros) / identically flushed subnormals ({n_flushed})")
    # Diagnostic only (never fails): cuBLAS on the one-hot-extracted W vs on the original W.
    _cublas_same_input_info("", x_all, w_dec, w, device)

    # 2c. Data mutants: flip ONE bit of one exponent code (then one mantissa bit) in the encoded
    # tensors. The load verify must refuse, the kernel decode must change exactly W[r, c], and the
    # c12 logits must differ from the unencoded reference exactly in row r.
    expn_cpu = head.expn.cpu().to(torch.int32)
    lo = expn_cpu & 15
    cand = torch.nonzero(((lo % 2) == 0) & (lo < 14)).flatten()
    assert cand.numel() > 0, "data mutant: no regular even exponent code found"
    byte = int(cand[cand.numel() // 2])
    codes = torch.stack((lo, expn_cpu >> 4), dim=1).reshape(-1)   # per-element code; 15 = escape
    # An escaped slot ignores its mant byte (esc_val wins), so the mantissa mutant needs a regular slot.
    mant_slot = int(torch.nonzero(codes != 15).flatten()[1234])
    for mname, tensor_name, index, bit, slot in (
        ("flip_one_code_bit", "expn", byte, 0x01, 2 * byte),
        ("flip_one_mantissa_bit", "mant", mant_slot, 0x04, mant_slot),
    ):
        mut = dict(enc_ok)
        mut[tensor_name] = enc_ok[tensor_name].clone()
        mut[tensor_name][index] = mut[tensor_name][index] ^ bit
        r, c = _wp_index_to_rc(slot, K)
        assert not verify_chunked(mut, wp, N, K), f"data mutant {mname}: load verify ACCEPTED the corrupted encoding"
        dmut = _dump_decoded_bits(cubin, lib, mut, N, K, device)
        dslots = torch.nonzero(dmut != wp.view(torch.int16)).flatten().cpu().tolist()
        assert dslots == [slot], f"data mutant {mname}: raw decode changed slots {dslots[:5]}, expected [{slot}]"
        k0 = c - c % 8
        eye = torch.zeros((8, K), dtype=BF16, device=device)
        eye[torch.arange(8, device=device), k0 + torch.arange(8, device=device)] = 1.0
        y_mut = _nan_filled((8, N), FP32, device)
        c12_fp32(eye, y_mut, enc=mut)
        _sync_outside_capture(device, f"mutant {mname}")
        # Compare with the clean kernel extraction (2b proved it == W, modulo zero sign / HW flush).
        changed = torch.nonzero(y_mut.T.to(BF16).view(torch.int16) != w_dec[:, k0 : k0 + 8].view(torch.int16))
        assert changed.cpu().tolist() == [[r, c - k0]], (
            f"data mutant {mname}: decode changed {changed.cpu().tolist()[:5]}, expected only W[{r}, {c}]")
        x_m = x_all.clone()
        x_m[:, 11] = 0.0  # drop the 1.5e34 weight W[19, 11] so no logit row can absorb the change
        x_m[:, c] = 1.0
        y_m = _nan_filled((8, N), FP32, device)
        y_r = _nan_filled((8, N), FP32, device)
        c12_fp32(x_m, y_m, enc=mut)
        bf16_fp32(x_m, y_r)
        _sync_outside_capture(device, f"mutant {mname} logits")
        rows = sorted(set(torch.nonzero(y_m.view(torch.int32) != y_r.view(torch.int32))[:, 1].cpu().tolist()))
        assert rows == [r], f"data mutant {mname}: logits differ in rows {rows[:5]}, expected [{r}]"
        print(f"MUTANT data {mname}: KILLED (verify refused; raw decode, one-hot and logits changed only at W[{r}, {c}])")
    print("PASS: GPU data mutants (one flipped code bit, one flipped mantissa bit) caught by load verify, "
          "raw kernel decode, one-hot extraction and logits")

    # 3. Engineered argmax tie-breaking & org_vocab_size < N padding tests on GPU.
    w_tie = torch.full((512, 256), -1.0, dtype=BF16, device=device)
    x_pos = torch.ones((4, 256), dtype=BF16, device=device)
    # 3a. Exact cross-tile tie at rows 13 and 419 (+256.0) -> row 13 MUST win.
    w_tie[13].fill_(1.0)
    w_tie[419].fill_(1.0)
    # Put an even larger value (+512.0) in padded row 500 >= org_vocab_size=480 -> MUST be masked out!
    w_tie[500].fill_(2.0)
    head_tie = _FiC12Head.encode_from_weight(w_tie, org_vocab_size=480, cubin_path=cubin_path)
    got_tie = head_tie.launch_argmax(x_pos)
    assert got_tie.cpu().tolist() == [13, 13, 13, 13], f"Expected [13]*4 on cross-tile tie, got {got_tie.tolist()}"

    # 3b. -0.0 vs +0.0 tie-breaking (all other rows negative, row 7 produces -0.0, row 99 produces +0.0 -> row 7 wins!)
    w_zero = torch.full((256, 256), -1.0, dtype=BF16, device=device)
    w_zero[7].zero_()
    w_zero.view(torch.int16)[7, :] = -32768  # -0.0 weights -> -0.0 * +1.0 = -0.0
    w_zero[99].zero_()                        # +0.0 weights -> +0.0
    head_zero = _FiC12Head.encode_from_weight(w_zero, org_vocab_size=256, cubin_path=cubin_path)
    got_zero = head_zero.launch_argmax(x_pos[:2].contiguous())
    assert got_zero.cpu().tolist() == [7, 7], f"Expected row 7 on -0.0 vs +0.0 tie, got {got_zero.tolist()}"

    # 3c. All-negative logits + non-multiple-of-16 N (N=259, K=256)
    w_neg = -torch.rand((259, 256), generator=gen).to(BF16).to(device) - 0.5
    head_neg = _FiC12Head.encode_from_weight(w_neg, org_vocab_size=259, cubin_path=cubin_path)
    y_neg = _nan_filled((3, 259), BF16, device)
    head_neg.launch_bf16(x_pos[:3].contiguous(), y_neg)
    got_neg = head_neg.launch_argmax(x_pos[:3].contiguous())
    ref_neg = torch.argmax(y_neg, dim=-1)
    assert torch.equal(got_neg, ref_neg)
    print("PASS: GPU argmax tie-breaking (-0.0 == +0.0, lowest ID, org_vocab_size mask, non-16 N, all-negative)")

    # 3d. NaN logits are skipped (NaN -> -inf, as greedy_argmax.py and the rejection
    # sampler do; the stock plain Sampler would return the NaN index: documented divergence).
    w_nan = (torch.randn((512, 256), generator=gen) * 0.05).to(BF16).to(device)
    w_nan[37, 5] = float("nan")
    w_nan[300, 9] = float("nan")
    head_nan = _FiC12Head.encode_from_weight(w_nan, org_vocab_size=512, cubin_path=cubin_path)
    x_nan = (torch.randn((5, 256), generator=gen)).to(BF16).to(device)
    y_nan = _nan_filled((5, 512), BF16, device)
    head_nan.launch_bf16(x_nan, y_nan)
    assert bool(torch.isnan(y_nan[:, 37]).all()), "NaN test setup: row 37 logit should be NaN"
    assert bool(torch.isfinite(y_nan[:, 0]).all()), "NaN test setup: row 0 logits unwritten (NaN sentinel left)"
    ref_nan = y_nan.float().masked_fill(torch.isnan(y_nan.float()), float("-inf")).argmax(dim=-1)
    got_nan = head_nan.launch_argmax(x_nan)
    assert torch.equal(got_nan, ref_nan), f"NaN handling: got {got_nan.tolist()} want {ref_nan.tolist()}"
    # All-NaN row of logits for every token -> index 0 (first -inf), like greedy_argmax.
    w_allnan = torch.full((64, 256), float("nan"), dtype=BF16, device=device)
    head_allnan = _FiC12Head.encode_from_weight(w_allnan, org_vocab_size=64, cubin_path=cubin_path)
    assert head_allnan.launch_argmax(x_nan[:2].contiguous()).cpu().tolist() == [0, 0], "NaN all-NaN row"
    print("PASS: GPU NaN logits skipped (NaN -> -inf, all-NaN -> 0)")

    # 3e. Grid-stride path (tiles >= 16 * SMs, grid = 8 * SMs, several tiles per CTA),
    # which the real lm_head uses and the N=4096 case above does not reach.
    sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
    n_big = 16 * (16 * sms + 3) + 9  # non-multiple of 16 tail
    w_big = torch.full((n_big, 256), -1.0, dtype=BF16, device=device)
    head_probe_grid = 8 * sms
    row_a = 5 * 16 + 9                                   # tile 5, second-half row (r1)
    row_b = (5 + head_probe_grid) * 16 + 3                # same CTA, later grid-stride tile
    row_c = n_big - 1                                     # tail tile
    row_d = (head_probe_grid + 1) * 16 + 12               # another CTA's second tile
    w_big[row_a, :128] = 1.0
    w_big[row_b, :128] = 1.0
    w_big[row_c, 128:] = 1.0
    w_big[row_d, 128:] = 1.0
    head_big = _FiC12Head.encode_from_weight(w_big, org_vocab_size=n_big, cubin_path=cubin_path)
    assert head_big.grid_x == head_probe_grid, (head_big.grid_x, head_probe_grid)
    x_sel = torch.zeros((2, 256), dtype=BF16, device=device)
    x_sel[0, :128] = 1.0
    x_sel[1, 128:] = 1.0
    got_big = head_big.launch_argmax(x_sel).cpu().tolist()
    assert got_big == [row_a, row_d], f"grid-stride tie: got {got_big} want {[row_a, row_d]}"
    w_rnd = (torch.randn((n_big, 256), generator=gen) * 0.05).to(BF16).to(device)
    head_rnd = _FiC12Head.encode_from_weight(w_rnd, org_vocab_size=n_big, cubin_path=cubin_path)
    x_rnd = torch.randn((8, 256), generator=gen).to(BF16).to(device)
    y_rnd = _nan_filled((8, n_big), BF16, device)
    head_rnd.launch_bf16(x_rnd, y_rnd)
    for M in range(1, 9):
        got = head_rnd.launch_argmax(x_rnd[:M].contiguous())
        assert torch.equal(got, torch.argmax(y_rnd[:M], dim=-1)), f"grid-stride argmax mismatch M={M}"
        y_m = _nan_filled((M, n_big), BF16, device)
        head_rnd.launch_bf16(x_rnd[:M].contiguous(), y_m)
        _check_bits(f"grid-stride batch invariance M={M}", y_m, y_rnd[:M])
    assert int(head_big.arrivals.item()) == 0 and int(head_rnd.arrivals.item()) == 0, "arrivals not reset"
    print("PASS: GPU grid-stride argmax/bf16 (ties within and across CTAs, tail tile, M=1..8 invariance)")

    # 4. GPU c12_greedy_verify_v2 test across mixed int32/int64 dtypes and all spec/prefill branches.
    t_argmax = torch.tensor([11, 22, 99, 44, 55, 66, 77, 88, 12, 34], dtype=torch.int64, device=device)
    for idx_dt, li_dt in ((torch.int64, torch.int64), (torch.int32, torch.int32), (torch.int64, torch.int32)):
        sampled_gpu, nsamp_gpu, nrej_gpu = head.launch_greedy_verify(
            target_argmax=t_argmax,
            idx_mapping=torch.tensor([0, 1, 2, 3], dtype=idx_dt, device=device),
            cu_num_logits=torch.tensor([0, 4, 7, 8, 10], dtype=torch.int32, device=device),
            logits_indices=torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=li_dt, device=device),
            input_ids=torch.tensor([100, 11, 22, 33, 200, 55, 66, 300, 400, 12], dtype=torch.int32, device=device),
            positions=torch.tensor([10, 11, 12, 13, 20, 21, 22, 3, 5, 6], dtype=torch.int64, device=device),
            prefill_len=torch.tensor([5, 5, 10, 6], dtype=torch.int32, device=device),
            seq_lens=torch.tensor([14, 23, 4, 6], dtype=torch.int32, device=device),
            sampled_cols=4,
        )
        assert nsamp_gpu.cpu().tolist() == [3, 3, 0, 1], f"greedy_verify num_sampled {nsamp_gpu.tolist()}"
        assert nrej_gpu.cpu().tolist() == [1, 0, 0, 1], f"greedy_verify num_rejected {nrej_gpu.tolist()}"
        assert sampled_gpu[0, :3].cpu().tolist() == [11, 22, 99], "greedy_verify sampled row 0"
        assert sampled_gpu[1, :3].cpu().tolist() == [55, 66, 77], "greedy_verify sampled row 1"
        assert sampled_gpu[3, :1].cpu().tolist() == [12], "greedy_verify sampled row 3"
    print("PASS: GPU c12_greedy_verify_v2 parity across plain/chunked-prefill/spec/placeholder & int32/int64")

    # 5. CUDA Graph capture & 20-step mutated-input replay safety (both BF16 and fused argmax).
    for M in (1, 4, 8):
        static_x = torch.zeros((M, K), dtype=BF16, device=device)
        static_y = torch.zeros((M, N), dtype=BF16, device=device)
        static_tok = torch.zeros((M,), dtype=torch.int64, device=device)

        # Warmup before capture
        head.launch_bf16(static_x, static_y)
        head.launch_argmax(static_x, out_tokens=static_tok)
        torch.cuda.synchronize(device)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            head.launch_bf16(static_x, static_y)
            head.launch_argmax(static_x, out_tokens=static_tok)

        for step in range(20):
            new_x = (torch.randn((M, K), generator=gen) * (0.2 + 0.05 * step)).to(BF16).to(device)
            static_x.copy_(new_x)
            g.replay()
            eager_y = _nan_filled((M, N), BF16, device)
            head.launch_bf16(new_x, eager_y)
            eager_tok = head.launch_argmax(new_x)
            _check_bits(f"cudagraph bf16 M={M} step={step}", static_y, eager_y)
            assert torch.equal(static_tok, eager_tok), f"cudagraph argmax M={M} step={step} mismatch"
            assert int(head.arrivals.item()) == 0, "arrivals not reset after graph replay"
    print("PASS: GPU CUDA graph capture & 20-step mutated replay safety (M=1, 4, 8)")

    # 6. End-to-end fi_c12_install_on_runner VRAM freeing, M > 8 chunked c12 fallback, and shared retention.
    class FakeTargetModel(nn.Module):
        def __init__(self, n_rows: int, k_cols: int, tie: bool = False):
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=tie)
            self.embed_tokens = VocabParallelEmbedding(n_rows, k_cols).to(device)
            self.lm_head = ParallelLMHead(n_rows, k_cols).to(device)
            nn.init.normal_(self.embed_tokens.weight, std=0.02)
            if tie:
                self.lm_head.tie_weights(self.embed_tokens)
            else:
                nn.init.normal_(self.lm_head.weight, std=0.02)
            self.logits_processor = SimpleNamespace(
                org_vocab_size=n_rows,
                logits_as_input=False,
                soft_cap=None,
                scale=1.0,
                head_dtype=None,
            )

    # 6a. Unshared 8192 x 2048 (32 MiB BF16 -> ~24 MiB c12): must free BF16 storage and serve M=19 via c12 chunks!
    torch.cuda.synchronize(device)
    m_unshared = FakeTargetModel(8192, 2048, tie=False)
    x_m19 = (torch.randn((19, 2048), generator=gen) * 0.3).to(BF16).to(device)
    # Reference M=19 before freeing BF16 weight:
    ref_head_tmp = _FiC12Head.encode_from_weight(m_unshared.lm_head.weight, cubin_path=cubin_path)
    ref_m19 = torch.cat(
        [
            ref_head_tmp.launch_bf16(x_m19[s : min(s + 8, 19)], _nan_filled((min(s + 8, 19) - s, 8192), BF16, device))
            for s in range(0, 19, 8)
        ],
        dim=0,
    )
    del ref_head_tmp
    torch.cuda.empty_cache()
    alloc_before = torch.cuda.memory_allocated(device)

    runner_unshared = SimpleNamespace(
        model=m_unshared,
        is_pooling_model=False,
        is_last_pp_rank=True,
        max_num_reqs=16,
        speculator=None,
        get_draft_model=lambda: None,
    )
    installed = install_on_runner(runner_unshared)
    assert installed is not None and installed.bf16_freed is True
    assert m_unshared.lm_head.weight.untyped_storage().nbytes() == 0
    assert m_unshared.lm_head.weight.shape == (8192, 2048)
    alloc_after = torch.cuda.memory_allocated(device)
    assert alloc_after < alloc_before, (
        f"Expected VRAM decrease after c12 encode + BF16 free: before={alloc_before} after={alloc_after}"
    )
    got_m19 = m_unshared.lm_head.quant_method.apply(m_unshared.lm_head, x_m19)
    _check_bits("freed-BF16 M=19 chunked c12 fallback", got_m19, ref_m19)

    # 6b. Tied embeddings: must NOT free BF16 storage, and embed_tokens must continue working.
    m_tied = FakeTargetModel(1024, 256, tie=True)
    runner_tied = SimpleNamespace(
        model=m_tied,
        is_pooling_model=False,
        is_last_pp_rank=True,
        max_num_reqs=8,
        speculator=None,
        get_draft_model=lambda: None,
    )
    inst_tied = install_on_runner(runner_tied)
    assert inst_tied is not None and inst_tied.bf16_freed is False
    assert m_tied.lm_head.weight.untyped_storage().nbytes() > 0
    emb_out = F.embedding(torch.tensor([0, 7, 15], device=device), m_tied.embed_tokens.weight)
    assert emb_out.shape == (3, 256) and torch.isfinite(emb_out.float()).all()

    # 6c. Draft model sharing target ParallelLMHead module: decouples target_model.lm_head from draft_model.lm_head!
    m_shared = FakeTargetModel(1024, 256, tie=False)
    orig_shared_head = m_shared.lm_head

    class SharedDraft(nn.Module):
        def __init__(self, h):
            super().__init__()
            self.lm_head = h

    d_shared = SharedDraft(orig_shared_head)
    runner_shared = SimpleNamespace(
        model=m_shared,
        is_pooling_model=False,
        is_last_pp_rank=True,
        max_num_reqs=8,
        speculator=SimpleNamespace(model=d_shared),
        get_draft_model=lambda: d_shared,
    )
    inst_shared = install_on_runner(runner_shared)
    assert inst_shared is not None and inst_shared.bf16_freed is False
    assert d_shared.lm_head is orig_shared_head
    assert m_shared.lm_head is not d_shared.lm_head
    assert type(d_shared.lm_head.quant_method).__name__ == "UnquantizedEmbeddingMethod"
    assert type(m_shared.lm_head.quant_method).__name__ == "_FiC12QuantMethod"
    print("PASS: GPU runner install, VRAM reduction on unshared head, M>8 chunked c12, and tied/draft sharing safety")


def _run_full_shape(cubin_path: str, bench: bool) -> None:
    with _scoped_c12_env(cubin_path):
        _run_full_shape_body(cubin_path, bench)


def _run_full_shape_body(cubin_path: str, bench: bool) -> None:
    """Production shape (248320 x 2048): load-time checks at full size, bitwise c12 vs
    unencoded gemv_mma2, argmax vs torch.argmax, M=1..8 invariance, and a timing table."""
    device = torch.device("cuda:0")
    ns = _load_runtime_namespace(
        {"FI_C12_HEAD": "1", "FI_C12_CUBIN": cubin_path, "FI_C12_ARGMAX": "1"}
    )
    _FiC12Head = ns["_FiC12Head"]
    lib = ns["_fi_c12_get_libcuda"]()
    N, K = 248320, 2048
    g = torch.Generator(device=device).manual_seed(4)
    w = (torch.randn((N, K), generator=g, device=device) * 0.02).to(BF16)
    x = (torch.randn((8, K), generator=g, device=device)).to(BF16)
    head = _FiC12Head.encode_from_weight(w, org_vocab_size=N, cubin_path=cubin_path)
    cubin = head.cubin
    fn_ref = cubin._resolve(lib, "gemv_mma2")
    wp = _nan_filled((N * K,), BF16, device)
    c_void_p, c_int = ctypes.c_void_p, ctypes.c_int
    stream_ptr = torch.cuda.current_stream(device).cuda_stream
    cubin.launch(cubin.fn_permute, 4096, 1, 256, stream_ptr,
                 [c_void_p(w.data_ptr()), c_void_p(wp.data_ptr()), c_int(N), c_int(K)])
    _sync_outside_capture(device, "full permute")
    assert not bool(torch.isnan(wp).any()), "full permute left unwritten slots"
    print(f"full shape: e0={head.e0} escapes={head.n_esc} c12_MiB={head.c12_bytes / 2**20:.2f} grid={head.grid_x}")
    single_rows = []
    for m in range(8):
        y1 = _nan_filled((1, N), BF16, device)
        head.launch_bf16(x[m : m + 1].contiguous(), y1)
        single_rows.append(y1[0].clone())
    diff_frac = []
    for M in range(1, 9):
        xm = x[:M].contiguous()
        y_ref = _nan_filled((M, N), FP32, device)
        cubin.launch(fn_ref, head.grid_x, 1, 256, stream_ptr,
                     [c_void_p(wp.data_ptr()), c_void_p(xm.data_ptr()), c_void_p(y_ref.data_ptr()),
                      c_int(N), c_int(K), c_int(M)])
        y_bf = _nan_filled((M, N), BF16, device)
        head.launch_bf16(xm, y_bf)
        _sync_outside_capture(device, f"full launches M={M}")
        assert not bool(torch.isnan(y_ref).any()), f"full gemv_mma2 reference left unwritten logits at M={M}"
        _check_bits(f"full c12_bf16 vs gemv_mma2(BF16 W).to(bf16) M={M}", y_bf, y_ref.to(BF16))
        got = head.launch_argmax(xm)
        assert torch.equal(got, torch.argmax(y_bf, dim=-1)), f"full argmax mismatch M={M}"
        for m in range(M):
            _check_bits(f"full batch invariance M={M} row={m}", y_bf[m], single_rows[m])
        y_cub = F.linear(xm, w)
        ref64, mag64 = _fp64_ref_and_bound(xm, w)
        _sync_outside_capture(device, f"full cuBLAS/FP64 M={M}")
        _check_fp32_bound(f"full c12_bf16 vs FP64 M={M}", y_bf, ref64, mag64, K)
        _check_fp32_bound(f"full cuBLAS vs FP64 M={M}", y_cub, ref64, mag64, K)
        assert _cos64(y_bf, y_cub) > 0.999999, f"full cuBLAS cosine (FP64) too low at M={M}"
        diff_frac.append(float((y_cub.view(torch.int16) != y_bf.view(torch.int16)).float().mean()))
        del ref64, mag64
    assert int(head.arrivals.item()) == 0, "arrivals not reset"
    print("PASS: full-shape c12 bitwise vs unencoded gemv_mma2, argmax == torch.argmax, M=1..8 invariant")
    enc_full = {k: getattr(head, k) for k in ("mant", "expn", "esc_off", "esc_idx", "esc_val")} | {"e0": head.e0}
    _check_dump_bitwise("full c12_decode_dump vs permute(W)",
                        _dump_decoded_bits(cubin, lib, enc_full, N, K, device), wp)
    print(f"PASS: full-shape raw c12-decoded BF16 bits == original W bit for bit ({N}x{K})")
    w_dec = _extract_weights_via_kernel(
        lambda xx, yy: _launch_c12_fp32(cubin, enc_full, xx, yy, N, K, head.grid_x, stream_ptr), N, K, device)
    w_ref = _extract_weights_via_kernel(
        lambda xx, yy: _launch_gemv_mma2(cubin, fn_ref, wp, xx, yy, N, K, head.grid_x, stream_ptr), N, K, device)
    n_zero, n_flushed = _check_weights_bitwise("full c12 lm_head", w_dec, w_ref, w)
    del w_ref
    print(f"PASS: full-shape one-hot extraction parity c12 == unencoded gemv_mma2 bitwise, == W up to zero "
          f"sign ({n_zero}) / identically flushed subnormals ({n_flushed})")
    _cublas_same_input_info("full ", x, w_dec, w, device)
    del w_dec
    print("INFO: fraction of BF16 logits differing from cuBLAS F.linear per M=1..8 (expected > 0; "
          "exactness is c12-vs-c12): " + ", ".join(f"{d:.4f}" for d in diff_frac))
    del wp
    if not bench:
        return

    def timed(fn, iters=200):
        for _ in range(20):
            fn()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize(device)
        return start.elapsed_time(end) * 1000.0 / iters

    print("BENCH us/call (eager back-to-back, 760 MB c12 / 970 MB BF16 > L2):")
    print("  M  cublas_linear  c12_bf16  c12_argmax  c12_bf16+argmax")
    for M in (1, 2, 4, 5, 8):
        xm = x[:M].contiguous()
        yb = torch.empty((M, N), dtype=BF16, device=device)
        tok = torch.empty((M,), dtype=torch.int64, device=device)
        t_cub = timed(lambda: F.linear(xm, w))
        t_bf = timed(lambda: head.launch_bf16(xm, yb))
        t_am = timed(lambda: head.launch_argmax(xm, out_tokens=tok))
        t_both = timed(lambda: (head.launch_bf16(xm, yb), torch.argmax(yb, dim=-1)))
        print(f"  {M}  {t_cub:12.1f}  {t_bf:8.1f}  {t_am:10.1f}  {t_both:15.1f}")


_KERNEL_MUTANTS = [
    # (name, old, new, expected substrings: the run must fail on one of these named checks)
    ("tie_order_highest_id",
     [("static_cast<uint64_t>(0xffffffffu - static_cast<uint32_t>(row));",
       "static_cast<uint64_t>(static_cast<uint32_t>(row));"),
      ("out_tokens[warp] = static_cast<int64_t>(0xffffffffu - static_cast<uint32_t>(best & 0xffffffffull));",
       "out_tokens[warp] = static_cast<int64_t>(static_cast<uint32_t>(best & 0xffffffffull));")],
     ["cross-tile tie", "grid-stride tie", "tie"]),
    ("argmax_wrong_row_r1",
     [("            const int r1 = r0 + 8;\n", "            const int r1 = r0 + 9;\n")],
     ["argmax mismatch", "tie", "NaN handling"]),
    ("nan_not_masked",
     [("    if ((u & 0x7fffffffu) > 0x7f800000u) u = 0xff800000u;\n", "")],
     ["NaN"]),
    ("lossy_decode_mantissa",
     [("| (m & 0x007f007fu) |", "| (m & 0x007e007eu) |")],
     ["c12_fp32 vs gemv_mma2"]),
    ("bf16_store_truncates",
     [("        y[(size_t)token * N + row] = __float2bfloat16_rn(d.x);\n",
       "        y[(size_t)token * N + row] = __float2bfloat16_rz(d.x);\n")],
     ["c12_bf16 vs c12_fp32.to(bf16)"]),
    ("counter_not_reset",
     [("        arrived.store(0u, cuda::memory_order_release);\n", "")],
     ["arrivals not reset", "argmax mismatch", "batch_invariance argmax"]),
    ("verify_wrong_draft_row",
     [("c12_load_int(logits_indices, start_idx + i + 1, mask, 2)",
       "c12_load_int(logits_indices, start_idx + i, mask, 2)")],
     ["greedy_verify"]),
    ("verify_no_placeholder",
     [("        if ((pos_next - (i + 1)) < p_len) draft_tok = -1;\n", "")],
     ["greedy_verify"]),
]


def _run_kernel_mutants() -> int:
    """Build each mutated fi_kernels_v2.cu, run the GPU suite on it in a subprocess,
    and require a failure on the mutant's named check. Returns the number of surviving mutants."""
    cu_src = ROOT / "engine" / "kernels" / "fi_kernels_v2.cu"
    if not cu_src.is_file():
        cu_src = Path("/content/fi/engine/kernels/fi_kernels_v2.cu")
    nvcc = "/usr/local/cuda/bin/nvcc" if os.path.isfile("/usr/local/cuda/bin/nvcc") else shutil.which("nvcc")
    if nvcc is None or not cu_src.is_file():
        raise FileNotFoundError(f"--mutants needs nvcc and fi_kernels_v2.cu (nvcc={nvcc}, src={cu_src})")
    major, minor = torch.cuda.get_device_capability(0)
    arch = (["-gencode", "arch=compute_120a,code=sm_120a"] if (major, minor) == (12, 0)
            else [f"-arch=sm_{major}{minor}"])
    text = cu_src.read_text(encoding="utf-8")
    survivors = 0
    with tempfile.TemporaryDirectory(prefix="fi-c12-mut-") as td:
        for name, edits, expected in _KERNEL_MUTANTS:
            mutated = text
            for old, new in edits:
                assert mutated.count(old) == 1, f"mutant {name}: anchor count {mutated.count(old)}"
                mutated = mutated.replace(old, new, 1)
            src = Path(td) / f"{name}.cu"
            src.write_text(mutated, encoding="utf-8")
            cub = Path(td) / f"{name}.cubin"
            cp = subprocess.run([nvcc, "-O3", "-cubin", *arch, "-o", str(cub), str(src)],
                                capture_output=True, text=True)
            if cp.returncode != 0:
                print(f"MUTANT {name}: compile failed (counts as not run)\n{cp.stderr[-800:]}")
                survivors += 1
                continue
            run = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--gpu-only", "--no-full",
                                  "--cubin", str(cub)], capture_output=True, text=True, timeout=900)
            out = run.stdout + run.stderr
            # Match the named check only in the failing traceback, not in earlier PASS lines
            # (which mention "tie", "NaN", ...), so an unrelated crash cannot count as a kill.
            fail = out[out.rfind("Traceback"):] if "Traceback" in run.stderr else ""
            killed = run.returncode != 0 and any(e in fail for e in expected)
            tail = out.strip().splitlines()[-1] if out.strip() else ""
            print(f"MUTANT {name}: {'KILLED' if killed else 'SURVIVED'} (rc={run.returncode}) {tail[:200]}")
            survivors += 0 if killed else 1
    return survivors


def test_gpu_suite() -> None:
    if not torch.cuda.is_available():
        try:
            import pytest

            pytest.skip("CUDA not available; skipping GPU c12 lm_head tests")
        except ImportError:
            print("SKIP: CUDA not available; skipping GPU c12 lm_head tests")
            return
    cubin_path, tmpdir = _resolve_or_compile_cubin(None)
    try:
        _run_gpu_suite(cubin_path)
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()


@torch.inference_mode()
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cubin", default=None, help="Path to compiled fi_kernels_v2 cubin")
    parser.add_argument("--gpu-only", action="store_true", help="Skip CPU tests")
    parser.add_argument("--no-full", action="store_true",
                        help="Skip the production-shape (248320 x 2048) parity + bench section")
    parser.add_argument("--no-bench", action="store_true", help="Skip the timing table")
    parser.add_argument("--mutants", action="store_true",
                        help="Also build/run kernel mutants (needs nvcc); fails if any survives")
    args = parser.parse_args(argv)

    # NumPy-only emulation of encode + kernel decode (exhaustive 65536 BF16 patterns, edge values,
    # one-bit mutants). Runs in every mode (< 1 s); ship vm/test_c12_numpy_roundtrip.py next to this file.
    rt_path = VM_DIR / "test_c12_numpy_roundtrip.py"
    if rt_path.is_file():
        rt_spec = importlib.util.spec_from_file_location("_fi_c12_numpy_roundtrip", rt_path)
        assert rt_spec is not None and rt_spec.loader is not None
        rt_mod = importlib.util.module_from_spec(rt_spec)
        rt_spec.loader.exec_module(rt_mod)
        assert rt_mod.main() == 0
        print("PASS: NumPy c12 encode/kernel-decode emulation (bit-exact round trip + mutants)")
    else:
        print(f"SKIP: {rt_path.name} not shipped; NumPy c12 emulation not run")
    test_gpu_env_scoping_cpu()
    print("PASS: GPU-suite env scoping (installer enabled + suite cubin inside scope, restored after)")

    if not args.gpu_only:
        test_patch_mechanics_and_idempotency()
        print("PASS: patch mechanics, idempotency, missing-anchor rollback, and mixed-marker refusal")
        test_all_patches_compose_in_sorted_order()
        print("PASS: sorted composition of vm/patch_vllm_*.py + py_compile")
        test_c12_encoder_parity_and_corruption_refusal()
        print("PASS: c12 chunked encoder/verifier parity vs engine/tests/c12.py and corruption refusal")
        test_weight_sharing_and_memory_policy_cpu()
        print("PASS: weight-sharing / tied-embedding / drafter-shortlist memory policy")
        test_pure_greedy_dispatch_truth_table_cpu()
        print("PASS: pure-greedy dispatch truth table across all Sampler/RejectionSampler guards")
        test_cpu_argmax_key_and_greedy_verify_reference()
        print("PASS: CPU 64-bit argmax key (-0.0==+0.0, lowest-ID tie) & greedy verify reference")
        test_verify_reference_matches_stock_emulation_cpu()
        print("PASS: c12 greedy verify reference == independent stock vLLM emulation (3000 random batches)")
        test_cpu_mutants()
        print("PASS: CPU mutants caught (lossy encode x2, permutation swap, tie order, verify wrong row)")

    if not torch.cuda.is_available():
        if args.gpu_only or args.mutants:
            print("FAIL: --gpu-only/--mutants requested but CUDA is not available")
            return 2
        print("SKIP: CUDA not available; skipping GPU c12 lm_head kernel tests")
        return 0

    cubin_path, tmpdir = _resolve_or_compile_cubin(args.cubin)
    try:
        _run_gpu_suite(cubin_path)
        if not args.no_full:
            _run_full_shape(cubin_path, bench=not args.no_bench)
        print("ALL FI_C12_HEAD=1 TESTS PASSED")
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()
    if args.mutants:
        survivors = _run_kernel_mutants()
        if survivors:
            print(f"FAIL: {survivors} kernel mutant(s) survived")
            return 1
        print(f"PASS: all {len(_KERNEL_MUTANTS)} kernel mutants killed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
