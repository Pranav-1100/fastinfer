#!/usr/bin/env python3
"""Install the FI_C12_HEAD=1 lossless 12-bit (c12) target lm_head patch for vLLM (32f238dfd).

Anchors on:
  - vllm/model_executor/layers/vocab_parallel_embedding.py
  - vllm/v1/worker/gpu/model_runner.py

Runtime env vars:
  FI_C12_HEAD=1        Enable lossless c12 encoding + custom CUDA kernel on the
                       TARGET model's BF16 lm_head for 1 <= num_tokens <= 8
                       (and chunked c12 fallback for num_tokens > 8 if the BF16
                       weight storage was freed). Completely inert when unset/0.
  FI_C12_CUBIN=<path>  Path to compiled fi_kernels_v2 cubin (sm_120a / sm_80,
                       compiled with nvcc -O3 -cubin without --use_fast_math).
                       Falls back to FI_MOE_CUBIN or standard engine/kernels paths;
                       missing cubin raises loudly at load.
  FI_C12_ARGMAX=1      Default "1" when FI_C12_HEAD=1. Fuses BF16-rounded greedy
                       argmax (lowest-token-ID tie-breaking, -0.0 == +0.0) into
                       the c12 GEMM and runs 1-warp greedy verification without
                       materializing [M, V] logits on pure-greedy steps. Set "0"
                       to force full BF16 logit output on all steps.
  FI_C12_KEEP_BF16=1   Keep the BF16 lm_head even when unshared, so M > 8 steps use the
                       stock GEMM (use for multi-user runs).
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile


MARKER = "# fastinfer: FI_C12_HEAD (32f238dfd)"
VOCAB_REL = "model_executor/layers/vocab_parallel_embedding.py"
RUNNER_REL = "v1/worker/gpu/model_runner.py"


FI_C12_RUNTIME = '''

# fastinfer: FI_C12_HEAD (32f238dfd)
import copy as _fi_c12_copy
import ctypes as _fi_c12_ctypes
import os as _fi_c12_os
from pathlib import Path as _FiC12Path
import numpy as _fi_c12_np

try:
    from vllm.logger import init_logger as _fi_c12_init_logger
    _fi_c12_logger = _fi_c12_init_logger(__name__)
except Exception:
    import logging as _fi_c12_logging
    _fi_c12_logger = _fi_c12_logging.getLogger(__name__)

_FI_C12_CUBIN_ENV = "FI_C12_CUBIN"
_FI_C12_MAX_M = 8
_FI_C12_ENCODE_TILE_CHUNK = 1024
_fi_c12_libcuda = None
_fi_c12_cubin_cache: dict[tuple[str, int], "_FiC12Cubin"] = {}


def fi_c12_enabled() -> bool:
    return _fi_c12_os.environ.get("FI_C12_HEAD", "").strip() == "1"


def fi_c12_argmax_enabled() -> bool:
    raw = _fi_c12_os.environ.get("FI_C12_ARGMAX", "1").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _fi_c12_get_libcuda():
    global _fi_c12_libcuda
    if _fi_c12_libcuda is None:
        lib = _fi_c12_ctypes.CDLL("libcuda.so.1")
        c_void_p = _fi_c12_ctypes.c_void_p
        c_uint = _fi_c12_ctypes.c_uint
        c_int = _fi_c12_ctypes.c_int
        c_char_p = _fi_c12_ctypes.c_char_p
        lib.cuModuleLoad.argtypes = [_fi_c12_ctypes.POINTER(c_void_p), c_char_p]
        lib.cuModuleLoad.restype = c_int
        lib.cuModuleGetFunction.argtypes = [
            _fi_c12_ctypes.POINTER(c_void_p),
            c_void_p,
            c_char_p,
        ]
        lib.cuModuleGetFunction.restype = c_int
        lib.cuLaunchKernel.argtypes = [
            c_void_p,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_void_p,
            _fi_c12_ctypes.POINTER(c_void_p),
            _fi_c12_ctypes.POINTER(c_void_p),
        ]
        lib.cuLaunchKernel.restype = c_int
        _fi_c12_libcuda = lib
    return _fi_c12_libcuda


def _fi_c12_resolve_cubin_path(device: torch.device) -> str:
    explicit = _fi_c12_os.environ.get(_FI_C12_CUBIN_ENV, "").strip()
    if explicit:
        if not _fi_c12_os.path.isfile(explicit):
            raise FileNotFoundError(
                f"FI_C12_HEAD=1 cubin not found ({_FI_C12_CUBIN_ENV}={explicit!r})"
            )
        return explicit
    moe_cubin = _fi_c12_os.environ.get("FI_MOE_CUBIN", "").strip()
    if moe_cubin:
        if not _fi_c12_os.path.isfile(moe_cubin):
            raise FileNotFoundError(
                f"FI_C12_HEAD=1 fallback FI_MOE_CUBIN not found: {moe_cubin!r}"
            )
        return moe_cubin
    major, minor = torch.cuda.get_device_capability(device)
    arch_tags = []
    if (major, minor) == (12, 0):
        arch_tags.extend(["sm120a", "sm120"])
    else:
        arch_tags.append(f"sm{major}{minor}")
    search_dirs = [
        "/tmp",
        "/content/fi/engine/kernels",
        str(_FiC12Path.cwd() / "engine" / "kernels"),
    ]
    candidates = []
    for d in search_dirs:
        for tag in arch_tags:
            candidates.append(_fi_c12_os.path.join(d, f"fi_kernels_v2_{tag}.cubin"))
        candidates.append(_fi_c12_os.path.join(d, "fi_kernels_v2.cubin"))
    for cand in candidates:
        if _fi_c12_os.path.isfile(cand):
            return cand
    raise FileNotFoundError(
        f"FI_C12_HEAD=1 cubin not found; set {_FI_C12_CUBIN_ENV} (searched {candidates})"
    )


class _FiC12Cubin:
    __slots__ = (
        "path",
        "mod",
        "fn_permute",
        "fn_c12_fp32",
        "fn_c12_bf16",
        "fn_c12_argmax",
        "fn_greedy_verify",
        "_launch",
    )

    def __init__(self, path: str, device: torch.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FI_C12_HEAD=1 cannot load cubin or resolve CUfunction "
                "during CUDA graph capture"
            )
        if not path or not _fi_c12_os.path.isfile(path):
            raise FileNotFoundError(
                f"FI_C12_HEAD=1 cubin not found (set {_FI_C12_CUBIN_ENV}): {path!r}"
            )
        lib = _fi_c12_get_libcuda()
        with torch.cuda.device(device):
            torch.cuda.init()
            torch.empty(1, dtype=torch.int8, device=device)
            mod = _fi_c12_ctypes.c_void_p()
            rc = lib.cuModuleLoad(_fi_c12_ctypes.byref(mod), path.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cuModuleLoad({path}) failed with CUresult {rc}")
            self.path = path
            self.mod = mod
            self._launch = lib.cuLaunchKernel
            # Eagerly resolve all required CUfunctions at load before any CUDA graph capture.
            self.fn_permute = self._resolve(lib, "permute_mma_v2")
            self.fn_c12_fp32 = self._resolve(lib, "gemv_mma2_c12")
            self.fn_c12_bf16 = self._resolve(lib, "gemv_mma2_c12_bf16")
            self.fn_c12_argmax = self._resolve(lib, "gemv_mma2_c12_argmax")
            self.fn_greedy_verify = self._resolve(lib, "c12_greedy_verify_v2")

    def _resolve(self, lib, name: str):
        fn = _fi_c12_ctypes.c_void_p()
        rc = lib.cuModuleGetFunction(
            _fi_c12_ctypes.byref(fn), self.mod, name.encode("utf-8")
        )
        if rc != 0:
            raise RuntimeError(
                f"cuModuleGetFunction({name}) in {self.path} failed with CUresult {rc}"
            )
        return fn

    def launch(self, fn, gx: int, gy: int, bx: int, stream_ptr: int, holders: list) -> None:
        c_void_p = _fi_c12_ctypes.c_void_p
        cast = _fi_c12_ctypes.cast
        byref = _fi_c12_ctypes.byref
        arr = (c_void_p * len(holders))(*(cast(byref(h), c_void_p) for h in holders))
        rc = self._launch(
            fn, gx, gy, 1, bx, 1, 1, 0, c_void_p(stream_ptr), arr, None
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel failed with CUresult {rc}")


def _fi_c12_get_cubin(device: torch.device, path: str | None = None) -> _FiC12Cubin:
    resolved = path if path is not None else _fi_c12_resolve_cubin_path(device)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (_fi_c12_os.path.abspath(resolved), int(dev_idx))
    cubin = _fi_c12_cubin_cache.get(key)
    if cubin is None:
        cubin = _FiC12Cubin(key[0], torch.device("cuda", dev_idx))
        _fi_c12_cubin_cache[key] = cubin
    return cubin


def fi_c12_choose_e0_chunked(
    wp: torch.Tensor, tile_w: int, tile_chunk: int = _FI_C12_ENCODE_TILE_CHUNK
) -> int:
    flat = wp.reshape(-1).view(torch.int16)
    total = flat.numel()
    step = max(tile_w, tile_chunk * tile_w)
    hist = torch.zeros(256, dtype=torch.int64, device=wp.device)
    for s in range(0, total, step):
        e = (flat[s : min(s + step, total)].to(torch.int32) >> 7) & 0xFF
        hist += torch.bincount(e, minlength=256)
    csum = torch.zeros(257, dtype=torch.int64, device=wp.device)
    csum[1:] = torch.cumsum(hist, dim=0)
    win = csum[15:257] - csum[0:242]
    return int(torch.argmax(win).item())


def fi_c12_encode_chunked(
    wp: torch.Tensor, N_padded: int, K: int, tile_chunk: int = _FI_C12_ENCODE_TILE_CHUNK
) -> dict[str, object]:
    """Chunked GPU/CPU c12 encoder producing bit-identical outputs to engine/tests/c12.py."""
    if N_padded <= 0 or N_padded % 16 != 0 or K <= 0 or K % 16 != 0:
        raise ValueError(f"c12 encode requires N_padded, K multiples of 16; got ({N_padded}, {K})")
    total = N_padded * K
    if wp.numel() != total:
        raise ValueError(f"c12 encode expected {total} elements, got {wp.numel()}")
    if total % 2 != 0:
        raise ValueError(f"c12 encode requires even element count, got {total}")
    tiles = N_padded // 16
    tile_w = 16 * K
    e0 = fi_c12_choose_e0_chunked(wp, tile_w, tile_chunk=tile_chunk)

    flat_i16 = wp.reshape(-1).view(torch.int16)
    mant = torch.empty(total, dtype=torch.uint8, device=wp.device)
    expn = torch.empty(total // 2, dtype=torch.uint8, device=wp.device)
    esc_off = torch.zeros(tiles + 1, dtype=torch.int32, device=wp.device)
    esc_idx_parts: list[torch.Tensor] = []
    esc_val_parts: list[torch.Tensor] = []
    running_esc = 0

    for t0 in range(0, tiles, tile_chunk):
        t1 = min(t0 + tile_chunk, tiles)
        n_t = t1 - t0
        i0 = t0 * tile_w
        i1 = t1 * tile_w
        w = flat_i16[i0:i1].to(torch.int32) & 0xFFFF
        s = (w >> 15) & 1
        e = (w >> 7) & 0xFF
        m = w & 0x7F
        off = e - e0
        esc = (off < 0) | (off > 14)
        code = torch.where(esc, torch.full_like(off, 15), off)
        mant[i0:i1] = ((s << 7) | m).to(torch.uint8)
        expn[i0 // 2 : i1 // 2] = (code[0::2] | (code[1::2] << 4)).to(torch.uint8)
        gidx = torch.nonzero(esc).flatten()
        counts = torch.bincount(gidx // tile_w, minlength=n_t)
        esc_off[t0 + 1 : t1 + 1] = (running_esc + torch.cumsum(counts, dim=0)).to(torch.int32)
        running_esc += int(gidx.numel())
        if gidx.numel() > 0:
            esc_idx_parts.append((gidx % tile_w).to(torch.int32))
            esc_val_parts.append(w[gidx].to(torch.int16))

    if esc_idx_parts:
        esc_idx = torch.cat(esc_idx_parts, dim=0).contiguous()
        esc_val = torch.cat(esc_val_parts, dim=0).contiguous()
    else:
        esc_idx = torch.empty(0, dtype=torch.int32, device=wp.device)
        esc_val = torch.empty(0, dtype=torch.int16, device=wp.device)

    total_bytes = (
        mant.numel()
        + expn.numel()
        + esc_off.numel() * 4
        + esc_idx.numel() * 6
    )
    return {
        "mant": mant,
        "expn": expn,
        "esc_off": esc_off,
        "esc_idx": esc_idx,
        "esc_val": esc_val,
        "e0": e0,
        "n_esc": running_esc,
        "bytes": int(total_bytes),
    }


def fi_c12_verify_chunked(
    enc: dict[str, object],
    wp: torch.Tensor,
    N_padded: int,
    K: int,
    tile_chunk: int = _FI_C12_ENCODE_TILE_CHUNK,
) -> bool:
    """Exact bit-for-bit decode verification against permuted BF16 weights wp."""
    try:
        mant = enc["mant"]
        expn = enc["expn"]
        esc_off = enc["esc_off"]
        esc_idx = enc["esc_idx"]
        esc_val = enc["esc_val"]
        e0 = int(enc["e0"])
        if not (
            isinstance(mant, torch.Tensor)
            and isinstance(expn, torch.Tensor)
            and isinstance(esc_off, torch.Tensor)
            and isinstance(esc_idx, torch.Tensor)
            and isinstance(esc_val, torch.Tensor)
        ):
            return False
        total = N_padded * K
        tiles = N_padded // 16
        tile_w = 16 * K
        if (
            N_padded <= 0
            or N_padded % 16 != 0
            or K <= 0
            or K % 16 != 0
            or wp.numel() != total
            or mant.numel() != total
            or expn.numel() * 2 != total
            or esc_off.numel() != tiles + 1
            or esc_idx.numel() != esc_val.numel()
            or not (0 <= e0 <= 241)
        ):
            return False
        off64 = esc_off.to(torch.int64)
        if int(off64[0].item()) != 0 or int(off64[-1].item()) != esc_idx.numel():
            return False
        if bool((off64[1:] < off64[:-1]).any().item()):
            return False

        flat_u16 = wp.reshape(-1).view(torch.int16)
        for t0 in range(0, tiles, tile_chunk):
            t1 = min(t0 + tile_chunk, tiles)
            i0 = t0 * tile_w
            i1 = t1 * tile_w
            m_c = mant[i0:i1].to(torch.int32)
            e_b = expn[i0 // 2 : i1 // 2].to(torch.int32)
            code = torch.stack((e_b & 15, e_b >> 4), dim=1).reshape(-1)
            v = ((m_c & 0x80) << 8) | ((e0 + code) << 7) | (m_c & 0x7F)

            e0_off = int(off64[t0].item())
            e1_off = int(off64[t1].item())
            if int((code == 15).sum().item()) != (e1_off - e0_off):
                return False
            if e1_off > e0_off:
                sub_off = off64[t0 : t1 + 1] - e0_off
                counts = sub_off[1:] - sub_off[:-1]
                local_idx = esc_idx[e0_off:e1_off].to(torch.int64)
                if bool(((local_idx < 0) | (local_idx >= tile_w)).any().item()):
                    return False
                tile_ids = torch.repeat_interleave(
                    torch.arange(t1 - t0, device=v.device, dtype=torch.int64), counts
                )
                gidx = tile_ids * tile_w + local_idx
                if gidx.numel() > 1 and not bool((gidx[1:] > gidx[:-1]).all().item()):
                    return False
                # Every escaped slot in mant/expn must also carry escape nibble 15.
                if not bool((code[gidx] == 15).all().item()):
                    return False
                v[gidx] = esc_val[e0_off:e1_off].to(torch.int32) & 0xFFFF

            w = flat_u16[i0:i1].to(torch.int32) & 0xFFFF
            if not bool(torch.equal(v, w)):
                return False
        return True
    except Exception:
        return False


def fi_c12_check_permutation_chunked(
    w: torch.Tensor, wp: torch.Tensor, N: int, K: int, tile_chunk: int = _FI_C12_ENCODE_TILE_CHUNK
) -> bool:
    """wp == permute_mma_v2(w) bit for bit, recomputed with torch.

    fi_c12_verify_chunked proves decode(enc) == wp; this closes the loop to the
    ORIGINAL weight bits (decode(enc) == permute(W)), so a bad permute launch or a
    stale/aliased wp buffer is refused at load instead of serving wrong logits.
    Fragment (tile R, kblock j, lane g*4+t) holds rows R*16+{g, g+8}, cols j*16+{2t, 2t+1, 2t+8, 2t+9}
    in the order (c0, c0+1, r1 c0, r1 c0+1, c1, c1+1, r1 c1, r1 c1+1); padded rows are +0.0.
    """
    try:
        KB = K // 16
        tiles = (N + 15) // 16
        if K % 16 != 0 or wp.numel() != tiles * 16 * K or tuple(w.shape) != (N, K):
            return False
        w16 = w.view(torch.int16)
        wp16 = wp.reshape(-1).view(torch.int16)
        for t0 in range(0, tiles, tile_chunk):
            t1 = min(t0 + tile_chunk, tiles)
            r0, r1 = t0 * 16, min(t1 * 16, N)
            blk = w16[r0:r1]
            if r1 - r0 < (t1 - t0) * 16:
                blk = torch.cat(
                    (blk, blk.new_zeros(((t1 - t0) * 16 - (r1 - r0), K))), dim=0
                )
            ref = (
                blk.reshape(t1 - t0, 2, 8, KB, 2, 4, 2)
                .permute(0, 3, 2, 5, 4, 1, 6)
                .reshape(-1)
            )
            if not bool(torch.equal(ref, wp16[t0 * 16 * K : t1 * 16 * K])):
                return False
        return True
    except Exception:
        return False


def _fi_c12_is_pure_greedy_params(sp) -> bool:
    if sp is None:
        return False
    return bool(
        sp.temperature == 0.0
        and sp.presence_penalty == 0.0
        and sp.frequency_penalty == 0.0
        and sp.repetition_penalty == 1.0
        and sp.min_tokens == 0
        and sp.logprobs is None
        and not getattr(sp, "logprob_token_ids", None)
        and not sp.logit_bias
        and sp.allowed_token_ids is None
        and not sp.bad_words
        and not getattr(sp, "_bad_words_token_ids", None)
        and sp.structured_outputs is None
        and getattr(sp, "trace_decode_token_ids", None) is None
        # a thinking budget forces the end-of-thinking token in the
        # stock sampler (ThinkingBudgetState.apply); the fused argmax would skip it.
        and getattr(sp, "thinking_token_budget", None) is None
        and not sp.extra_args
    )


def _fi_c12_find_target_head_owner(model: torch.nn.Module) -> torch.nn.Module | None:
    if isinstance(getattr(model, "lm_head", None), ParallelLMHead):
        return model
    lang = getattr(model, "language_model", None)
    if lang is not None and isinstance(getattr(lang, "lm_head", None), ParallelLMHead):
        return lang
    matches = []
    for name, sub in model.named_modules():
        if name.endswith("lm_head") and isinstance(sub, ParallelLMHead):
            parent_path = name.rsplit(".", 1)[0] if "." in name else ""
            owner = model.get_submodule(parent_path) if parent_path else model
            matches.append(owner)
    return matches[0] if len(matches) == 1 else None


def _fi_c12_scan_object_for_storage(
    obj: object,
    target_device: torch.device,
    target_storage_ptr: int,
    orig_lm_head: torch.nn.Module,
    prefix: str,
    seen: set[int],
    depth: int = 0,
) -> str | None:
    if obj is None or depth > 5:
        return None
    oid = id(obj)
    if oid in seen:
        return None
    seen.add(oid)

    if obj is orig_lm_head:
        return f"{prefix}(module_alias)"
    if isinstance(obj, torch.Tensor):
        if obj.device == target_device and obj.numel() > 0:
            try:
                if obj.untyped_storage().data_ptr() == target_storage_ptr:
                    return prefix
            except Exception:
                return f"{prefix}(storage_check_error)"
        return None
    if isinstance(obj, torch.nn.Module):
        for pname, param in obj.named_parameters(recurse=False):
            if param is not None:
                hit = _fi_c12_scan_object_for_storage(
                    param, target_device, target_storage_ptr, orig_lm_head, f"{prefix}.{pname}", seen, depth + 1
                )
                if hit is not None:
                    return hit
        for bname, buf in obj.named_buffers(recurse=False):
            if buf is not None:
                hit = _fi_c12_scan_object_for_storage(
                    buf, target_device, target_storage_ptr, orig_lm_head, f"{prefix}.{bname}", seen, depth + 1
                )
                if hit is not None:
                    return hit
        for k, v in obj.__dict__.items():
            if k in ("_parameters", "_buffers", "_modules") or k.startswith("_backward"):
                continue
            hit = _fi_c12_scan_object_for_storage(
                v, target_device, target_storage_ptr, orig_lm_head, f"{prefix}.{k}", seen, depth + 1
            )
            if hit is not None:
                return hit
        for cname, child in obj._modules.items():
            if child is not None:
                hit = _fi_c12_scan_object_for_storage(
                    child, target_device, target_storage_ptr, orig_lm_head, f"{prefix}.{cname}", seen, depth + 1
                )
                if hit is not None:
                    return hit
        return None
    if isinstance(obj, dict):
        for k, v in obj.items():
            hit = _fi_c12_scan_object_for_storage(
                v, target_device, target_storage_ptr, orig_lm_head, f"{prefix}[{k!r}]", seen, depth + 1
            )
            if hit is not None:
                return hit
        return None
    if isinstance(obj, (list, tuple, set)):
        for idx, v in enumerate(obj):
            hit = _fi_c12_scan_object_for_storage(
                v, target_device, target_storage_ptr, orig_lm_head, f"{prefix}[{idx}]", seen, depth + 1
            )
            if hit is not None:
                return hit
        return None
    if hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            hit = _fi_c12_scan_object_for_storage(
                v, target_device, target_storage_ptr, orig_lm_head, f"{prefix}.{k}", seen, depth + 1
            )
            if hit is not None:
                return hit
    return None


def fi_c12_find_weight_sharing_reason(
    target_model: torch.nn.Module,
    orig_lm_head: torch.nn.Module,
    draft_model: torch.nn.Module | None = None,
    speculator: object | None = None,
    owner: torch.nn.Module | None = None,
) -> tuple[bool, bool, str]:
    """Return (can_free_bf16, draft_aliases_head_module, reason).

    Checks:
      1. model/owner/text_config tie_word_embeddings if present
      2. every other parameter / buffer / tensor attribute on target_model
      3. draft_model and speculator (including module aliasing and shortlist _tracked_tensors)
    """
    weight = getattr(orig_lm_head, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.numel() == 0:
        return False, False, "invalid_weight"
    target_device = weight.device
    storage_ptr = weight.untyped_storage().data_ptr()
    if storage_ptr == 0:
        return False, False, "null_storage"

    draft_aliases_module = False
    if draft_model is not None:
        for dname, dmod in draft_model.named_modules():
            if dmod is orig_lm_head:
                draft_aliases_module = True
                return False, True, f"shared_module:draft.{dname or 'root'}"
        # The object scan below stops at depth 5, which misses
        # parameters of deeply nested drafter modules. Check every drafter
        # parameter / buffer storage without a depth limit first.
        if isinstance(draft_model, torch.nn.Module):
            for qual, t in list(draft_model.named_parameters(remove_duplicate=False)) + list(
                draft_model.named_buffers(remove_duplicate=False)
            ):
                if (
                    isinstance(t, torch.Tensor)
                    and t.device == target_device
                    and t.numel() > 0
                    and t.untyped_storage().data_ptr() == storage_ptr
                ):
                    return False, False, f"shared_draft_param:{qual}"

    for cfg_holder in (target_model, owner):
        if cfg_holder is None:
            continue
        cfg = getattr(cfg_holder, "config", None)
        if bool(getattr(cfg, "tie_word_embeddings", False)):
            return False, draft_aliases_module, "config.tie_word_embeddings"
        tcfg = getattr(cfg, "text_config", None)
        if bool(getattr(tcfg, "tie_word_embeddings", False)):
            return False, draft_aliases_module, "config.text_config.tie_word_embeddings"

    for mname, mod in target_model.named_modules():
        for pname, param in mod.named_parameters(recurse=False):
            if param is None:
                continue
            if mod is orig_lm_head and pname == "weight":
                continue
            if param.device == target_device and param.numel() > 0:
                if param.untyped_storage().data_ptr() == storage_ptr:
                    qual = f"{mname}.{pname}" if mname else pname
                    return False, draft_aliases_module, f"shared_target_param:{qual}"
        for bname, buf in mod.named_buffers(recurse=False):
            if buf is None:
                continue
            if buf.device == target_device and buf.numel() > 0:
                if buf.untyped_storage().data_ptr() == storage_ptr:
                    qual = f"{mname}.{bname}" if mname else bname
                    return False, draft_aliases_module, f"shared_target_buffer:{qual}"

    seen: set[int] = set()
    if draft_model is not None:
        hit = _fi_c12_scan_object_for_storage(
            draft_model, target_device, storage_ptr, orig_lm_head, "draft_model", seen
        )
        if hit is not None:
            is_mod_alias = "(module_alias)" in hit
            return False, (draft_aliases_module or is_mod_alias), f"shared_draft:{hit}"
    if speculator is not None:
        hit = _fi_c12_scan_object_for_storage(
            speculator, target_device, storage_ptr, orig_lm_head, "speculator", seen
        )
        if hit is not None:
            is_mod_alias = "(module_alias)" in hit
            return False, (draft_aliases_module or is_mod_alias), f"shared_speculator:{hit}"

    return True, False, "unshared"


class _FiC12QuantMethod(QuantizeMethodBase):
    """Target-only lossless c12 quant_method replacing BF16 lm_head GEMM for M <= 8."""

    supports_pre_processed_weights = True

    def __init__(self, head: "_FiC12Head", orig_method: QuantizeMethodBase):
        super().__init__()
        self.fi_c12_head = head
        self.orig_method = orig_method

    def create_weights(self, *args, **kwargs):
        return self.orig_method.create_weights(*args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        return None

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        if self.fi_c12_head.bf16_freed:
            raise RuntimeError(
                "FI_C12_HEAD freed target lm_head BF16 storage, so embedding() cannot read weight"
            )
        return self.orig_method.embedding(layer, input_)

    def tie_weights(self, layer: torch.nn.Module, embed_tokens: VocabParallelEmbedding):
        return self.orig_method.tie_weights(layer, embed_tokens)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.fi_c12_head.apply(layer, x, bias, self.orig_method)


class _FiC12Head:
    """Owns encoded c12 tensors, cubin handles, scratch buffers, and greedy fast-path state."""

    def __init__(
        self,
        *,
        cubin: _FiC12Cubin,
        device: torch.device,
        N: int,
        N_padded: int,
        K: int,
        org_vocab_size: int,
        tp_size: int,
        has_bias: bool,
        enc: dict[str, object],
        grid_x: int,
        argmax_enabled: bool,
        max_num_reqs: int = 256,
    ):
        self.cubin = cubin
        self.device = device
        self.N = int(N)
        self.N_padded = int(N_padded)
        self.K = int(K)
        self.org_vocab_size = int(org_vocab_size)
        self.vocab_limit = min(self.N, self.org_vocab_size)
        self.tp_size = int(tp_size)
        self.has_bias = bool(has_bias)
        self.mant: torch.Tensor = enc["mant"]  # type: ignore[assignment]
        self.expn: torch.Tensor = enc["expn"]  # type: ignore[assignment]
        self.esc_off: torch.Tensor = enc["esc_off"]  # type: ignore[assignment]
        self.esc_idx: torch.Tensor = enc["esc_idx"]  # type: ignore[assignment]
        self.esc_val: torch.Tensor = enc["esc_val"]  # type: ignore[assignment]
        self.e0 = int(enc["e0"])
        self.n_esc = int(enc["n_esc"])
        self.c12_bytes = int(enc["bytes"])
        self.grid_x = int(grid_x)
        self.argmax_enabled = bool(argmax_enabled)
        self.bf16_freed = False
        self.keep_reason = "not_checked"
        self.net_memory_delta_bytes = int(self.c12_bytes)

        # Fixed-address internal reduction workspace for gemv_mma2_c12_argmax (reset in-kernel).
        self.cta_keys = torch.zeros(
            self.grid_x * _FI_C12_MAX_M, dtype=torch.int64, device=device
        )
        self.arrivals = torch.zeros(1, dtype=torch.int32, device=device)
        # Lightweight [8, 1] sentinel returned through LogitsProcessor when argmax is fused.
        self._sentinel_logits = torch.zeros(
            (_FI_C12_MAX_M, 1), dtype=torch.bfloat16, device=device
        )
        # Immutable single-request plain-decode counts.
        self.ones_1 = torch.ones((1,), dtype=torch.int32, device=device)
        self.zeros_1 = torch.zeros((1,), dtype=torch.int32, device=device)

        self.req_pure_greedy = _fi_c12_np.zeros(max(1, int(max_num_reqs)), dtype=_fi_c12_np.bool_)
        self._sampler_bound = False
        self._armed_for_next_apply = False
        self._pending_argmax: torch.Tensor | None = None
        self._logged_modes: set[str] = set()

    @classmethod
    def encode_from_weight(
        cls,
        weight: torch.Tensor,
        *,
        org_vocab_size: int | None = None,
        tp_size: int = 1,
        has_bias: bool = False,
        cubin_path: str | None = None,
        argmax_enabled: bool | None = None,
        max_num_reqs: int = 256,
    ) -> "_FiC12Head":
        if not isinstance(weight, torch.Tensor) or not weight.is_cuda:
            raise RuntimeError("FI_C12_HEAD=1 requires a CUDA BF16 lm_head weight tensor")
        if weight.dtype != torch.bfloat16 or weight.ndim != 2:
            raise RuntimeError(
                f"FI_C12_HEAD=1 requires 2D torch.bfloat16 lm_head weight, "
                f"got dtype={weight.dtype} shape={tuple(weight.shape)}"
            )
        N, K = int(weight.shape[0]), int(weight.shape[1])
        if N <= 0 or K <= 0 or K % 16 != 0:
            raise RuntimeError(
                f"FI_C12_HEAD=1 requires N > 0 and K multiple of 16, got ({N}, {K})"
            )
        device = weight.device
        cubin = _fi_c12_get_cubin(device, cubin_path)
        tiles = (N + 15) // 16
        N_padded = tiles * 16
        w_contig = weight if weight.is_contiguous() else weight.contiguous()
        wp = torch.empty(N_padded * K, dtype=torch.bfloat16, device=device)

        c_void_p = _fi_c12_ctypes.c_void_p
        c_int = _fi_c12_ctypes.c_int
        total_items = tiles * (K // 16) * 32
        perm_grid = min((total_items + 255) // 256, 4096)
        with torch.cuda.device(device):
            stream_ptr = torch.cuda.current_stream(device).cuda_stream
            cubin.launch(
                cubin.fn_permute,
                perm_grid,
                1,
                256,
                stream_ptr,
                [c_void_p(w_contig.data_ptr()), c_void_p(wp.data_ptr()), c_int(N), c_int(K)],
            )
        if not fi_c12_check_permutation_chunked(w_contig, wp, N, K):
            del wp, w_contig
            raise RuntimeError(
                f"FI_C12_HEAD=1 REFUSED: permute_mma_v2 output != torch permutation of the "
                f"original weight for shape=({N}, {K})"
            )
        del w_contig

        enc = fi_c12_encode_chunked(wp, N_padded, K)
        if not fi_c12_verify_chunked(enc, wp, N_padded, K):
            del wp, enc
            raise RuntimeError(
                f"FI_C12_HEAD=1 REFUSED: lossless c12 decode verification failed for shape=({N}, {K})"
            )
        del wp

        sms = int(torch.cuda.get_device_properties(device).multi_processor_count)
        grid_x = 8 * sms if tiles >= 16 * sms else max(1, tiles)
        eff_org_vocab = int(org_vocab_size) if org_vocab_size is not None else N
        use_argmax = fi_c12_argmax_enabled() if argmax_enabled is None else bool(argmax_enabled)
        return cls(
            cubin=cubin,
            device=device,
            N=N,
            N_padded=N_padded,
            K=K,
            org_vocab_size=eff_org_vocab,
            tp_size=tp_size,
            has_bias=has_bias,
            enc=enc,
            grid_x=grid_x,
            argmax_enabled=use_argmax,
            max_num_reqs=max_num_reqs,
        )

    def bind_sampler(self, runner) -> None:
        sampler = getattr(runner, "sampler", None)
        if sampler is None or self._sampler_bound:
            return
        max_reqs = max(int(getattr(runner, "max_num_reqs", 256)), len(self.req_pure_greedy))
        if max_reqs > len(self.req_pure_greedy):
            self.req_pure_greedy = _fi_c12_np.zeros(max_reqs, dtype=_fi_c12_np.bool_)
        orig_add_request = sampler.add_request

        def _wrapped_add_request(req_idx: int, sampling_params, *args, **kwargs):
            res = orig_add_request(req_idx, sampling_params, *args, **kwargs)
            if 0 <= req_idx < len(self.req_pure_greedy):
                self.req_pure_greedy[req_idx] = _fi_c12_is_pure_greedy_params(sampling_params)
            return res

        sampler.add_request = _wrapped_add_request
        self._sampler_bound = True

    def on_remove_request(self, req_idx: int | None) -> None:
        if req_idx is not None and 0 <= req_idx < len(self.req_pure_greedy):
            self.req_pure_greedy[req_idx] = False

    def has_pending_argmax(self) -> bool:
        return self._pending_argmax is not None

    def pop_pending_argmax(self) -> torch.Tensor | None:
        out, self._pending_argmax = self._pending_argmax, None
        return out

    def disarm(self) -> None:
        self._armed_for_next_apply = False
        self._pending_argmax = None

    def launch_bf16(self, x2d: torch.Tensor, out2d: torch.Tensor) -> torch.Tensor:
        M = int(x2d.shape[0])
        if not (1 <= M <= _FI_C12_MAX_M):
            raise ValueError(f"launch_bf16 requires 1 <= M <= 8, got M={M}")
        c_void_p = _fi_c12_ctypes.c_void_p
        c_int = _fi_c12_ctypes.c_int
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self.cubin.launch(
            self.cubin.fn_c12_bf16,
            self.grid_x,
            1,
            256,
            stream_ptr,
            [
                c_void_p(self.mant.data_ptr()),
                c_void_p(self.expn.data_ptr()),
                c_void_p(self.esc_off.data_ptr()),
                c_void_p(self.esc_idx.data_ptr()),
                c_void_p(self.esc_val.data_ptr()),
                c_int(self.e0),
                c_void_p(x2d.data_ptr()),
                c_void_p(out2d.data_ptr()),
                c_int(self.N),
                c_int(self.K),
                c_int(M),
            ],
        )
        return out2d

    def launch_argmax(
        self, x2d: torch.Tensor, out_tokens: torch.Tensor | None = None, vocab_limit: int | None = None
    ) -> torch.Tensor:
        M = int(x2d.shape[0])
        if not (1 <= M <= _FI_C12_MAX_M):
            raise ValueError(f"launch_argmax requires 1 <= M <= 8, got M={M}")
        vlim = self.vocab_limit if vocab_limit is None else min(self.N, int(vocab_limit))
        if vlim <= 0:
            raise ValueError(f"launch_argmax requires vocab_limit > 0, got {vlim}")
        if out_tokens is None:
            out_tokens = torch.empty((M,), dtype=torch.int64, device=self.device)
        c_void_p = _fi_c12_ctypes.c_void_p
        c_int = _fi_c12_ctypes.c_int
        active_tiles = (vlim + 15) // 16
        gx = min(self.grid_x, max(1, active_tiles))
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self.cubin.launch(
            self.cubin.fn_c12_argmax,
            gx,
            1,
            256,
            stream_ptr,
            [
                c_void_p(self.mant.data_ptr()),
                c_void_p(self.expn.data_ptr()),
                c_void_p(self.esc_off.data_ptr()),
                c_void_p(self.esc_idx.data_ptr()),
                c_void_p(self.esc_val.data_ptr()),
                c_int(self.e0),
                c_void_p(x2d.data_ptr()),
                c_void_p(self.cta_keys.data_ptr()),
                c_void_p(self.arrivals.data_ptr()),
                c_void_p(out_tokens.data_ptr()),
                c_int(self.N),
                c_int(self.K),
                c_int(M),
                c_int(vlim),
            ],
        )
        return out_tokens

    def launch_greedy_verify(
        self,
        *,
        target_argmax: torch.Tensor,
        idx_mapping: torch.Tensor,
        cu_num_logits: torch.Tensor,
        logits_indices: torch.Tensor,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        prefill_len: torch.Tensor,
        seq_lens: torch.Tensor,
        sampled_cols: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_reqs = int(idx_mapping.shape[0])
        if not (1 <= num_reqs <= 32):
            raise ValueError(f"c12_greedy_verify_v2 supports 1 <= num_reqs <= 32, got {num_reqs}")
        tensors = [
            idx_mapping,
            cu_num_logits,
            logits_indices,
            input_ids,
            positions,
            prefill_len,
            seq_lens,
        ]
        i64_mask = 0
        contig = []
        for bit, t in enumerate(tensors):
            esz = t.element_size()
            if esz not in (4, 8):
                raise ValueError(f"Expected int32/int64 tensor at arg {bit}, got dtype={t.dtype}")
            if esz == 8:
                i64_mask |= 1 << bit
            contig.append(t if t.is_contiguous() else t.contiguous())

        cols = max(1, int(sampled_cols))
        sampled = torch.empty((num_reqs, cols), dtype=torch.int64, device=self.device)
        num_sampled = torch.empty((num_reqs,), dtype=torch.int32, device=self.device)
        num_rejected = torch.empty((num_reqs,), dtype=torch.int32, device=self.device)
        t_argmax = target_argmax if target_argmax.is_contiguous() else target_argmax.contiguous()

        c_void_p = _fi_c12_ctypes.c_void_p
        c_int = _fi_c12_ctypes.c_int
        stream_ptr = torch.cuda.current_stream(self.device).cuda_stream
        self.cubin.launch(
            self.cubin.fn_greedy_verify,
            1,
            1,
            32,
            stream_ptr,
            [
                c_void_p(t_argmax.data_ptr()),
                c_void_p(contig[0].data_ptr()),
                c_void_p(contig[1].data_ptr()),
                c_void_p(contig[2].data_ptr()),
                c_void_p(contig[3].data_ptr()),
                c_void_p(contig[4].data_ptr()),
                c_void_p(contig[5].data_ptr()),
                c_void_p(contig[6].data_ptr()),
                c_void_p(sampled.data_ptr()),
                c_void_p(num_sampled.data_ptr()),
                c_void_p(num_rejected.data_ptr()),
                c_int(num_reqs),
                c_int(cols),
                c_int(i64_mask),
            ],
        )
        return sampled, num_sampled, num_rejected

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None,
        orig_method: QuantizeMethodBase,
    ) -> torch.Tensor:
        armed, self._armed_for_next_apply = self._armed_for_next_apply, False
        orig_shape = x.shape
        if x.ndim < 2 or int(orig_shape[-1]) != self.K or not x.is_cuda or x.dtype != torch.bfloat16:
            if self.bf16_freed:
                raise RuntimeError(
                    f"FI_C12_HEAD cannot fall back after freeing BF16 weight: "
                    f"x.shape={tuple(orig_shape)} dtype={x.dtype} device={x.device}"
                )
            return orig_method.apply(layer, x, bias)

        x2d = x.reshape(-1, self.K)
        M = int(x2d.shape[0])
        if M == 0:
            return x.new_empty((*orig_shape[:-1], self.N))

        if armed and 1 <= M <= _FI_C12_MAX_M and bias is None and not self.has_bias:
            x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
            self._pending_argmax = self.launch_argmax(x_c)
            if "argmax" not in self._logged_modes:
                self._logged_modes.add("argmax")
                _fi_c12_logger.info("FI_C12_HEAD first_dispatch mode=argmax M=%d", M)
            return self._sentinel_logits[:M]

        if 1 <= M <= _FI_C12_MAX_M:
            x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
            out2d = torch.empty((M, self.N), dtype=torch.bfloat16, device=self.device)
            self.launch_bf16(x_c, out2d)
            if bias is not None:
                out2d = out2d + bias
            if "bf16" not in self._logged_modes:
                self._logged_modes.add("bf16")
                _fi_c12_logger.info("FI_C12_HEAD first_dispatch mode=bf16 M=%d", M)
            return out2d.reshape(*orig_shape[:-1], self.N)

        # M > 8: use stock BF16 GEMM when BF16 weight was retained; otherwise chunk in 8-row lossless c12 slices.
        if not self.bf16_freed:
            return orig_method.apply(layer, x, bias)

        x_c = x2d if x2d.is_contiguous() else x2d.contiguous()
        out2d = torch.empty((M, self.N), dtype=torch.bfloat16, device=self.device)
        for s in range(0, M, _FI_C12_MAX_M):
            e = min(s + _FI_C12_MAX_M, M)
            self.launch_bf16(x_c[s:e], out2d[s:e])
        if bias is not None:
            out2d = out2d + bias
        return out2d.reshape(*orig_shape[:-1], self.N)


def fi_c12_install_on_runner(runner) -> _FiC12Head | None:
    if not fi_c12_enabled():
        return None
    if getattr(runner, "is_pooling_model", False) or not getattr(runner, "is_last_pp_rank", True):
        return None
    target_model = getattr(runner, "model", None)
    if target_model is None:
        raise RuntimeError("FI_C12_HEAD=1 called before runner.model was loaded")
    owner = _fi_c12_find_target_head_owner(target_model)
    if owner is None:
        raise RuntimeError(
            f"FI_C12_HEAD=1 could not locate target ParallelLMHead on {type(target_model).__name__}"
        )
    orig_lm_head = owner.lm_head
    qm = getattr(orig_lm_head, "quant_method", None)
    allowed_qm = (
        "UnquantizedEmbeddingMethod",
        "UnquantizedLinearMethod",
        "Qwen4ExpLowLatencyEmbeddingMethod",
    )
    if qm is None or type(qm).__name__ not in allowed_qm:
        raise RuntimeError(
            f"FI_C12_HEAD=1 requires unquantized BF16 target lm_head, got quant_method={type(qm).__name__}"
        )
    weight = getattr(orig_lm_head, "weight", None)
    has_bias = getattr(orig_lm_head, "bias", None) is not None
    tp_size = int(getattr(orig_lm_head, "tp_size", 1))
    logits_proc = getattr(owner, "logits_processor", None)
    org_vocab_size = int(
        getattr(
            logits_proc,
            "org_vocab_size",
            getattr(orig_lm_head, "org_vocab_size", weight.shape[0]),
        )
    )

    bf16_bytes = int(weight.numel() * weight.element_size())
    head = _FiC12Head.encode_from_weight(
        weight,
        org_vocab_size=org_vocab_size,
        tp_size=tp_size,
        has_bias=has_bias,
        max_num_reqs=int(getattr(runner, "max_num_reqs", 256)),
    )

    draft_model = runner.get_draft_model() if hasattr(runner, "get_draft_model") else None
    speculator = getattr(runner, "speculator", None)
    can_free, draft_aliases_module, reason = fi_c12_find_weight_sharing_reason(
        target_model, orig_lm_head, draft_model=draft_model, speculator=speculator, owner=owner
    )
    # LogitsProcessor._apply_head reads lm_head.weight directly when
    # head_dtype differs from the hidden dtype, bypassing quant_method.apply.
    head_dtype = getattr(logits_proc, "head_dtype", None)
    if can_free and head_dtype not in (None, torch.bfloat16):
        can_free, reason = False, f"head_dtype={head_dtype}"
    # FI_C12_KEEP_BF16=1 keeps the BF16 weight so M > 8 steps (multi-user
    # decode, prefill sampling) run the stock GEMM instead of ceil(M/8) c12 launches.
    if can_free and _fi_c12_os.environ.get("FI_C12_KEEP_BF16", "0").strip() == "1":
        can_free, reason = False, "FI_C12_KEEP_BF16=1"
    head.keep_reason = reason

    if draft_aliases_module:
        # Decouple target_model's ParallelLMHead shell from draft_model's shared module so
        # ONLY the target lm_head runs c12 while draft_model keeps its stock quant_method.
        target_head = _fi_c12_copy.copy(orig_lm_head)
        target_head._modules = dict(orig_lm_head._modules)
        target_head._parameters = dict(orig_lm_head._parameters)
        target_head._buffers = dict(orig_lm_head._buffers)
        target_head.quant_method = _FiC12QuantMethod(head, qm)
        target_head._fi_c12_head = head
        owner.lm_head = target_head
    else:
        orig_lm_head.quant_method = _FiC12QuantMethod(head, qm)
        orig_lm_head._fi_c12_head = head

    if can_free:
        weight.untyped_storage().resize_(0)
        head.bf16_freed = True
        head.net_memory_delta_bytes = int(head.c12_bytes - bf16_bytes)
    else:
        head.net_memory_delta_bytes = int(head.c12_bytes)
    # release encode temporaries (~1 GB permuted copy + chunk scratch) in
    # both cases, before vLLM profiles free memory for the KV cache.
    torch.cuda.empty_cache()

    bf16_mib = bf16_bytes / (1024.0 * 1024.0)
    c12_mib = head.c12_bytes / (1024.0 * 1024.0)
    net_mib = (head.c12_bytes - bf16_bytes) / (1024.0 * 1024.0) if head.bf16_freed else c12_mib
    esc_pct = 100.0 * head.n_esc / float(head.N_padded * head.K)
    _fi_c12_logger.info(
        "FI_C12_HEAD=1 ready: shape=(%d, %d) org_vocab=%d e0=%d escapes=%d (%.4f%%) "
        "bf16_mib=%.2f c12_mib=%.2f net_mib=%+.2f bf16_freed=%s reason=%s "
        "argmax_fused=%s cubin=%s grid=(%d, 1)",
        head.N,
        head.K,
        head.org_vocab_size,
        head.e0,
        head.n_esc,
        esc_pct,
        bf16_mib,
        c12_mib,
        net_mib,
        head.bf16_freed,
        head.keep_reason,
        head.argmax_enabled,
        head.cubin.path,
        head.grid_x,
    )
    return head


def fi_c12_prepare_sample(
    head: _FiC12Head,
    runner,
    input_batch,
    grammar_output,
    sample_hidden_states: torch.Tensor,
) -> bool:
    head.disarm()
    if not head.argmax_enabled or not head._sampler_bound:
        return False
    if head.tp_size != 1 or head.has_bias or head.vocab_limit <= 0:
        return False
    if (
        not isinstance(sample_hidden_states, torch.Tensor)
        or not sample_hidden_states.is_cuda
        or sample_hidden_states.dtype != torch.bfloat16
        or sample_hidden_states.ndim != 2
        or int(sample_hidden_states.shape[1]) != head.K
    ):
        return False
    M = int(sample_hidden_states.shape[0])
    num_reqs = int(input_batch.num_reqs)
    if not (1 <= num_reqs <= _FI_C12_MAX_M and 1 <= M <= _FI_C12_MAX_M):
        return False
    if getattr(runner, "batch_sharder", None) is not None:
        return False
    if getattr(runner, "masked_token_ids", None) is not None:
        return False
    if grammar_output is not None or bool(getattr(input_batch, "has_structured_output_reqs", False)):
        return False

    vllm_cfg = getattr(runner, "vllm_config", None)
    if vllm_cfg is not None and getattr(vllm_cfg, "watermark_config", None) is not None:
        return False
    model_cfg = getattr(runner, "model_config", None)
    if model_cfg is not None and getattr(model_cfg, "logits_processors", None):
        return False

    owner = _fi_c12_find_target_head_owner(runner.model)
    logits_proc = getattr(owner, "logits_processor", None) if owner is not None else None
    if logits_proc is None:
        return False
    if (
        bool(getattr(logits_proc, "logits_as_input", False))
        or getattr(logits_proc, "soft_cap", None) is not None
        or float(getattr(logits_proc, "scale", 1.0)) != 1.0
        or getattr(logits_proc, "head_dtype", None) not in (None, torch.bfloat16)
    ):
        return False

    sampler = getattr(runner, "sampler", None)
    if sampler is None or type(sampler).__name__ != "Sampler":
        return False
    if (
        bool(getattr(sampler, "compute_nans", False))
        or bool(getattr(sampler, "return_sampling_mask", False))
        or getattr(sampler, "trace_replay_state", None) is not None
    ):
        return False

    idx_np = input_batch.idx_mapping_np
    if idx_np.shape[0] != num_reqs:
        return False
    if bool(_fi_c12_np.any(idx_np < 0)) or bool(_fi_c12_np.any(idx_np >= len(head.req_pure_greedy))):
        return False
    if not bool(_fi_c12_np.all(head.req_pure_greedy[idx_np])):
        return False

    try:
        if sampler.get_logprobs_dims(idx_np) is not None:
            return False
        temps = sampler.sampling_states.temperature.np[idx_np]
        if not bool(_fi_c12_np.all(temps == 0)):
            return False
        # The sampler's own per-request flags are authoritative: they
        # cover logit bias, penalties, bad words, the thinking budget and custom
        # logits processors (Sampler.add_request). Any of them -> stock logits path.
        if bool(_fi_c12_np.any(sampler.needs_logits_processing[idx_np])):
            return False
        if bool(_fi_c12_np.any(sampler.may_mask_logits[idx_np])):
            return False
        # One logit per request on the plain path, and at most
        # num_speculative_steps + 1 on the rejection path (c12_greedy_verify_v2 writes
        # sampled[req, :req_num_logits] into that many columns). Check on the host
        # before arming: once armed, no [M, V] logits exist to fall back to.
        cu_np = input_batch.cu_num_logits_np
        if int(cu_np.shape[0]) != num_reqs + 1 or int(cu_np[-1]) != M or int(cu_np[0]) != 0:
            return False
        per_req = _fi_c12_np.diff(cu_np)
        is_plain = int(input_batch.num_draft_tokens) == 0 or getattr(
            runner, "rejection_sampler", None
        ) is None
        max_cols = (
            1 if is_plain else int(runner.rejection_sampler.num_speculative_steps) + 1
        )
        if bool(_fi_c12_np.any(per_req < 1)) or int(per_req.max()) > max_cols:
            return False
    except Exception:
        return False

    if int(input_batch.num_draft_tokens) > 0 and getattr(runner, "rejection_sampler", None) is not None:
        rs = runner.rejection_sampler
        if (
            type(rs).__name__ != "RejectionSampler"
            or getattr(rs, "sampler", None) is not sampler
            or getattr(rs, "watermark_key", None) is not None
            or getattr(rs, "synthetic_conditional_rates", None) is not None
            or int(getattr(rs, "fly_window_size", 0)) != 0
            or bool(getattr(rs, "enable_adaptive_verification", False))
        ):
            return False

    head._armed_for_next_apply = True
    return True


def fi_c12_finish_sample(head: _FiC12Head, runner, input_batch):
    head._armed_for_next_apply = False
    target_argmax = head.pop_pending_argmax()
    if target_argmax is None:
        return None
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    num_reqs = int(input_batch.num_reqs)
    is_plain = int(input_batch.num_draft_tokens) == 0 or getattr(runner, "rejection_sampler", None) is None
    if (
        is_plain
        and num_reqs == 1
        and int(target_argmax.shape[0]) == 1
        and not bool(input_batch.has_prefill)
        and int(input_batch.idx_mapping_np[0]) >= 0
    ):
        return SamplerOutput(
            sampled_token_ids=target_argmax.view(1, 1),
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=head.ones_1,
            num_rejected=head.zeros_1,
            sampling_mask_tensors=None,
        )

    sampled_cols = (
        1
        if is_plain
        else int(runner.rejection_sampler.num_speculative_steps) + 1
    )
    sampled, num_sampled, num_rejected = head.launch_greedy_verify(
        target_argmax=target_argmax,
        idx_mapping=input_batch.idx_mapping,
        cu_num_logits=input_batch.cu_num_logits,
        logits_indices=input_batch.logits_indices,
        input_ids=input_batch.input_ids,
        positions=input_batch.positions,
        prefill_len=runner.req_states.prefill_len.gpu,
        seq_lens=input_batch.seq_lens,
        sampled_cols=sampled_cols,
    )
    return SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
'''


EDITS = {
    VOCAB_REL: (
        (
            "install FI_C12_HEAD lossless encoder, cubin loader, and target lm_head dispatch",
            '    def forward(self, input_):\n'
            '        del input_\n'
            '        raise RuntimeError("LMHead\'s weights should be used in the sampler.")\n',
            '    def forward(self, input_):\n'
            '        del input_\n'
            '        raise RuntimeError("LMHead\'s weights should be used in the sampler.")\n'
            + FI_C12_RUNTIME,
        ),
    ),
    RUNNER_REL: (
        (
            "import FI_C12_HEAD runner hooks",
            "from vllm.model_executor.layers.quantization.online.lm_head import (\n"
            "    refresh_quantized_lm_heads,\n"
            ")\n",
            f"{MARKER}\n"
            "from vllm.model_executor.layers.quantization.online.lm_head import (\n"
            "    refresh_quantized_lm_heads,\n"
            ")\n"
            "from vllm.model_executor.layers.vocab_parallel_embedding import (\n"
            "    fi_c12_finish_sample,\n"
            "    fi_c12_install_on_runner,\n"
            "    fi_c12_prepare_sample,\n"
            ")\n",
        ),
        (
            "initialize runner _fi_c12_head slot",
            "        self.sampler: Sampler | None = None\n"
            "        self.rejection_sampler: RejectionSampler | None = None\n",
            "        self.sampler: Sampler | None = None\n"
            "        self.rejection_sampler: RejectionSampler | None = None\n"
            "        self._fi_c12_head: Any = None\n",
        ),
        (
            "encode target lm_head to lossless c12 after target and speculator weight loading",
            "        self.model_memory_usage = m.consumed_memory\n",
            "        self._fi_c12_head = fi_c12_install_on_runner(self)\n"
            "        self.model_memory_usage = m.consumed_memory + (\n"
            "            self._fi_c12_head.net_memory_delta_bytes\n"
            "            if self._fi_c12_head is not None\n"
            "            else 0\n"
            "        )\n",
        ),
        (
            "bind sampler request tracking after sampler initialization",
            "        if self.is_pooling_model and self.is_last_pp_rank:\n"
            "            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)\n",
            "        if self._fi_c12_head is not None:\n"
            "            self._fi_c12_head.bind_sampler(self)\n"
            "        if self.is_pooling_model and self.is_last_pp_rank:\n"
            "            self.pooling_runner = PoolingRunner(self.model, self.vllm_config)\n",
        ),
        (
            "reset per-slot pure-greedy state when removing a request",
            "        self.lora_state.remove_request(req_id)\n"
            "        return True\n",
            "        self.lora_state.remove_request(req_id)\n"
            "        if self._fi_c12_head is not None:\n"
            "            self._fi_c12_head.on_remove_request(req_idx)\n"
            "        return True\n",
        ),
        (
            "initialize fi_c12_armed flag on GPUModelRunner.sample entry",
            "        shard_metadata = None\n"
            "        global_input_batch = input_batch\n",
            "        shard_metadata = None\n"
            "        fi_c12_armed = False\n"
            "        global_input_batch = input_batch\n",
        ),
        (
            "arm fused c12 greedy argmax before compute_sample_logits without touching fi_lm_head anchor",
            "            logits = logits[:, : self.vocab_size]\n"
            "        else:\n"
            "            sample_hidden_states = hidden_states[input_batch.logits_indices]\n",
            "            logits = logits[:, : self.vocab_size]\n"
            "        else:\n"
            "            sample_hidden_states = hidden_states[input_batch.logits_indices]\n"
            "            if self._fi_c12_head is not None:\n"
            "                fi_c12_armed = fi_c12_prepare_sample(\n"
            "                    self._fi_c12_head,\n"
            "                    self,\n"
            "                    input_batch,\n"
            "                    grammar_output,\n"
            "                    sample_hidden_states,\n"
            "                )\n",
        ),
        (
            "complete fused c12 greedy verification when armed",
            "        sampler_output: SamplerOutput | None\n"
            "        if input_batch.num_reqs == 0:\n",
            "        sampler_output: SamplerOutput | None = None\n"
            "        if fi_c12_armed and self._fi_c12_head is not None:\n"
            "            sampler_output = fi_c12_finish_sample(\n"
            "                self._fi_c12_head, self, input_batch\n"
            "            )\n"
            "        if sampler_output is not None:\n"
            "            pass\n"
            "        elif input_batch.num_reqs == 0:\n",
        ),
    ),
}


def require_anchor(path: Path | str, source: str, description: str, anchor: str) -> None:
    matches = source.count(anchor)
    if matches != 1:
        raise ValueError(
            f"{path}: anchor for '{description}' matched {matches} times (expected 1)"
        )


def patch_source(path: Path | str, source: str, edits: tuple[tuple[str, str, str], ...]) -> str:
    marked = MARKER in source
    if marked:
        require_anchor(path, source, "patch marker", MARKER)
    for description, before, after in edits:
        if marked and source.count(after) == 0:
            # A marker with a missing installed block means the file was patched
            # by a different revision of this script (or partially reverted). Refuse loudly.
            raise ValueError(
                f"{path}: FI_C12_HEAD marker present but installed block for '{description}' "
                f"differs from this revision of patch_vllm_c12_head.py; reinstall the pinned vLLM wheel"
            )
        require_anchor(path, source, description, after if marked else before)
    if marked:
        return source
    for _, before, after in edits:
        source = source.replace(before, after, 1)
    compile(source, str(path), "exec")
    return source


def _atomic_write(path: Path, content: bytes, mode: int) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.fi-c12-", dir=path.parent)
    staged = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            os.fchmod(stream.fileno(), stat.S_IMODE(mode))
            stream.write(content)
            stream.flush()
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def install(root: Path) -> list[str]:
    sources: dict[str, tuple[Path, bytes, int]] = {}
    for rel in EDITS:
        path = root / rel
        if not path.is_file():
            raise FileNotFoundError(f"Expected vLLM source file not found: {path}")
        sources[rel] = (path, path.read_bytes(), path.stat().st_mode)

    marked = [rel for rel, (_, raw, _) in sources.items() if MARKER in raw.decode("utf-8")]
    if marked and len(marked) != len(EDITS):
        raise ValueError(
            f"Mixed FI_C12_HEAD patch markers across files ({marked}); reinstall pinned vLLM wheel"
        )

    pending: list[tuple[Path, bytes, bytes, int, tuple[tuple[str, str, str], ...]]] = []
    for rel, edits in EDITS.items():
        path, original_bytes, mode = sources[rel]
        updated_str = patch_source(path, original_bytes.decode("utf-8"), edits)
        updated_bytes = updated_str.encode("utf-8")
        if updated_bytes != original_bytes:
            pending.append((path, original_bytes, updated_bytes, mode, edits))

    if not pending:
        print(f"Already patched: {root}. No files changed.")
        return []

    committed: list[tuple[Path, bytes, int]] = []
    try:
        for path, original_bytes, updated_bytes, mode, _ in pending:
            _atomic_write(path, updated_bytes, mode)
            committed.append((path, original_bytes, mode))
    except BaseException:
        for path, original_bytes, mode in reversed(committed):
            try:
                _atomic_write(path, original_bytes, mode)
            except OSError as rollback_err:
                print(f"Rollback failed for {path}: {rollback_err}", file=sys.stderr)
        raise

    applied_msgs: list[str] = []
    for path, _, _, _, edits in pending:
        for description, _, _ in edits:
            msg = f"Patched {path}: {description}"
            print(msg)
            applied_msgs.append(msg)
    return applied_msgs


def resolve_vllm_root() -> Path:
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found; run with the VM venv's Python")
    return Path(next(iter(spec.submodule_search_locations))).resolve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None, help="vLLM package root")
    args = parser.parse_args(argv)
    root = args.root.resolve() if args.root is not None else resolve_vllm_root()
    lock_fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        install(root)
    finally:
        os.close(lock_fd)


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as exc:
        sys.exit(f"FI_C12_HEAD patch failed: {exc}")
