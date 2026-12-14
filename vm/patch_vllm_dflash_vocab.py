#!/usr/bin/env python3
"""Enable env-gated DFlash2 draft-vocabulary shortlist + context rows in vLLM 0.35.0rc1.dev647 (32f238dfd).

Env vars (all inactive when FI_DFL_VOCAB is unset / 0 / off):
  FI_DFL_VOCAB=<K>         Enable drafter-only lm_head shortlist of K base tokens
                           ("1"/"on"/"true"/"default" -> 32768; integer -> K).
  FI_DFL_VOCAB_CTX=<C>     Fixed max dynamic context rows (default 1024; 0 when K >= vocab).
  FI_DFL_VOCAB_FILE=<path> Required shortlist file from vm/build_draft_vocab.py
                           (or Basalt's data/draft-vocab/qwen4-mtp.txt).
  FI_DFL_HEAD=fp8          Optional env trigger to quantize the drafter's lm_head
                           to FP8 before slicing shortlist rows (also works when
                           draft_lm_head_quantization="fp8" was already installed
                           by vm/patch_vllm_dflash_head.py).
"""

import importlib.util
import os
from pathlib import Path
import stat
import sys
import tempfile


MARKER = "# fastinfer: FI_DFL_VOCAB (32f238dfd)"
MODEL = "model_executor/models/qwen3_dflash2.py"
SPECULATOR = "v1/worker/gpu/spec_decode/dflash2/speculator.py"


SHORTLIST_RUNTIME = '''
# fastinfer: FI_DFL_VOCAB (32f238dfd)
_FI_DFL_VOCAB_LOGGER = init_logger(__name__)
_FI_DFL_VOCAB_DEFAULT_K = 32768
_FI_DFL_VOCAB_DEFAULT_CTX = 1024
_FI_DFL_VOCAB_PAD = 64
_FI_DFL_VOCAB_FP8_DTYPES = tuple(
    dt
    for dt in (
        getattr(torch, "float8_e4m3fn", None),
        getattr(torch, "float8_e4m3fnuz", None),
    )
    if dt is not None
)
_FI_DFL_VOCAB_RAW_DTYPES = {
    1: torch.uint8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}


def _fi_dfl_vocab_parse_env() -> int | None:
    raw = os.environ.get("FI_DFL_VOCAB", "").strip()
    if not raw or raw.lower() in ("0", "off", "false", "no", "none"):
        return None
    if raw.lower() in ("1", "on", "true", "yes", "default"):
        return _FI_DFL_VOCAB_DEFAULT_K
    try:
        k = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"FI_DFL_VOCAB must be 0/off, 1/default, or a positive integer; got {raw!r}"
        ) from exc
    if k <= 0:
        raise ValueError(f"FI_DFL_VOCAB must be positive when enabled; got {k}")
    return k


def _fi_dfl_vocab_parse_ctx(base_k: int, vocab_size: int) -> int:
    if base_k >= vocab_size:
        return 0
    raw = os.environ.get("FI_DFL_VOCAB_CTX", "").strip()
    if not raw:
        return _FI_DFL_VOCAB_DEFAULT_CTX
    try:
        ctx = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"FI_DFL_VOCAB_CTX must be a non-negative integer; got {raw!r}"
        ) from exc
    if ctx < 0:
        raise ValueError(f"FI_DFL_VOCAB_CTX must be >= 0; got {ctx}")
    return ctx


def _fi_dfl_vocab_read_file(path: Path, vocab_size: int) -> list[int]:
    text = path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith(("[", "{")):
        obj = json.loads(text)
        raw_ids = obj.get("token_ids", ()) if isinstance(obj, dict) else obj
    else:
        raw_ids = []
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            for tok in line.split():
                raw_ids.append(int(tok))
    out: list[int] = []
    seen: set[int] = set()
    for item in raw_ids:
        if not isinstance(item, int):
            raise ValueError(f"{path}: non-integer token ID {item!r}")
        if 0 <= item < vocab_size and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _fi_dfl_vocab_load_base_ids(
    base_k: int,
    vocab_size: int,
) -> list[int]:
    explicit = os.environ.get("FI_DFL_VOCAB_FILE", "").strip()
    if not explicit:
        raise ValueError("FI_DFL_VOCAB_FILE is required when FI_DFL_VOCAB is enabled")
    vocab_path = Path(explicit)
    chosen = _fi_dfl_vocab_read_file(vocab_path, vocab_size)[:base_k]
    if len(chosen) < base_k:
        raise ValueError(
            f"FI_DFL_VOCAB_FILE {vocab_path} has {len(chosen)} usable IDs; need {base_k}"
        )
    _FI_DFL_VOCAB_LOGGER.info(
        "FI_DFL_VOCAB loaded %d base tokens (vocab=%d, source=%s)",
        len(chosen),
        vocab_size,
        vocab_path,
    )
    return sorted(chosen)


def _fi_dfl_vocab_is_unquantized_head(lm_head: nn.Module) -> bool:
    weight = getattr(lm_head, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return False
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    qmethod = getattr(lm_head, "quant_method", None)
    return qmethod is None or isinstance(
        qmethod, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod)
    )


def _fi_dfl_vocab_is_fp8_head(lm_head: nn.Module) -> bool:
    weight = getattr(lm_head, "weight", None)
    return isinstance(weight, torch.Tensor) and weight.dtype in _FI_DFL_VOCAB_FP8_DTYPES


def _fi_dfl_vocab_detect_row_axis(
    tensor: torch.Tensor,
    vocab_rows: int,
    hidden_size: int,
    *,
    is_weight: bool = False,
) -> int | None:
    if tensor.ndim == 0 or tensor.numel() == 1:
        return None
    if tensor.ndim == 1:
        return 0 if tensor.shape[0] == vocab_rows else None
    if tensor.ndim == 2:
        if is_weight and tensor.shape[0] == vocab_rows and tensor.shape[1] == hidden_size:
            if vocab_rows == hidden_size and tensor.stride(0) == 1 and tensor.stride(1) != 1:
                return 1
            return 0
        if is_weight and tensor.shape[1] == vocab_rows and tensor.shape[0] == hidden_size:
            return 1
        if tensor.shape[0] == vocab_rows and tensor.shape[1] == 1:
            return 0
        if tensor.shape[1] == vocab_rows and tensor.shape[0] == 1:
            return 1
        if tensor.shape[0] == vocab_rows and tensor.shape[1] != vocab_rows:
            return 0
        if tensor.shape[1] == vocab_rows and tensor.shape[0] != vocab_rows:
            return 1
    return None


def _fi_dfl_vocab_alloc_sliced(
    src: torch.Tensor, row_axis: int, new_rows: int
) -> torch.Tensor:
    if src.ndim == 1:
        return torch.zeros((new_rows,), dtype=src.dtype, device=src.device)
    if row_axis == 0:
        return torch.zeros(
            (new_rows, src.shape[1]), dtype=src.dtype, device=src.device
        )
    # Preserve column-major (1, H) stride required by cutlass_scaled_mm when
    # the source tensor is stored transposed [H, V] with stride (1, H).
    if src.stride(0) == 1 and src.shape[0] > 1:
        backing = torch.zeros(
            (new_rows, src.shape[0]), dtype=src.dtype, device=src.device
        )
        return backing.t()
    return torch.zeros((src.shape[0], new_rows), dtype=src.dtype, device=src.device)


def _fi_dfl_vocab_raw_2d(tensor: torch.Tensor, row_axis: int) -> torch.Tensor:
    if tensor.ndim == 1:
        t2d = tensor.unsqueeze(1)
    elif row_axis == 0:
        t2d = tensor
    elif tensor.shape[0] == 1 and tensor.is_contiguous():
        t2d = tensor.view(tensor.shape[1], 1)
    else:
        t2d = tensor.t()
    raw_dtype = _FI_DFL_VOCAB_RAW_DTYPES.get(t2d.element_size())
    if raw_dtype is not None and t2d.stride(1) == 1:
        return t2d.view(raw_dtype)
    return t2d


@triton.jit
def _fi_dfl_vocab_ring_insert_kernel(
    tok_ids_ptr,
    in_shortlist_ptr,
    shortlist_ids_ptr,
    ctx_cursor_ptr,
    out_slots_ptr,
    out_toks_ptr,
    n_tokens,
    vocab_size,
    base_len,
    ctx_cap,
):
    cursor = tl.load(ctx_cursor_ptr).to(tl.int64)
    neg_one = tl.full((), -1, tl.int64)
    zero_i32 = tl.full((), 0, tl.int32)
    two_i32 = tl.full((), 2, tl.int32)
    for i in range(n_tokens):
        tok = tl.load(tok_ids_ptr + i).to(tl.int64)
        tl.store(out_slots_ptr + i, neg_one)
        tl.store(out_toks_ptr + i, neg_one)
        if (tok >= 0) & (tok < vocab_size):
            state = tl.load(in_shortlist_ptr + tok)
            if state == 0:
                slot = base_len + (cursor % ctx_cap)
                old = tl.load(shortlist_ids_ptr + slot).to(tl.int64)
                if old >= 0:
                    tl.store(in_shortlist_ptr + old, zero_i32)
                tl.store(shortlist_ids_ptr + slot, tok)
                tl.store(in_shortlist_ptr + tok, two_i32)
                tl.store(out_slots_ptr + i, slot)
                tl.store(out_toks_ptr + i, tok)
                cursor += 1
    tl.store(ctx_cursor_ptr, cursor)


@triton.jit
def _fi_dfl_vocab_copy_rows_kernel(
    src_ptr,
    dst_ptr,
    slots_ptr,
    toks_ptr,
    src_row_stride,
    src_col_stride,
    dst_row_stride,
    dst_col_stride,
    row_elems,
    BLOCK_E: tl.constexpr,
):
    i = tl.program_id(0)
    col_block = tl.program_id(1)
    slot = tl.load(slots_ptr + i).to(tl.int64)
    if slot < 0:
        return
    tok = tl.load(toks_ptr + i).to(tl.int64)
    cols = col_block * BLOCK_E + tl.arange(0, BLOCK_E)
    mask = cols < row_elems
    vals = tl.load(
        src_ptr + tok * src_row_stride + cols * src_col_stride,
        mask=mask,
    )
    tl.store(
        dst_ptr + slot * dst_row_stride + cols * dst_col_stride,
        vals,
        mask=mask,
    )


class _FiShortlistHeadProxy(nn.Module):
    """Lightweight lm_head proxy over the fixed-size shortlist weight rows."""

    def __init__(self, full_lm_head: nn.Module, shortlist_size: int, hidden_size: int):
        super().__init__()
        skip_attrs = {
            "_parameters",
            "_buffers",
            "_modules",
            "_non_persistent_buffers_set",
            "_backward_hooks",
            "_backward_pre_hooks",
            "_forward_hooks",
            "_forward_pre_hooks",
            "_state_dict_hooks",
            "_state_dict_pre_hooks",
            "_load_state_dict_pre_hooks",
            "_load_state_dict_post_hooks",
            "_skinny_gemm_plan",
            "cpu_linear",
            "shard_indices",
            "bias",
        }
        for key, value in full_lm_head.__dict__.items():
            if key in skip_attrs or isinstance(value, (torch.Tensor, nn.Module)):
                continue
            setattr(self, key, value)
        self.num_embeddings = shortlist_size
        self.num_embeddings_per_partition = shortlist_size
        self.org_vocab_size = shortlist_size
        self.num_embeddings_padded = shortlist_size
        self.output_size = shortlist_size
        self.output_size_per_partition = shortlist_size
        self.output_partition_sizes = [shortlist_size]
        self.logical_widths = [shortlist_size]
        self.embedding_dim = hidden_size
        self.input_size = hidden_size
        self.input_size_per_partition = hidden_size
        self.tp_size = 1
        self.register_parameter("bias", None)


class _FiDFlashVocabShortlist:
    """Drafter-only vocabulary shortlist + fixed-capacity Basalt-style context rows.

    Maintains fixed-shape, fixed-address device buffers so the captured DFlash2
    FULL CUDA graph replays unchanged while context rows are updated in place
    on request arrival (prompt tokens) and before each draft step (anchor).
    """

    def __init__(
        self,
        full_lm_head: nn.Module,
        base_ids: Sequence[int],
        vocab_size: int,
        *,
        ctx_cap: int = _FI_DFL_VOCAB_DEFAULT_CTX,
        pad_to: int = _FI_DFL_VOCAB_PAD,
    ) -> None:
        if getattr(full_lm_head, "tp_size", 1) != 1:
            raise ValueError("FI_DFL_VOCAB requires tensor_parallel_size=1")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")

        is_unquantized = _fi_dfl_vocab_is_unquantized_head(full_lm_head)
        is_fp8 = _fi_dfl_vocab_is_fp8_head(full_lm_head)
        if not (is_unquantized or is_fp8):
            w = getattr(full_lm_head, "weight", None)
            raise ValueError(
                "FI_DFL_VOCAB supports unquantized (BF16/FP16/FP32) and "
                "per-row/per-tensor FP8 draft lm_heads; got "
                f"quant_method={type(getattr(full_lm_head, 'quant_method', None)).__name__}, "
                f"weight_dtype={getattr(w, 'dtype', None)}"
            )

        weight = full_lm_head.weight
        hidden_size = int(getattr(full_lm_head, "embedding_dim", weight.shape[-1]))
        full_rows = int(
            getattr(
                full_lm_head,
                "num_embeddings_per_partition",
                weight.shape[0] if weight.shape[1] == hidden_size else weight.shape[1],
            )
        )
        weight_axis = _fi_dfl_vocab_detect_row_axis(
            weight, full_rows, hidden_size, is_weight=True
        )
        if weight_axis is None:
            raise ValueError(
                f"FI_DFL_VOCAB: unexpected lm_head.weight shape {tuple(weight.shape)} "
                f"for rows={full_rows}, hidden={hidden_size}"
            )

        vocab_size = min(vocab_size, full_rows)
        clean_base = sorted({int(t) for t in base_ids if 0 <= int(t) < vocab_size})
        if len(clean_base) != len(base_ids) or not clean_base:
            raise ValueError(
                "FI_DFL_VOCAB: base_ids must be non-empty distinct IDs in "
                f"[0, {vocab_size})"
            )

        self.full_lm_head = full_lm_head
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.base_len = len(clean_base)
        self.ctx_cap = 0 if self.base_len >= vocab_size else max(0, int(ctx_cap))
        self.active_capacity = self.base_len + self.ctx_cap
        if pad_to > 1:
            self.shortlist_size = (
                (self.active_capacity + pad_to - 1) // pad_to
            ) * pad_to
        else:
            self.shortlist_size = self.active_capacity
        self.device = weight.device
        self._is_unquantized = is_unquantized
        self._is_fp8 = is_fp8

        if is_fp8 and envs.VLLM_BATCH_INVARIANT:
            _FI_DFL_VOCAB_LOGGER.warning(
                "FI_DFL_VOCAB + FP8 draft head combined with VLLM_BATCH_INVARIANT=1: "
                "Fp8PtpcOnlineLinearMethod will dequantize shortlist rows each step."
            )

        # Fixed-address device state read by the CUDA graph and updated in place.
        self.shortlist_ids = torch.full(
            (self.shortlist_size,), -1, dtype=torch.int64, device=self.device
        )
        base_tensor = torch.tensor(clean_base, dtype=torch.int64, device=self.device)
        self.shortlist_ids[: self.base_len].copy_(base_tensor)

        # 0 = absent, 1 = permanent base token, 2 = dynamic context row.
        self.in_shortlist = torch.zeros(
            (vocab_size,), dtype=torch.int32, device=self.device
        )
        self.in_shortlist.index_fill_(0, base_tensor, 1)
        self.ctx_cursor = torch.zeros((1,), dtype=torch.int64, device=self.device)

        # Fixed scratch for zero-allocation CUDA ring updates.
        scratch_cap = max(self.ctx_cap, 1)
        self._scratch_slots = torch.full(
            (scratch_cap,), -1, dtype=torch.int64, device=self.device
        )
        self._scratch_toks = torch.full(
            (scratch_cap,), -1, dtype=torch.int64, device=self.device
        )

        # Static CPU bitmask for fast base-token filtering in note_prompt.
        self._base_mask_cpu = bytearray(vocab_size)
        for tid in clean_base:
            self._base_mask_cpu[tid] = 1

        # Build the compact shortlist head proxy and gather static base rows.
        self.proxy = _FiShortlistHeadProxy(
            full_lm_head, self.shortlist_size, hidden_size
        )
        # Proxy rows are initialized at model load. A weight reload would
        # require rebuilding the shortlist from the refreshed draft head.
        if is_fp8:
            quant_method = copy(full_lm_head.quant_method)
            kernel = getattr(quant_method, "fp8_linear", None)
            if kernel is None:
                kernel = quant_method
            else:
                kernel = copy(kernel)
                quant_method.fp8_linear = kernel
            if hasattr(kernel, "logical_output_size"):
                # CUTLASS reshapes its result using this per-head width.
                kernel.logical_output_size = self.shortlist_size
            self.proxy.quant_method = quant_method
        self._tracked_tensors: list[tuple[torch.Tensor, torch.Tensor, int]] = []
        self._init_proxy_tensors(full_lm_head, full_rows, hidden_size, base_tensor)

    def _init_proxy_tensors(
        self,
        full_lm_head: nn.Module,
        full_rows: int,
        hidden_size: int,
        base_idx: torch.Tensor,
    ) -> None:
        param_items = list(full_lm_head.named_parameters(recurse=False))
        buffer_items = list(full_lm_head.named_buffers(recurse=False))
        registered_names = {name for name, _ in param_items} | {
            name for name, _ in buffer_items
        }
        plain_items = [
            (name, val)
            for name, val in full_lm_head.__dict__.items()
            if isinstance(val, torch.Tensor)
            and not name.startswith("_")
            and name not in registered_names
        ]
        for kind, items in (
            ("param", param_items),
            ("buffer", buffer_items),
            ("plain", plain_items),
        ):
            for name, tensor in items:
                if tensor is None:
                    continue
                row_axis = _fi_dfl_vocab_detect_row_axis(
                    tensor, full_rows, hidden_size, is_weight=(name == "weight")
                )
                if row_axis is None:
                    if tensor.numel() == 1:
                        if kind == "param":
                            self.proxy.register_parameter(
                                name, nn.Parameter(tensor.detach(), requires_grad=False)
                            )
                        elif kind == "buffer":
                            self.proxy.register_buffer(name, tensor.detach())
                        else:
                            setattr(self.proxy, name, tensor.detach())
                        continue
                    raise ValueError(
                        f"FI_DFL_VOCAB: unsupported lm_head tensor {name!r} "
                        f"with shape {tuple(tensor.shape)} (e.g. swizzled block scales)"
                    )
                if name != "weight" and tensor.numel() != full_rows:
                    raise ValueError(
                        f"FI_DFL_VOCAB: unsupported non-row-wise lm_head tensor "
                        f"{name!r} with shape {tuple(tensor.shape)}"
                    )
                sliced = _fi_dfl_vocab_alloc_sliced(
                    tensor, row_axis, self.shortlist_size
                )
                if kind == "param":
                    param = nn.Parameter(sliced, requires_grad=False)
                    self.proxy.register_parameter(name, param)
                    target = param.data
                elif kind == "buffer":
                    self.proxy.register_buffer(name, sliced)
                    target = sliced
                else:
                    setattr(self.proxy, name, sliced)
                    target = sliced

                src_2d = _fi_dfl_vocab_raw_2d(tensor.detach(), row_axis)
                dst_2d = _fi_dfl_vocab_raw_2d(target, row_axis)
                chunk = 16384
                for start in range(0, self.base_len, chunk):
                    end = min(start + chunk, self.base_len)
                    dst_2d[start:end].copy_(src_2d.index_select(0, base_idx[start:end]))
                self._tracked_tensors.append((tensor.detach(), target, row_axis))
        self.proxy.has_bias = self.proxy.bias is not None

    def note_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        """Add the prompt's latest distinct unlisted tokens into context rows."""
        if self.ctx_cap <= 0 or not prompt_token_ids:
            return
        base_mask = self._base_mask_cpu
        vocab_size = self.vocab_size
        novel_rev: list[int] = []
        seen_prompt: set[int] = set()
        for raw_tid in reversed(prompt_token_ids):
            tid = int(raw_tid)
            if (
                0 <= tid < vocab_size
                and not base_mask[tid]
                and tid not in seen_prompt
            ):
                seen_prompt.add(tid)
                novel_rev.append(tid)
                if len(novel_rev) >= self.ctx_cap:
                    break
        if not novel_rev:
            return
        novel_rev.reverse()
        tok_tensor = torch.tensor(novel_rev, dtype=torch.int64, device=self.device)
        self.note_tokens(tok_tensor)

    def note_tokens(self, token_ids: torch.Tensor) -> None:
        """Insert any unlisted tokens into the fixed-size context ring in place."""
        if self.ctx_cap <= 0 or token_ids.numel() == 0:
            return
        flat = token_ids.reshape(-1)
        if flat.device != self.device or flat.dtype != torch.int64:
            flat = flat.to(device=self.device, dtype=torch.int64)
        flat = flat.contiguous()

        if self.device.type == "cuda":
            self._note_tokens_cuda(flat)
        else:
            self._note_tokens_cpu(flat)

    def _note_tokens_cuda(self, flat: torch.Tensor) -> None:
        total = flat.numel()
        for start in range(0, total, self.ctx_cap):
            chunk = flat[start : start + self.ctx_cap]
            n = chunk.numel()
            _fi_dfl_vocab_ring_insert_kernel[(1,)](
                chunk,
                self.in_shortlist,
                self.shortlist_ids,
                self.ctx_cursor,
                self._scratch_slots,
                self._scratch_toks,
                n,
                self.vocab_size,
                self.base_len,
                self.ctx_cap,
                num_warps=1,
            )
            for full_t, short_t, row_axis in self._tracked_tensors:
                src_2d = _fi_dfl_vocab_raw_2d(full_t, row_axis)
                dst_2d = _fi_dfl_vocab_raw_2d(short_t, row_axis)
                row_elems = src_2d.shape[1]
                block_e = max(16, min(1024, triton.next_power_of_2(row_elems)))
                grid = (n, triton.cdiv(row_elems, block_e))
                _fi_dfl_vocab_copy_rows_kernel[grid](
                    src_2d,
                    dst_2d,
                    self._scratch_slots,
                    self._scratch_toks,
                    src_2d.stride(0),
                    src_2d.stride(1),
                    dst_2d.stride(0),
                    dst_2d.stride(1),
                    row_elems,
                    BLOCK_E=block_e,
                    num_warps=4 if block_e >= 256 else 1,
                )

    def _note_tokens_cpu(self, flat: torch.Tensor) -> None:
        cursor = int(self.ctx_cursor.item())
        updated_slots: list[int] = []
        updated_toks: list[int] = []
        for raw_tid in flat.tolist():
            tid = int(raw_tid)
            if tid < 0 or tid >= self.vocab_size:
                continue
            if int(self.in_shortlist[tid].item()) != 0:
                continue
            slot = self.base_len + (cursor % self.ctx_cap)
            old = int(self.shortlist_ids[slot].item())
            if old >= 0:
                self.in_shortlist[old] = 0
            self.shortlist_ids[slot] = tid
            self.in_shortlist[tid] = 2
            updated_slots.append(slot)
            updated_toks.append(tid)
            cursor += 1
        self.ctx_cursor.fill_(cursor)
        if not updated_slots:
            return
        slots_t = torch.tensor(updated_slots, dtype=torch.int64, device=self.device)
        toks_t = torch.tensor(updated_toks, dtype=torch.int64, device=self.device)
        for full_t, short_t, row_axis in self._tracked_tensors:
            src_2d = _fi_dfl_vocab_raw_2d(full_t, row_axis)
            dst_2d = _fi_dfl_vocab_raw_2d(short_t, row_axis)
            dst_2d.index_copy_(0, slots_t, src_2d.index_select(0, toks_t))

    def reset_context(self) -> None:
        """Clear dynamic context rows in place (safe after CUDA graph capture)."""
        if self.ctx_cap <= 0:
            return
        self.shortlist_ids[self.base_len : self.base_len + self.ctx_cap].fill_(-1)
        self.in_shortlist.masked_fill_(self.in_shortlist == 2, 0)
        self.ctx_cursor.zero_()

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        *,
        head_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        if self._is_unquantized:
            weight = self.proxy.weight
            bias = self.proxy.bias
            if head_dtype is None or head_dtype == hidden_states.dtype:
                if envs.VLLM_BATCH_INVARIANT and hidden_states.is_cuda:
                    logits = linear_batch_invariant(hidden_states, weight, bias)
                else:
                    logits = F.linear(hidden_states, weight, bias)
            elif head_dtype == torch.float32 and hidden_states.is_cuda:
                flat = hidden_states.reshape(-1, hidden_states.shape[-1])
                logits = torch.mm(flat, weight.t(), out_dtype=head_dtype)
                if bias is not None:
                    logits = logits + bias.to(head_dtype)
                logits = logits.reshape(*hidden_states.shape[:-1], -1)
            else:
                logits = F.linear(
                    hidden_states.to(head_dtype),
                    weight.to(head_dtype),
                    bias.to(head_dtype) if bias is not None else None,
                )
        else:
            logits = self.proxy.quant_method.apply(
                self.proxy, hidden_states, bias=self.proxy.bias
            )
        invalid = self.shortlist_ids.view(*([1] * (logits.ndim - 1)), -1) < 0
        logits.masked_fill_(invalid, float("-inf"))
        return logits

    def compute_candidates(
        self,
        hidden_states: torch.Tensor,
        logits_processor: LogitsProcessor,
        top_k: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if logits_processor.scale <= 0.0 and logits_processor.scale != 1.0:
            raise ValueError(
                "The shortlist top-k reduction is not supported for "
                "non-positive logit scaling factors."
            )
        logits = self.compute_logits(
            hidden_states, head_dtype=logits_processor.head_dtype
        )
        values, local_ids = _topk(logits, top_k)
        candidate_ids = self.shortlist_ids[local_ids.to(torch.int64)].clamp(min=0)
        values = values.float()
        if logits_processor.scale != 1.0:
            values = values * logits_processor.scale
        if logits_processor.soft_cap is not None:
            values = (
                torch.tanh(values / logits_processor.soft_cap)
                * logits_processor.soft_cap
            )
        return candidate_ids, values
'''


EDITS = {
    MODEL: (
        (
            "import shortlist dependencies in qwen3_dflash2",
            "from vllm.model_executor.layers.linear import ReplicatedLinear\n"
            "from vllm.model_executor.layers.logits_processor import LogitsProcessor\n",
            "import json\n"
            "import os\n"
            "from collections.abc import Sequence\n"
            "from copy import copy\n"
            "from pathlib import Path\n\n"
            "import vllm.envs as envs\n"
            "from vllm.logger import init_logger\n"
            "from vllm.model_executor.determinism.batch_invariant import (\n"
            "    linear_batch_invariant,\n"
            ")\n"
            "from vllm.model_executor.layers.linear import (\n"
            "    ReplicatedLinear,\n"
            "    UnquantizedLinearMethod,\n"
            ")\n"
            "from vllm.model_executor.layers.logits_processor import (\n"
            "    LogitsProcessor,\n"
            "    _topk,\n"
            ")\n"
            "from vllm.model_executor.layers.vocab_parallel_embedding import (\n"
            "    UnquantizedEmbeddingMethod,\n"
            ")\n",
        ),
        (
            "install DFlash2 shortlist runtime and hook compute_candidates",
            "class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):\n"
            "    # The speculator this is a draft model of (see SpeculativeDraftModel).\n"
            "    speculator_config_class = DFlash2SpeculatorConfig\n"
            "\n"
            "    model_cls = DFlash2Qwen3Model\n"
            "\n"
            '    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:\n'
            "        super().__init__(vllm_config=vllm_config, prefix=prefix)\n"
            "        draft_config = self.config.dflash_config\n"
            '        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)\n'
            "        # Candidates index the selector codebooks, which have the draft's\n"
            "        # vocabulary; the target's vocabulary can be larger.\n"
            "        self.candidate_logits_processor = LogitsProcessor(\n"
            "            min(vllm_config.model_config.get_vocab_size(), self.config.vocab_size),\n"
            '            scale=float(draft_config.get("output_multiplier", 1.0)),\n'
            "            soft_cap=softcap if softcap > 0 else None,\n"
            "        )\n"
            "\n"
            "    def compute_candidates(\n"
            "        self, hidden_states: torch.Tensor\n"
            "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
            "        return self.candidate_logits_processor.get_top_k_tokens(\n"
            "            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n"
            "        )\n",
            SHORTLIST_RUNTIME.lstrip("\n")
            + "\n\n"
            + "class DFlash2Qwen3ForCausalLM(DFlashQwen3ForCausalLM):\n"
            "    # The speculator this is a draft model of (see SpeculativeDraftModel).\n"
            "    speculator_config_class = DFlash2SpeculatorConfig\n"
            "\n"
            "    model_cls = DFlash2Qwen3Model\n"
            "\n"
            '    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:\n'
            "        super().__init__(vllm_config=vllm_config, prefix=prefix)\n"
            "        draft_config = self.config.dflash_config\n"
            '        softcap = float(draft_config.get("final_logit_softcapping") or 0.0)\n'
            "        # Candidates index the selector codebooks, which have the draft's\n"
            "        # vocabulary; the target's vocabulary can be larger.\n"
            "        self.candidate_logits_processor = LogitsProcessor(\n"
            "            min(vllm_config.model_config.get_vocab_size(), self.config.vocab_size),\n"
            '            scale=float(draft_config.get("output_multiplier", 1.0)),\n'
            "            soft_cap=softcap if softcap > 0 else None,\n"
            "        )\n"
            "        self._fi_dflash_vocab: _FiDFlashVocabShortlist | None = None\n"
            "\n"
            "    def init_fi_dflash_vocab(self) -> _FiDFlashVocabShortlist | None:\n"
            "        requested_k = _fi_dfl_vocab_parse_env()\n"
            "        if requested_k is None:\n"
            "            self._fi_dflash_vocab = None\n"
            "            return None\n"
            "\n"
            "        top_k = self.model.candidate_selector.top_k\n"
            "        if requested_k < top_k:\n"
            "            raise ValueError(\n"
            '                f"FI_DFL_VOCAB={requested_k} must be >= selector top_k={top_k}"\n'
            "            )\n"
            "\n"
            '        head_mode = os.environ.get("FI_DFL_HEAD", "").strip().lower()\n'
            '        if head_mode not in ("", "bf16", "fp8"):\n'
            "            raise ValueError(\n"
            '                f"FI_DFL_HEAD must be empty, bf16, or fp8; got {head_mode!r}"\n'
            "            )\n"
            '        if head_mode == "fp8" and _fi_dfl_vocab_is_unquantized_head(self.lm_head):\n'
            "            from vllm.model_executor.layers.quantization.online.lm_head import (\n"
            "                quantized_lm_head_copy,\n"
            "            )\n"
            "\n"
            '            self.lm_head = quantized_lm_head_copy(self.lm_head, "fp8")\n'
            "\n"
            "        vocab_size = self.candidate_logits_processor.org_vocab_size\n"
            "        base_k = min(requested_k, vocab_size)\n"
            "        if requested_k > vocab_size:\n"
            "            _FI_DFL_VOCAB_LOGGER.warning(\n"
            '                "FI_DFL_VOCAB=%d exceeds vocab_size=%d; clamping to %d",\n'
            "                requested_k,\n"
            "                vocab_size,\n"
            "                vocab_size,\n"
            "            )\n"
            "        ctx_cap = _fi_dfl_vocab_parse_ctx(base_k, vocab_size)\n"
            "        base_ids = _fi_dfl_vocab_load_base_ids(base_k, vocab_size)\n"
            "        shortlist = _FiDFlashVocabShortlist(\n"
            "            self.lm_head,\n"
            "            base_ids,\n"
            "            vocab_size,\n"
            "            ctx_cap=ctx_cap,\n"
            "            pad_to=_FI_DFL_VOCAB_PAD,\n"
            "        )\n"
            "        self._fi_dflash_vocab = shortlist\n"
            "        _FI_DFL_VOCAB_LOGGER.info(\n"
            '            "FI_DFL_VOCAB active: base=%d ctx=%d padded=%d / vocab=%d head_dtype=%s",\n'
            "            shortlist.base_len,\n"
            "            shortlist.ctx_cap,\n"
            "            shortlist.shortlist_size,\n"
            "            shortlist.vocab_size,\n"
            "            shortlist.proxy.weight.dtype,\n"
            "        )\n"
            "        return shortlist\n"
            "\n"
            "    def compute_candidates(\n"
            "        self, hidden_states: torch.Tensor\n"
            "    ) -> tuple[torch.Tensor, torch.Tensor]:\n"
            "        if self._fi_dflash_vocab is not None:\n"
            "            return self._fi_dflash_vocab.compute_candidates(\n"
            "                hidden_states,\n"
            "                self.candidate_logits_processor,\n"
            "                self.model.candidate_selector.top_k,\n"
            "            )\n"
            "        return self.candidate_logits_processor.get_top_k_tokens(\n"
            "            self.lm_head, hidden_states, self.model.candidate_selector.top_k\n"
            "        )\n",
        ),
    ),
    SPECULATOR: (
        (
            "read the suffix opt-in for ingest-only shortlist updates",
            "from typing import Any\n",
            "import os\nfrom typing import Any\n",
        ),
        (
            "wire DFlash2Speculator load_model, add_request, reset_state, and propose for FI_DFL_VOCAB",
            "    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:\n"
            "        # fp32 so the walk and the rejection that checks it read the same\n"
            "        # distribution; -inf because the cache kernel writes only the K\n"
            "        # candidates.\n"
            "        return torch.float32, -float(\"inf\")\n",
            "    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:\n"
            "        # fp32 so the walk and the rejection that checks it read the same\n"
            "        # distribution; -inf because the cache kernel writes only the K\n"
            "        # candidates.\n"
            "        return torch.float32, -float(\"inf\")\n"
            "\n"
            f"    {MARKER}\n"
            "    def load_model(self, target_model: torch.nn.Module) -> None:\n"
            "        super().load_model(target_model)\n"
            '        if hasattr(self.model, "init_fi_dflash_vocab"):\n'
            "            self.model.init_fi_dflash_vocab()\n"
            "\n"
            "    def add_request(self, req_index: int, new_req_data: Any) -> None:\n"
            "        super().add_request(req_index, new_req_data)\n"
            '        vocab = getattr(self.model, "_fi_dflash_vocab", None)\n'
            "        if vocab is None:\n"
            "            return\n"
            '        prompt_ids = getattr(new_req_data, "prompt_token_ids", None)\n'
            "        if not prompt_ids:\n"
            '            prompt_ids = getattr(new_req_data, "prefill_token_ids", None)\n'
            "        if prompt_ids:\n"
            "            vocab.note_prompt(prompt_ids)\n"
            "\n"
            "    def reset_state(self) -> None:\n"
            "        super().reset_state()\n"
            '        vocab = getattr(self.model, "_fi_dflash_vocab", None)\n'
            "        if vocab is not None:\n"
            "            vocab.reset_context()\n"
            "\n"
            "    @torch.inference_mode()\n"
            "    def propose(\n"
            "        self,\n"
            "        input_batch: Any,\n"
            "        attn_metadata: dict[str, Any],\n"
            "        slot_mappings: dict[str, torch.Tensor],\n"
            "        last_hidden_states: torch.Tensor,\n"
            "        aux_hidden_states: list[torch.Tensor] | None,\n"
            "        num_sampled: torch.Tensor,\n"
            "        num_rejected: torch.Tensor,\n"
            "        last_sampled: torch.Tensor,\n"
            "        next_prefill_tokens: torch.Tensor,\n"
            "        temperature: torch.Tensor,\n"
            "        seeds: torch.Tensor,\n"
            "        dp_sync_state: Any = None,\n"
            "        dummy_run: bool = False,\n"
            "        skip_attn_for_dummy_run: bool = False,\n"
            "        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,\n"
            "        is_profile: bool = False,\n"
            "        num_speculative_tokens: int | None = None,\n"
            "    ) -> torch.Tensor:\n"
            '        vocab = getattr(self.model, "_fi_dflash_vocab", None)\n'
            "        if (\n"
            "            vocab is not None\n"
            "            and not dummy_run\n"
            '            and (num_speculative_tokens != 0 or os.getenv("FI_DFL_SUFFIX") == "1")\n'
            "            and input_batch.num_reqs > 0\n"
            "        ):\n"
            "            n = input_batch.num_reqs\n"
            "            idx = input_batch.idx_mapping[:n].to(torch.int64)\n"
            "            anchors = last_sampled[idx, 0].to(torch.int64)\n"
            "            anchors = anchors.masked_fill(num_sampled[:n] <= 0, -1)\n"
            "            vocab.note_tokens(anchors)\n"
            "        return super().propose(\n"
            "            input_batch,\n"
            "            attn_metadata,\n"
            "            slot_mappings,\n"
            "            last_hidden_states,\n"
            "            aux_hidden_states,\n"
            "            num_sampled,\n"
            "            num_rejected,\n"
            "            last_sampled,\n"
            "            next_prefill_tokens,\n"
            "            temperature,\n"
            "            seeds,\n"
            "            dp_sync_state=dp_sync_state,\n"
            "            dummy_run=dummy_run,\n"
            "            skip_attn_for_dummy_run=skip_attn_for_dummy_run,\n"
            "            mm_inputs=mm_inputs,\n"
            "            is_profile=is_profile,\n"
            "            num_speculative_tokens=num_speculative_tokens,\n"
            "        )\n",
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
        sys.exit(f"DFlash2 draft vocab patch failed: {error}")
