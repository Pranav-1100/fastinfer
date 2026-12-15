#!/usr/bin/env python3
"""Backport a4eb68bdcf to the pinned Qwen3 DFlash/DFlash2 drafter.

FI_DFL_CTXKV=1 selects FlashInfer for causal SM120 drafts using auto or
Triton attention and enables the upstream fusions on eligible FlashInfer
layers. Draft configuration is a local copy. This patch composes with the
existing body/head/width patches regardless of their relative sort order.
"""

from importlib.util import find_spec
from pathlib import Path

MARKER = "# fastinfer: FI_DFL_CTXKV (vLLM a4eb68bdcf)"

WRITER_PATH = "models/common/ops/draft_context_kv.py"
DFLASH_PATH = "model_executor/models/qwen3_dflash.py"

EDITS = {
    DFLASH_PATH: (
        (
            "from vllm.model_executor.layers.attention import Attention\n",
            """from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.attention import get_attention_context
""",
        ),
        (
            "from vllm.model_executor.layers.rotary_embedding import get_rope\n",
            "from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding, get_rope\n",
        ),
        (
            "from vllm.multimodal.inputs import NestedTensors\n",
            """from vllm.models.common.ops.draft_context_kv import (
    ContextKVWriter,
    shared_slot_mapping,
)
from vllm.multimodal.inputs import NestedTensors
""",
        ),
        (
            "from vllm.v1.attention.backend import AttentionType\n",
            """from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import AttentionType
""",
        ),
        (
            "import regex as re\n",
            """import os as _fi_ctxkv_os

import regex as re
""",
        ),
        (
            "class DFlashQwen3Attention(nn.Module):\n",
            '''# fastinfer: FI_DFL_CTXKV (vLLM a4eb68bdcf)
# This op is called only from the DFlash drafter. The target verifier has
# separate attention modules and cache layers and never calls this op.
def dflash_qknorm_rope_kv_insert(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    eps: float,
    layer_name: LayerNameType,
    kv_cache: torch.Tensor,
) -> torch.Tensor:
    """Returns q after per-head QK RMSNorm and NeoX RoPE of `qkv`, also storing
    k/v into the layer's FlashInfer cache, in one `fused_qknorm_rope_cache`.

    A custom op so the slot mapping is read when it runs: read in the compiled
    forward, it is fixed at trace time, when the draft layers have none.
    """
    _, layer, _, slot_mapping = get_attention_context(
        _resolve_layer_name(layer_name)
    )
    head_dim, cache_dtype = layer.head_size, layer.kv_cache_dtype
    if slot_mapping is None or kv_cache.numel() == 0:  # no cache to write yet
        slot_mapping, cache_dtype = positions[:0].to(torch.int64), "auto"
        kv_cache = qkv.new_empty((1, layer.num_kv_heads, 1, 2 * head_dim))
    # FlashInfer's (blocks, heads, block_size, 2 * head_dim) cache.
    key_cache, value_cache = kv_cache.transpose(1, 2).split(head_dim, dim=-1)
    q, _, _ = ops.fused_qknorm_rope_cache(
        qkv,
        q_norm_weight,
        k_norm_weight,
        cos_sin_cache,
        positions,
        slot_mapping,
        key_cache,
        value_cache,
        q_size // head_dim,
        layer.num_kv_heads,
        head_dim,
        cos_sin_cache.shape[-1],
        eps,
        kv_cache_dtype=cache_dtype,
        k_scale=layer._k_scale,
        v_scale=layer._v_scale,
    )
    return q


def dflash_qknorm_rope_kv_insert_fake(
    qkv: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_size: int,
    eps: float,
    layer_name: LayerNameType,
    kv_cache: torch.Tensor,
) -> torch.Tensor:
    return qkv.new_empty((qkv.shape[0], q_size))


direct_register_custom_op(
    op_name="dflash_qknorm_rope_kv_insert",
    op_func=dflash_qknorm_rope_kv_insert,
    # Both mutable cache views in fused_qknorm_rope_cache share this tensor.
    mutates_args=["kv_cache"],
    fake_impl=dflash_qknorm_rope_kv_insert_fake,
)


class DFlashQwen3Attention(nn.Module):
''',
        ),
        (
            "        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)\n",
            '''        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        # Set after loading (`DFlashQwen3Model._build_fused_kv_buffers`).
        self.fuse_qknorm_rope_kv_insert = False

    def can_fuse_qknorm_rope_kv_insert(self) -> bool:
        """Whether `dflash_qknorm_rope_kv_insert` implements this layer's QK norm,
        RoPE and KV cache write (the stock ops on a FlashInfer cache)."""
        attn, rope = self.attn, self.rotary_emb
        return (
            _fi_ctxkv_os.environ.get("FI_DFL_CTXKV") == "1"
            and current_platform.is_cuda()
            and not attn.attn_backend.forward_includes_kv_cache_update
            and attn.attn_backend.get_name() == "FLASHINFER"
            and attn.kv_sharing_target_layer_name is None
            and attn.impl.dcp_world_size == 1
            and attn.kv_cache_dtype in ("auto", "bfloat16", "fp8", "fp8_e4m3")
            and self.v_scale is None
            and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
            and all(
                type(norm) is RMSNorm
                and norm.has_weight
                and norm.pass_weight
                and norm.variance_size_override is None
                for norm in (self.q_norm, self.k_norm)
            )
            and isinstance(rope, RotaryEmbedding)
            and type(rope).forward_cuda is RotaryEmbedding.forward_cuda
            and rope.is_neox_style
            and rope.rotary_dim % 8 == 0
            and self.head_dim in (64, 128, 192, 256)
        )
''',
        ),
        (
            "        qkv, _ = self.qkv_proj(hidden_states)\n",
            """        qkv, _ = self.qkv_proj(hidden_states)
        if self.fuse_qknorm_rope_kv_insert and qkv.dtype in (
            torch.bfloat16, torch.float16
        ):
            q = torch.ops.vllm.dflash_qknorm_rope_kv_insert(
                qkv,
                self.q_norm.weight,
                self.k_norm.weight,
                self.rotary_emb.cos_sin_cache,
                positions,
                self.q_size,
                self.q_norm.variance_epsilon,
                _encode_layer_name(self.attn.layer_name),
                self.attn.kv_cache,
            )
            output, _ = self.o_proj(self.attn(q, None, None))
            return output
""",
        ),
        (
            """class DFlashQwen3Model(nn.Module):
    decoder_layer_cls = DFlashQwen3DecoderLayer
""",
            """class DFlashQwen3Model(nn.Module):
    decoder_layer_cls = DFlashQwen3DecoderLayer
    _fused_context_kv_writer: ContextKVWriter | None = None
""",
        ),
        (
            """        self._attn_layers = [layer.self_attn.attn for layer in self.layers]

""",
            """        self._attn_layers = [layer.self_attn.attn for layer in self.layers]

        # The fused QK-norm/RoPE/KV-write kernels, where they implement the
        # stock ops: per layer, and for the context chain below unless a
        # subclass changes it.
        for attn in layers_attn:
            if isinstance(attn, DFlashQwen3Attention):
                attn.fuse_qknorm_rope_kv_insert = attn.can_fuse_qknorm_rope_kv_insert()
        cls, base = type(self), DFlashQwen3Model
        fuse_context = (
            cls._project_context_kv is base._project_context_kv
            and cls._normalize_context_k is base._normalize_context_k
            and cls._apply_context_rope is base._apply_context_rope
            and all(
                getattr(attn, "fuse_qknorm_rope_kv_insert", False)
                for attn in layers_attn
            )
            and all(
                a.rotary_emb.rotary_dim == self._head_dim
                and a.k_norm.variance_epsilon == self._rms_norm_eps
                for a in layers_attn
            )
            and len({attn.attn.kv_cache_dtype for attn in layers_attn}) == 1
        )
        if not fuse_context:
            self._fused_context_kv_writer = None
        elif self._fused_context_kv_writer is None:
            self._fused_context_kv_writer = ContextKVWriter()
        if _fi_ctxkv_os.environ.get("FI_DFL_CTXKV") == "1":
            # run36 engine audit: proves the fused paths are live, not just the backend.
            logger.info(
                "FI_DFL_CTXKV fused qknorm_rope_kv_insert layers=%d/%d context_writer=%s",
                sum(
                    bool(getattr(attn, "fuse_qknorm_rope_kv_insert", False))
                    for attn in layers_attn
                ),
                len(layers_attn),
                self._fused_context_kv_writer is not None,
            )

""",
        ),
        (
            "        all_k, all_v = self._project_context_kv(context_states, num_ctx, L, nkv, hd)\n",
            """        writer = self._fused_context_kv_writer
        slots = shared_slot_mapping(context_slot_mapping) if writer is not None else None
        if (
            writer is not None
            and slots is not None
            and slots.is_contiguous()
            and context_positions.is_contiguous()
            and num_ctx > 0
            and context_states.dtype == torch.bfloat16
        ):
            # One launch for every layer's K norm, RoPE and cache insert.
            all_kv = self._project_context_kv_token_major(
                context_states, num_ctx, L, nkv, hd
            )
            writer(
                self._attn_layers,
                all_kv,
                self._k_norm_weights,
                context_positions,
                self._rope_cos_sin_cache.to(all_kv.dtype),
                slots,
                self._rms_norm_eps,
            )
            return

        all_k, all_v = self._project_context_kv(context_states, num_ctx, L, nkv, hd)
""",
        ),
    ),
    "v1/worker/gpu/spec_decode/dflash/utils.py": (
        (
            "import torch.nn as nn\n",
            """import os

import torch.nn as nn
""",
        ),
        (
            "from vllm.model_executor.model_loader.utils import get_draft_load_config\n",
            """from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.platforms import current_platform
from vllm.utils.flashinfer import supports_trtllm_attention
from vllm.v1.attention.backends.registry import AttentionBackendEnum
""",
        ),
        (
            "    draft_model_config = speculative_config.draft_model_config\n    # Select",
            """    draft_model_config = speculative_config.draft_model_config
    # fastinfer: FI_DFL_CTXKV (vLLM a4eb68bdcf)
    non_causal = dflash_has_any_non_causal(draft_model_config.hf_config)
    backend = speculative_config.attention_backend
    if (
        os.environ.get("FI_DFL_CTXKV") == "1"
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
        and not non_causal
        and backend in (None, AttentionBackendEnum.TRITON_ATTN)
        # SM120 FlashInfer graphs the multi-token draft query only through XQA
        # decode (UNIFORM_BATCH). Without XQA (batch-invariant mode, no cubins,
        # TRTLLM disabled) the draft would run eagerly: keep the configured one.
        and vllm_config.attention_config.use_trtllm_attention is not False
        and supports_trtllm_attention(is_prefill=False)
    ):
        backend = AttentionBackendEnum.FLASHINFER
    # Select""",
        ),
        (
            "            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),\n            backend=speculative_config.attention_backend,",
            "            use_non_causal=non_causal,\n            backend=backend,",
        ),
    ),
}

WRITER = '''# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DFlash/DSpark draft's context K/V store for every draft layer in one
Triton launch: the layer's K RMSNorm, full NeoX RoPE and the paged cache insert
(FLASH_ATTN / FLASHINFER `[blocks, heads, block_size, 2 * head_dim]`)."""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d


@triton.jit(do_not_specialize=["ROWS", "NUM_SLOTS"])
def _context_kv_kernel(
    KV,
    WEIGHT,
    POSITIONS,
    ROPE,
    CACHE_PTRS,
    CACHE,
    SCALE_PTRS,
    SLOTS,
    ROWS,
    NUM_SLOTS,
    LAYERS: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    PAGE: tl.constexpr,
    EPS: tl.constexpr,
    FP8: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    layer_head = tl.program_id(1)
    layer = layer_head // HEADS
    head = layer_head % HEADS
    col = tl.arange(0, BLOCK)
    slot = tl.load(SLOTS + row, (row < ROWS) & (row < NUM_SLOTS), -1).to(tl.int64)
    mask = (row[:, None] < ROWS) & (slot[:, None] >= 0) & (col[None, :] < DIM)
    offsets = (
        row[:, None] * (LAYERS * 2 * HEADS * DIM)
        + (layer * 2 * HEADS + head) * DIM
        + col[None, :]
    )
    key = tl.load(KV + offsets, mask, 0).to(tl.float32)
    if BLOCK == 128:
        squares = (key * key).reshape((4, 4, 32))
        total = tl.sum(tl.sum(squares, 2), 1)
    else:
        total = tl.sum(key * key, 1)
    weight = tl.load(WEIGHT + layer * DIM + col, col < DIM, 0).to(tl.float32)
    key = key * tl.rsqrt(total / DIM + EPS)[:, None] * weight[None, :]
    key = key.to(KV.dtype.element_ty).to(tl.float32)
    half: tl.constexpr = DIM // 2
    partner = (col + half) % DIM
    second = col >= half
    rope_col = col % half
    other = tl.gather(key, tl.broadcast_to(partner[None, :], (4, BLOCK)), 1)
    position = tl.load(POSITIONS + row, (row < ROWS) & (slot >= 0), 0).to(tl.int64)
    cosine = tl.load(ROPE + position[:, None] * DIM + rope_col[None, :], mask, 0)
    sine = tl.load(ROPE + position[:, None] * DIM + half + rope_col[None, :], mask, 0)
    key = tl.where(
        second[None, :],
        tl.fma(other, sine, key * cosine),
        tl.fma(key, cosine, -other * sine),
    )
    cache = tl.load(CACHE_PTRS + layer).to(tl.pointer_type(CACHE.dtype.element_ty))
    address = (
        slot[:, None] // PAGE * BLOCK_STRIDE
        + slot[:, None] % PAGE * TOKEN_STRIDE
        + head * HEAD_STRIDE
        + col[None, :]
    )
    value = tl.load(KV + offsets + HEADS * DIM, mask, 0).to(tl.float32)
    if FP8:
        # Preserve BF16 rounding after RoPE.
        key = key.to(KV.dtype.element_ty).to(tl.float32)
        k_scale = tl.load(SCALE_PTRS + layer * 2).to(tl.pointer_type(tl.float32))
        v_scale = tl.load(SCALE_PTRS + layer * 2 + 1).to(tl.pointer_type(tl.float32))
        key = tl.minimum(tl.maximum(key / tl.load(k_scale), -FP8_MAX), FP8_MAX)
        value = tl.minimum(tl.maximum(value / tl.load(v_scale), -FP8_MAX), FP8_MAX)
    tl.store(cache + address, key, mask)
    tl.store(cache + address + DIM, value, mask)


def store_context_kv(
    kv: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor,
    rope: torch.Tensor,
    cache_ptrs: torch.Tensor,
    slots: torch.Tensor,
    cache: torch.Tensor,
    eps: float,
    scale_ptrs: torch.Tensor | None = None,
) -> None:
    """Normalize, apply NeoX RoPE, and scatter all draft layers' context K/V."""
    rows, layers, _, heads, dim = kv.shape
    fp8 = cache.dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
    assert cache.dtype == kv.dtype or fp8
    assert not fp8 or scale_ptrs is not None
    if rows:
        _context_kv_kernel[(triton.cdiv(rows, 4), layers * heads)](
            kv,
            weight,
            positions,
            rope,
            cache_ptrs,
            cache,
            scale_ptrs,
            slots,
            rows,
            slots.numel(),
            layers,
            heads,
            dim,
            cache.stride(0),
            cache.stride(1),
            cache.stride(2),
            cache.shape[2],
            eps,
            fp8,
            torch.finfo(cache.dtype).max if fp8 else 0.0,
            triton.next_power_of_2(dim),
            num_warps=4,
            enable_fp_fusion=False,
        )


def shared_slot_mapping(
    slot_mapping: torch.Tensor | list[torch.Tensor | None] | None,
) -> torch.Tensor | None:
    """The context slot mapping when every draft layer shares it, else None
    (dummy runs, and drafts whose layers span several KV cache groups)."""
    if slot_mapping is None or isinstance(slot_mapping, torch.Tensor):
        return slot_mapping
    if not slot_mapping:
        return None
    first = slot_mapping[0]
    if first is None:
        return None
    shared = all(
        s is not None
        and s.data_ptr() == first.data_ptr()
        and s.shape == first.shape
        and s.stride() == first.stride()
        for s in slot_mapping
    )
    return first if shared else None


_FP8_DTYPES = {
    "fp8": torch.float8_e4m3fn,
    "fp8_e4m3": torch.float8_e4m3fn,
    "fp8_e5m2": torch.float8_e5m2,
}


class ContextKVWriter:
    """`store_context_kv` into the draft layers' caches, with the cache and fp8
    scale pointer tables rebuilt only when the caches move."""

    def __init__(self) -> None:
        self._addresses: tuple[int, ...] = ()
        self._ptrs: tuple[torch.Tensor, torch.Tensor | None] | None = None

    def __call__(
        self,
        attns: list,
        kv: torch.Tensor,
        weight: torch.Tensor,
        positions: torch.Tensor,
        rope: torch.Tensor,
        slot_mapping: torch.Tensor | list[torch.Tensor | None] | None,
        eps: float,
    ) -> None:
        """`kv` `[N, L, 2, nkv, hd]` of the `attns` (`Attention` layers),
        `weight` `[L, hd]`, `rope` the full-rotary cos/sin cache in `kv`'s dtype.
        No slot mapping stores nothing."""
        slots = shared_slot_mapping(slot_mapping)
        if slots is None:
            assert not isinstance(slot_mapping, list) or all(
                s is None for s in slot_mapping
            ), "the draft layers span several KV cache groups"
            return
        caches = [attn.kv_cache for attn in attns]
        cache, fp8 = caches[0], _FP8_DTYPES.get(attns[0].kv_cache_dtype)
        assert kv.is_contiguous() and kv.dtype == rope.dtype == torch.bfloat16
        assert rope.shape[-1] == kv.shape[-1] and slots.stride(0) == 1
        assert cache.ndim == 4 and cache.shape[1] == kv.shape[3]
        assert cache.stride(-1) == 1
        assert cache.shape[3] == 2 * kv.shape[4] and (fp8 or cache.dtype == kv.dtype)
        assert all(
            c.shape == cache.shape and c.stride() == cache.stride() for c in caches
        )
        scales = [s for a in attns for s in (a._k_scale, a._v_scale)] if fp8 else []
        addresses = tuple(t.data_ptr() for t in caches + scales)
        if addresses != self._addresses:
            # A captured graph would replay the H2D copy from a transient buffer.
            assert not torch.cuda.is_current_stream_capturing()
            assert all(
                a.attn_backend.get_name() in ("FLASH_ATTN", "FLASHINFER")
                and a.impl.dcp_world_size == 1
                and a.kv_sharing_target_layer_name is None
                and a.kv_cache_dtype == attns[0].kv_cache_dtype
                for a in attns
            )
            ptrs = async_tensor_h2d(list(addresses), kv.device, torch.int64)
            self._ptrs = ptrs[: len(caches)], ptrs[len(caches) :] if fp8 else None
            self._addresses = addresses
        assert self._ptrs is not None
        store_context_kv(
            kv,
            weight,
            positions,
            rope,
            self._ptrs[0],
            slots,
            cache.view(fp8) if fp8 else cache,
            eps,
            self._ptrs[1],
        )
'''


def patch(path, source):
    marked = MARKER in source
    legacy_registration = """    mutates_args=[],
    fake_impl=dflash_qknorm_rope_kv_insert_fake,
"""
    if marked and path == DFLASH_PATH and legacy_registration in source:
        # Upgrade the old registration on reused VMs, then validate all anchors.
        for before, after, count in (
            (
                "    layer_name: LayerNameType,\n",
                "    layer_name: LayerNameType,\n    kv_cache: torch.Tensor,\n",
                2,
            ),
            (
                "    _, layer, kv_cache, slot_mapping",
                "    _, layer, _, slot_mapping",
                1,
            ),
            (
                legacy_registration,
                "    # Both mutable cache views in fused_qknorm_rope_cache share this tensor.\n"
                '    mutates_args=["kv_cache"],\n'
                "    fake_impl=dflash_qknorm_rope_kv_insert_fake,\n",
                1,
            ),
            (
                "                _encode_layer_name(self.attn.layer_name),\n",
                "                _encode_layer_name(self.attn.layer_name),\n"
                "                self.attn.kv_cache,\n",
                1,
            ),
        ):
            if source.count(before) != count:
                raise ValueError(f"{path}: anchor mismatch for {before.strip()!r}")
            source = source.replace(before, after)
        compile(source, path, "exec")
    for before, after in EDITS[path]:
        if source.count(after if marked else before) != 1:
            raise ValueError(f"{path}: anchor mismatch for {before.strip()!r}")
    if not marked:
        for before, after in EDITS[path]:
            source = source.replace(before, after, 1)
        compile(source, path, "exec")
    return source


def main():
    spec = find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found")
    root = Path(next(iter(spec.submodule_search_locations)))
    pending = []
    for name in EDITS:
        path = root / name
        original = path.read_text()
        result = patch(name, original)
        if result != original:
            pending.append((path, result))
    writer = root / WRITER_PATH
    compile(WRITER, str(writer), "exec")
    if writer.exists():
        if writer.read_text() != WRITER:
            raise ValueError(f"{writer}: existing ContextKVWriter differs from payload")
    elif len(pending) != len(EDITS):
        raise ValueError(f"{writer}: missing ContextKVWriter on patched tree")
    else:
        writer.write_text(WRITER)
        print(f"Installed {writer}: one context KV launch for all draft layers")

    for path, content in pending:
        path.write_text(content)
        print(f"Patched {path}: opt-in drafter QK-norm, RoPE and KV write fusion")
    if not pending:
        print(f"Already patched: {root}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        raise SystemExit(f"FI_DFL_CTXKV patch failed: {error}")
