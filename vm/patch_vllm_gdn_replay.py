#!/usr/bin/env python3
"""Install FI_GDN_REPLAY for vLLM 32f238dfd with the VM's venv Python."""

import argparse
import fcntl
import importlib.util
import itertools
import os
from pathlib import Path
import stat
import sys
import tempfile
from textwrap import dedent, indent


MARKER = "# fastinfer: FI_GDN_REPLAY v2 (32f238dfd)"
OLD_MARKER = "# fastinfer: FI_GDN_REPLAY v1 (32f238dfd)"
MAMBA = "model_executor/layers/mamba/"
ABSTRACT = MAMBA + "abstract.py"
GDN = MAMBA + "gdn/qwen_gdn_linear_attn.py"
GDN_METADATA = "v1/attention/backends/gdn_attn.py"
PLE_METADATA = "v1/attention/backends/short_conv_attn.py"
HYBRID = "v1/worker/gpu/model_states/mamba_hybrid.py"
MANAGER = "v1/core/single_type_kv_cache_manager.py"
RUNNER = "v1/worker/gpu/model_runner.py"
FUSED_GDN = "third_party/flash_linear_attention/ops/fused_sigmoid_gating.py"


ENABLE = '''
def fi_gdn_replay_enabled(vllm_config: VllmConfig) -> bool:
    if os.environ.get("FI_GDN_REPLAY") != "1":
        return False

    from vllm.platforms import current_platform

    model = vllm_config.model_config
    spec = vllm_config.speculative_config
    cache = vllm_config.cache_config
    parallel = vllm_config.parallel_config
    width = vllm_config.num_spec_tokens_for_verification
    if (
        model is None
        or model.architecture not in (
            "Qwen4ExpForCausalLM",
            "Qwen4ExpForConditionalGeneration",
            "Qwen4MoeForConditionalGeneration",
        )
        or model.dtype != torch.bfloat16
        or not current_platform.is_cuda()
        or spec is None
        or not (
            (spec.method == "mtp" and 1 <= width <= 4)
            or (spec.method == "dflash" and 1 <= width <= 7)
        )
    ):
        raise ValueError(
            "FI_GDN_REPLAY requires BF16 CUDA Qwen4 with MTP k=1..4 "
            "or DFlash2 k=1..7"
        )
    if (
        cache.enable_prefix_caching
        or cache.use_replayssm
        or cache.use_kda_recoverssm
        or vllm_config.mamba_config.enable_stochastic_rounding
        or vllm_config.kv_transfer_config is not None
        or parallel.use_ubatching
        or any(size != 1 for size in (
            parallel.tensor_parallel_size,
            parallel.pipeline_parallel_size,
            parallel.data_parallel_size,
            parallel.decode_context_parallel_size,
            parallel.prefill_context_parallel_size,
        ))
        or spec.enable_adaptive_verification
    ):
        raise ValueError(
            "FI_GDN_REPLAY requires a single GPU, prefix caching and vLLM "
            "ReplaySSM disabled, without KV transfer, microbatching, "
            "stochastic rounding or stock adaptive verification"
        )
    if os.environ.get("VLLM_GDN_DECODE_KERNEL", "cuda").strip().lower() != "triton":
        raise ValueError("FI_GDN_REPLAY=1 requires VLLM_GDN_DECODE_KERNEL=triton")
    return True


'''

GDN_INIT = '''
self.fi_gdn_replay = fi_gdn_replay_enabled(vllm_config)
if self.fi_gdn_replay:
    if self.get_state_dtype()[1] != torch.float32:
        raise ValueError("FI_GDN_REPLAY requires FP32 recurrent state")
    self.gdn_decode_kernel = "triton"
    # Model-load allocations count against the cache budget and provide
    # stable destinations for eager, piecewise and FULL graph forwards.
    capacity = (
        vllm_config.scheduler_config.max_num_seqs
        * (vllm_config.num_spec_tokens_for_verification + 1)
    )
    key = (self.num_k_heads, self.head_k_dim)
    value = (self.num_v_heads, self.head_v_dim)
    options = dict(device=self.A_log.device, dtype=vllm_config.model_config.dtype)
    self._fi_replay_qkv = tuple(
        torch.empty((1, capacity, *shape), **options)
        for shape in (key, key, value)
    )
    self._fi_replay_ab = tuple(
        torch.empty((capacity, self.num_v_heads), **options) for _ in range(2)
    )
    logger.info_once(
        "FI_GDN_REPLAY enabled: one recurrent slot per request, Triton replay"
    )
'''

GDN_METHODS = '''
def _fi_record_verify_inputs(self, q, k, v, a, b):
    # These are the exact incoming values to the stock fused recurrence.
    # A full graph can also copy padded rows, whose state IDs are null.
    replay = (
        *(tensor[:, :q.size(1)] for tensor in self._fi_replay_qkv),
        *(tensor[:a.size(0)] for tensor in self._fi_replay_ab),
    )
    for target, source in zip(replay, (q, k, v, a, b)):
        assert target.dtype == source.dtype and target.shape == source.shape
        target.copy_(source)
    return replay


def _fi_commit_replay(self, token_count, query_offsets, indices, load_columns) -> None:
    q, k, v = (tensor[:, :token_count] for tensor in self._fi_replay_qkv)
    a, b = (tensor[:token_count] for tensor in self._fi_replay_ab)
    fused_sigmoid_gating_delta_rule_update(
        A_log=self.A_log,
        a=a,
        b=b,
        dt_bias=self.dt_bias,
        q=q,
        k=k,
        v=v,
        initial_state=self.kv_cache[1],
        inplace_final_state=True,
        cu_seqlens=query_offsets,
        ssm_state_indices=indices,
        num_accepted_tokens=load_columns,
        use_qk_l2norm_in_kernel=True,
        beta_scale=self.beta_scale,
    )

'''

HYBRID_HELPERS = '''
logger = init_logger(__name__)


@triton.jit(do_not_specialize=["rows"])
def _fi_replay_plan_kernel(
    sampler_rows, idx_mapping, num_rejected, query_offsets, slots,
    advances, replay_offsets, replay_indices, rows,
    SLOT_STRIDE: tl.constexpr, WIDTH: tl.constexpr, BLOCK_COL: tl.constexpr,
    num_sampled=None, mismatch_flags=None,
):
    row = tl.program_id(0)
    batch_row = tl.load(sampler_rows + row)
    request = tl.load(idx_mapping + batch_row)
    slot = tl.load(slots + row * SLOT_STRIDE)
    start = tl.load(query_offsets + row)
    end = tl.load(query_offsets + row + 1)
    rejected = tl.load(num_rejected + batch_row)
    # Same computed-token advance as post_update, including prompt tails
    # with zero sampled outputs.
    count = tl.minimum(tl.maximum(end - start - rejected, 0), end - start)
    live_row = (request >= 0) & (slot > 0) & (start < end)
    count = tl.where(live_row, count, 0)
    tl.store(advances + row, count)

    if mismatch_flags is not None:
        sampled = tl.load(num_sampled + batch_row)
        if live_row & (count != tl.maximum(sampled, 1)):
            tl.store(mismatch_flags + row, 1)

    if replay_offsets is not None:
        # Alternate a live interval with a null lane over the rejected gap,
        # retaining the original packed token addresses and head reductions.
        tl.store(replay_offsets + 2 * row, start)
        tl.store(replay_offsets + 2 * row + 1, start + count)
        if row == rows - 1:
            tl.store(replay_offsets + 2 * rows, end)

        column = tl.arange(0, BLOCK_COL)
        live = (column == WIDTH) | (column == count - 1)
        base = replay_indices + 2 * row * (WIDTH + 1) + column
        tl.store(base, tl.where(live & (count > 0), slot, 0), column <= WIDTH)
        tl.store(base + WIDTH + 1, 0, column <= WIDTH)


@triton.jit
def _fi_compact_conv_kernel(
    state, slots, advances,
    SLOT_STRIDE: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
    S2: tl.constexpr, CHANNELS: tl.constexpr, HISTORY: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_C: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    count = tl.load(advances + row)
    if count <= 1:
        return
    slot = tl.load(slots + row * SLOT_STRIDE).to(tl.int64)
    channel = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    col = tl.arange(0, BLOCK_H)
    dest = state + slot * S0 + channel[:, None] * S1 + col[None, :] * S2
    valid = (channel[:, None] < CHANNELS) & (col[None, :] < HISTORY)
    history = tl.load(dest + (count - 1) * S2, valid, other=0)
    tl.debug_barrier()
    tl.store(dest, history, valid)


class _FiGDNReplay:
    def __init__(self, forward_context, width):
        self.forward_context = forward_context
        self.width = width
        self.step = None
        self.check_counts = os.environ.get("FI_GDN_REPLAY_CHECK") == "1"
        self.checked_steps = 0
        self.count_mismatches = None

    def record_step(self, metadata_by_layer, attn_groups, draft_counts, for_capture):
        self.step = None
        if for_capture or draft_counts is None:
            return
        groups = []
        for group_list in attn_groups:
            for group in groups_with_metadata_builders(group_list):
                meta = metadata_by_layer[group.layer_names[0]]
                if isinstance(meta, (GDNAttentionMetadata, PleShortConvAttentionMetadata)):
                    if meta.num_spec_decodes:
                        groups.append((meta, group.layer_names))
        if groups:
            sampler_rows = (draft_counts >= 0).nonzero(as_tuple=True)[0]
            assert all(meta.num_spec_decodes == sampler_rows.numel() for meta, _ in groups)
            self.step = (sampler_rows, groups)

    def commit_step(self, idx_mapping, num_rejected, num_sampled):
        step, self.step = self.step, None
        if step is None:
            return
        cpu_rows, groups = step
        sampler_rows = async_tensor_h2d(cpu_rows, device=num_rejected.device)
        rows = sampler_rows.numel()
        # Metadata groups launch sequentially on this stream and only set
        # flags, so each sampler row contributes at most one mismatch.
        mismatch_flags = num_sampled.new_zeros((rows,)) if self.check_counts else None
        for meta, names in groups:
            is_gdn = isinstance(meta, GDNAttentionMetadata)
            slots = meta.spec_state_indices_tensor
            offsets = meta.spec_query_start_loc
            assert slots is not None and offsets is not None
            advances = offsets.new_empty((rows,))
            if is_gdn:
                slots = slots[:, -1]
                replay_offsets = offsets.new_empty((2 * rows + 1,))
                indices = offsets.new_empty((2 * rows, self.width + 1))
            else:
                replay_offsets = indices = None

            _fi_replay_plan_kernel[(rows,)](
                sampler_rows, idx_mapping, num_rejected, offsets, slots,
                advances, replay_offsets, indices, rows,
                SLOT_STRIDE=slots.stride(0), WIDTH=self.width,
                BLOCK_COL=triton.next_power_of_2(self.width + 1),
                num_sampled=num_sampled if self.check_counts else None,
                mismatch_flags=mismatch_flags,
            )
            if is_gdn:
                load_columns = offsets.new_full((2 * rows,), self.width + 1)
            for name in names:
                layer = self.forward_context[name]
                conv = layer.kv_cache[0]
                if not is_conv_state_dim_first():
                    conv = conv.transpose(-1, -2)
                if is_gdn:
                    layer._fi_commit_replay(
                        meta.num_spec_decode_tokens, replay_offsets, indices, load_columns
                    )
                    history = layer.conv_kernel_size - 1
                else:
                    history = layer.conv_state_len
                    # Same view as Qwen4ExpPLELayer's spec convolution.
                    conv = conv[..., -(history + layer.num_spec_tokens):]
                if history:
                    _fi_compact_conv_kernel[(rows, triton.cdiv(conv.size(1), 128))](
                        conv, slots, advances, slots.stride(0), *conv.stride(),
                        conv.size(1), history, triton.next_power_of_2(history), 128,
                    )

        if mismatch_flags is not None:
            mismatches = mismatch_flags.sum()
            if self.count_mismatches is None:
                self.count_mismatches = mismatches
            else:
                self.count_mismatches.add_(mismatches)
            self.checked_steps += 1
            if self.checked_steps == 1 or self.checked_steps % 100 == 0:
                logger.info(
                    "FI_GDN_REPLAY stats: checked_steps=%d count_mismatches=%d",
                    self.checked_steps, self.count_mismatches.item(),
                )


'''


def insert_before(label, anchor, insertion):
    return label, anchor, insertion + anchor


def insert_after(label, anchor, insertion):
    return label, anchor, anchor + insertion


def block(source, spaces):
    return indent(dedent(source).lstrip("\n"), " " * spaces)


HELPER_IMPORT = (
    "from vllm.model_executor.layers.mamba.abstract import fi_gdn_replay_enabled\n"
)
GDN_TABLE_HELPER = '''
def _fi_verify_table(self, state_indices):
    if not self.fi_gdn_replay:
        return state_indices
    # Rightmost column is read-only during verification. Columns addressed
    # by per-token snapshot stores stay null. These are IDs, not KV pages.
    assert state_indices.shape[1] == 1
    return torch.nn.functional.pad(state_indices, (self.num_spec + 1, 0))

'''


PATCHES = {
    ABSTRACT: (
        insert_before("import the runtime environment", "from abc import abstractmethod\n",
                      "import os\n"),
        insert_before("validate the replay configuration",
                      "def get_mamba_num_speculative_blocks(", ENABLE.lstrip("\n")),
        insert_after("reserve zero draft-state blocks for GDN and PLE",
                     '    """State blocks each request reserves for draft tokens."""\n',
                     "    if fi_gdn_replay_enabled(vllm_config):\n        return 0\n"),
        insert_before("select one-state allocation for the recurrent cache groups",
                      "            num_prefill_checkpoint_blocks=int(checkpoint_alignment is not None),\n",
                      "            fi_single_state_replay=fi_gdn_replay_enabled(vllm_config),\n"),
    ),
    MANAGER: (
        insert_after("carry the replay allocation policy in the manager config",
                     "        num_speculative_blocks: int = 0\n"
                     "        num_prefill_checkpoint_blocks: int = 0\n",
                     "        fi_single_state_replay: bool = False\n"),
        insert_after("select one-state allocation in the live manager",
                     "        self.num_speculative_blocks: int = params.num_speculative_blocks\n",
                     "        self.fi_single_state_replay = params.fi_single_state_replay\n"),
        *(
            (label,
             "            if self.num_speculative_blocks > 0:\n"
             f"                num_tokens += self.{block_size} * self.num_speculative_blocks\n",
             "            if self.fi_single_state_replay:\n"
             "                num_tokens = min(num_tokens, self.block_size)\n"
             "            elif self.num_speculative_blocks > 0:\n"
             f"                num_tokens += self.{block_size} * self.num_speculative_blocks\n")
            for label, block_size in (
                ("cap admission at one recurrent page", "group_block_size"),
                ("cap live allocation at one recurrent page", "block_size"),
            )
        ),
    ),
    GDN_METADATA: (
        insert_after("import the replay configuration gate",
                     "from vllm.model_executor.layers.mamba.abstract import (\n",
                     "    fi_gdn_replay_enabled,\n"),
        insert_after(
            "separate verification width from the physical state budget",
            "        self.use_spec_decode: bool = self.num_spec > 0\n",
            block('''
                self.fi_gdn_replay = fi_gdn_replay_enabled(vllm_config)
                self._fi_state_cols = self.num_spec + 1 + int(self.fi_gdn_replay)
            ''', 8),
        ),
        insert_before(
            "size the persistent replay load columns for CUDA graphs",
            "        self.spec_state_indices_tensor: torch.Tensor = torch.empty(\n",
            block('''
                self._fi_replay_load_columns = (
                    torch.full(
                        (self.decode_cudagraph_max_bs,),
                        self._fi_state_cols,
                        dtype=torch.int32, device=device,
                    )
                    if self.fi_gdn_replay else None
                )

            ''', 8),
        ),
        ("stage the synthetic verification indices for CUDA graphs",
         "            (self.decode_cudagraph_max_bs, self.num_spec + 1),\n",
         "            (self.decode_cudagraph_max_bs, self._fi_state_cols),\n"),
        insert_before("carry the replay read column with the metadata",
                      "\n\nclass GDNAttentionMetadataBuilder",
                      "\n    fi_replay_load_columns: torch.Tensor | None = None\n"),
        insert_before("neutralize the convolution offset in build and capture",
                      "        chunk_indices: torch.Tensor | None = None\n",
                      block('''
                          if self.fi_gdn_replay and spec_state_indices_tensor is not None:
                              if int(spec_query_lens_cpu.max()) > self.num_spec + 1:
                                  raise ValueError("FI_GDN_REPLAY verification exceeds its width")
                              spec_state_indices_tensor = self._fi_verify_table(
                                  spec_state_indices_tensor
                              )
                              num_accepted_tokens = torch.ones_like(num_accepted_tokens)

                      ''', 8)),
        insert_before(
            "cover eager spec batches larger than the graph buffers",
            "        attn_metadata = GDNAttentionMetadata(\n",
            block('''
                fi_replay_load_columns = None
                if (
                    self._fi_replay_load_columns is not None
                    and spec_state_indices_tensor is not None
                ):
                    rows = spec_state_indices_tensor.size(0)
                    fi_replay_load_columns = self._fi_replay_load_columns
                    if rows > fi_replay_load_columns.numel():
                        # Eager spec batches can exceed the configured graph cap.
                        fi_replay_load_columns = fi_replay_load_columns.new_full(
                            (rows,), self._fi_state_cols
                        )

            ''', 8),
        ),
        insert_after("publish the synthetic read-column vector",
                     "            num_accepted_tokens=num_accepted_tokens,\n",
                     "            fi_replay_load_columns=fi_replay_load_columns,\n"),
        insert_before("encode a read-only committed-slot ID in the verify table",
                      "    def update_block_table(\n", block(GDN_TABLE_HELPER, 4)),
        insert_before("regather synthetic IDs when attention groups share metadata",
                      "        if self._stage_spec_decode(\n"
                      "            m.num_prefills, m.num_decodes, m.num_spec_decodes, "
                      "m.num_spec_decode_tokens\n",
                      block('''
                          if self.fi_gdn_replay and spec_indices is not None:
                              spec_indices = self._fi_verify_table(spec_indices)

                      ''', 8)),
    ),
    PLE_METADATA: (
        insert_before("import the replay configuration gate",
                      "from vllm.model_executor.layers.mamba.checkpoint import (\n",
                      HELPER_IMPORT),
        insert_after("keep PLE query width independent of its block budget",
                     "        self.num_spec = self.num_spec_tokens\n",
                     "        self.fi_gdn_replay = fi_gdn_replay_enabled(vllm_config)\n"),
        insert_before("use the canonical PLE window in eager and capture metadata",
                      "        assert num_accepted_tokens is not None\n"
                      "        non_spec_req_idx: torch.Tensor | None = None\n",
                      "        if self.fi_gdn_replay:\n"
                      "            num_accepted_tokens = torch.ones_like(num_accepted_tokens)\n"),
    ),
    GDN: (
        insert_after("import the replay configuration gate",
                     "from vllm.model_executor.layers.mamba.abstract import (\n",
                     "    fi_gdn_replay_enabled,\n"),
        insert_after("select Triton and allocate per-layer replay inputs at model load",
                     "        self.gdn_decode_kernel = envs.VLLM_GDN_DECODE_KERNEL.strip().lower()\n",
                     block(GDN_INIT, 8)),
        insert_before("record and replay inputs with the stock Triton kernel",
                      "    def _forward_core(\n", block(GDN_METHODS, 4)),
        ("use the physical slot and the original query width for spec conv",
         "                conv_state_indices=spec_state_indices_tensor[:, 0][  # type: ignore[index]\n"
         "                    : attn_metadata.num_spec_decodes  # type: ignore[attr-defined]\n"
         "                ],\n"
         "                num_accepted_tokens=num_accepted_tokens,\n"
         "                query_start_loc=spec_query_start_loc,\n"
         "                max_query_len=spec_state_indices_tensor.size(-1),\n",
         block('''
             conv_state_indices=spec_state_indices_tensor[
                 : attn_metadata.num_spec_decodes, -1 if self.fi_gdn_replay else 0
             ],
             num_accepted_tokens=num_accepted_tokens,
             query_start_loc=spec_query_start_loc,
             max_query_len=spec_state_indices_tensor.size(-1) - int(self.fi_gdn_replay),
         ''', 16)),
        insert_after("record the recurrent inputs once per target verification",
                     "        # 2.1: Process the multi-query part\n"
                     "        if spec_sequence_masks is not None:\n",
                     block('''
                         if self.fi_gdn_replay:
                             query_spec, key_spec, value_spec, a_spec, b_spec = (
                                 self._fi_record_verify_inputs(
                                     query_spec, key_spec, value_spec, a_spec, b_spec
                                 )
                             )
                     ''', 12)),
        ("use the read-only column during replay-mode verification",
         "                    ssm_state_indices=spec_state_indices_tensor,\n"
         "                    num_accepted_tokens=num_accepted_tokens,\n",
         block('''
             ssm_state_indices=spec_state_indices_tensor,
             num_accepted_tokens=(
                 attn_metadata.fi_replay_load_columns
                 if self.fi_gdn_replay else num_accepted_tokens
             ),
         ''', 20)),
    ),
    HYBRID: (
        insert_before("import the replay debug environment",
                      "from collections.abc import Mapping\n", "import os\n"),
        insert_before("import the replay stats logger",
                      "from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncsByType\n",
                      "from vllm.logger import init_logger\n"),
        ("import the replay configuration gate and conv layout helper",
         "from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncsByType\n",
         "from vllm.model_executor.layers.mamba.abstract import fi_gdn_replay_enabled\n"
         "from vllm.model_executor.layers.mamba.mamba_utils import (\n"
         "    MambaStateCopyFuncsByType,\n"
         "    is_conv_state_dim_first,\n"
         ")\n"),
        ("import GDN metadata for group commit",
         "from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder\n",
         "from vllm.v1.attention.backends.gdn_attn import (\n"
         "    GDNAttentionMetadata,\n"
         "    GDNAttentionMetadataBuilder,\n"
         ")\n"),
        insert_after("import PLE metadata for group commit",
                     "from vllm.v1.attention.backends.short_conv_attn import (\n",
                     "    PleShortConvAttentionMetadata,\n"),
        ("import attention group iteration",
         "from vllm.v1.worker.utils import AttentionGroup\n",
         "from vllm.v1.worker.utils import AttentionGroup, groups_with_metadata_builders\n"),
        insert_before("add the replay planner and GDN/PLE convolution commit",
                      "@dataclass\nclass MambaHybridAttnMetadata",
                      HYBRID_HELPERS.lstrip("\n")),
        insert_after("initialize the step-local replay hook",
                     "        self.num_speculative_tokens = vllm_config.num_spec_tokens_for_verification\n",
                     block('''
                         self.fi_gdn_replay = (
                             _FiGDNReplay(
                                 vllm_config.compilation_config.static_forward_context,
                                 self.num_speculative_tokens + 1,
                             )
                             if fi_gdn_replay_enabled(vllm_config) else None
                         )
                     ''', 8)),
        insert_before("record target metadata before execution",
                      "        if self.recoverssm is not None:\n"
                      "            self.recoverssm.record_step(",
                      block('''
                          if self.fi_gdn_replay is not None:
                              self.fi_gdn_replay.record_step(
                                  attn_metadata, attn_groups,
                                  num_decode_draft_tokens_cpu, for_capture,
                              )
                      ''', 8)),
    ),
    RUNNER: (
        insert_before("import the replay configuration gate",
                      "from vllm.model_executor.layers.mamba.checkpoint import (\n",
                      HELPER_IMPORT),
        insert_before("validate the configured DFlash drafter",
                      "        # Draft tokens propagation - for spec-dec + struct outputs.\n",
                      block('''
                          self._fi_gdn_replay = fi_gdn_replay_enabled(vllm_config)
                          if self._fi_gdn_replay and self.speculative_config.method == "dflash":
                              from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import (
                                  DFlash2Speculator,
                              )

                              if not isinstance(self.speculator, DFlash2Speculator):
                                  raise ValueError("FI_GDN_REPLAY requires the DFlash2 draft model")

                      ''', 8)),
        insert_before("commit after sampling using actual rejected query rows",
                      "        self.model_state.postprocess_state(\n"
                      "            idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu\n"
                      "        )\n",
                      block('''
                          if self._fi_gdn_replay:
                              self.model_state.fi_gdn_replay.commit_step(
                                  idx_mapping, num_rejected, num_sampled
                              )

                      ''', 8)),
    ),
}


# Verify the unchanged code that consumes the patched interfaces.
CHECKS = {
    MANAGER: (
        ("resident and table budget", "        return 1 + params.num_speculative_blocks\n"),
        ("admission adds only the configured reserve",
         "                num_tokens += self.group_block_size * self.num_speculative_blocks\n"),
        ("allocation adds only the configured reserve",
         "                num_tokens += self.block_size * self.num_speculative_blocks\n"),
    ),
    FUSED_GDN: (
        ("separate recurrent load column",
         "                i_t = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1\n"),
        ("skip dummy and padded lanes", "            if state_idx <= 0:\n                return\n"),
        ("skip null output columns", "            if final_state_idx > 0:\n"),
        ("scan in token order", "    for i_t in range(0, T):\n"),
    ),
    "v1/worker/gpu/input_batch.py": (
        ("computed-token advance uses the executed width and rejected rows",
         "    computed_delta = query_len - num_rejected\n"),
    ),
    "models/qwen4_exp/nvidia/ple_layer.py": (
        ("match the PLE state view", "            conv_state = conv_state[..., -state_capacity:]\n"),
    ),
}


def anchor_line(path, source, label, anchor):
    count = source.count(anchor)
    if count != 1:
        raise ValueError(f"{path}: {label}: expected one anchor, found {count}")
    return source.count("\n", 0, source.index(anchor)) + 1


def stage(path, content, mode):
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.fi-gdn-replay-", delete=False
    ) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fchmod(stream.fileno(), stat.S_IMODE(mode))
        except BaseException:
            tmp.unlink()
            raise
    return tmp


def install(root):
    sources = {name: (root / name).read_text(encoding="utf-8")
               for name in PATCHES | CHECKS}
    if any(OLD_MARKER in sources[name].splitlines() for name in PATCHES):
        raise ValueError("FI_GDN_REPLAY v1 installed; reinstall the pinned vLLM wheel")
    marked = [name for name in PATCHES if MARKER in sources[name].splitlines()]
    if marked:
        if len(marked) != len(PATCHES):
            raise ValueError("mixed FI_GDN_REPLAY markers; reinstall the pinned vLLM wheel")
        for name in marked:
            anchor_line(name, sources[name], "patch marker", MARKER)
            print(f"Already patched {root / name}")
        return

    for name, checks in CHECKS.items():
        for label, anchor in checks:
            anchor_line(name, sources[name], label, anchor)

    updated = {}
    changes = []
    for name, edits in PATCHES.items():
        source = sources[name]
        for label, anchor, replacement in edits:
            line = anchor_line(name, source, label, anchor)
            source = source.replace(anchor, replacement, 1)
            changes.append(f"{name}:{line}: {label}")
        source = source.rstrip("\n") + "\n\n" + MARKER + "\n"
        compile(source, str(root / name), "exec")
        updated[name] = source.encode("utf-8")

    # All checks and compilation finish before staging anything on disk.
    staged = {}
    backups = {}
    committed = []
    try:
        for name, content in updated.items():
            path = root / name
            mode = path.stat().st_mode
            staged[name] = stage(path, content, mode)
            backups[name] = stage(path, path.read_bytes(), mode)
        try:
            for name, tmp in staged.items():
                os.replace(tmp, root / name)
                committed.append(name)
        except BaseException:
            for name in reversed(committed):
                os.replace(backups[name], root / name)
            raise
    finally:
        for tmp in (*staged.values(), *backups.values()):
            tmp.unlink(missing_ok=True)

    for change in changes:
        print(change)
    print(f"Patched {len(updated)} files under {root}")


def simulate():
    """Exercise verification and commit indexing without PyTorch or a GPU."""

    def run_kernel(tokens, offsets, table, load_column, states):
        outputs = {}
        for row, (start, end) in enumerate(zip(offsets, offsets[1:])):
            slot = table[row][load_column]
            if slot == 0 or start == end:
                continue
            value = states[slot]
            for i, token in enumerate(tokens[start:end]):
                value = (*value, token)
                outputs[start + i] = value
                destination = table[row][i]
                if destination:
                    states[destination] = value
        return outputs

    cases = 0
    for width in range(2, 9):
        for q1, q2 in itertools.product(range(1, width + 1), repeat=2):
            for first, second in itertools.product(range(1, q1 + 1), range(1, q2 + 1)):
                # Drop an ordinary prefill at sampler row 1. Keep a one-token
                # prompt tail at row 3 that emits nothing and rejects nothing.
                # The final three packed lanes are null, filtered and padded.
                slots = [3, 9, 7, 0, 12, 0]
                spec_to_sampler = [0, 2, 3, 4, 5, 6]
                sampler_to_request = [6, 7, 0, 1, 2, -1, -1]
                state = {3: (-3,), 9: (-9,), 7: (-7,), 12: (-12,)}
                histories = {
                    length: {slot: list(range(slot, slot + length)) for slot in state}
                    for length in (3, 9)
                }

                # The live requests keep their slots as the executed widths swap.
                rounds = ((q1, q2, first, second), (q2, q1, second, first))
                for round_index, (left, right, accept_left, accept_right) in enumerate(rounds):
                    rejected = [left - accept_left, 0, right - accept_right, 0, 0, 0, 0]
                    accepted = [accept_left, accept_right, 1, 0, 0, 0]
                    query_lens = [left, right, 1, 1, 1, 0]
                    starts = list(itertools.accumulate(query_lens, initial=0))
                    tokens = list(range(round_index * 100, round_index * 100 + starts[-1]))
                    initial = state.copy()
                    verify = [[0] * width + [sid] for sid in slots]
                    outputs = run_kernel(tokens, starts, verify, width, state)
                    assert state == initial

                    # Stock snapshots materialize a separate slot for every
                    # token. Commit chooses its last accepted snapshot.
                    snapshot_states = initial.copy()
                    snapshot_ids = [
                        [1000 + row * width + i for i in range(width)] + [sid]
                        for row, sid in enumerate(slots)
                    ]
                    assert run_kernel(
                        tokens, starts, snapshot_ids, width, snapshot_states
                    ) == outputs

                    replay_offsets = []
                    replay_ids = []
                    expected = initial.copy()
                    expected_outputs = {}
                    for row, (slot, batch_row) in enumerate(zip(slots, spec_to_sampler)):
                        start, end = starts[row:row + 2]
                        count = min(max(end - start - rejected[batch_row], 0), end - start)
                        if sampler_to_request[batch_row] < 0 or slot == 0:
                            count = 0
                        assert count == accepted[row]
                        replay_offsets.extend((start, start + count))
                        ids = [0] * (width + 1)
                        if count:
                            ids[-1] = ids[count - 1] = slot
                            expected[slot] = snapshot_states[snapshot_ids[row][count - 1]]
                            expected_outputs.update(
                                (i, outputs[i]) for i in range(start, start + count)
                            )

                            # Stock conv spec writeback drops history[0] and
                            # appends all input rows. Commit shifts the window.
                            for length, conv in histories.items():
                                history = conv[slot]
                                spec_window = history[1:] + tokens[start:end]
                                expected_history = (history + tokens[start:start + count])[-length:]
                                conv[slot] = spec_window[count - 1:count - 1 + length]
                                assert conv[slot] == expected_history
                        replay_ids.extend((ids, [0] * (width + 1)))
                    replay_offsets.append(starts[-1])
                    assert run_kernel(tokens, replay_offsets, replay_ids, width, state) == (
                        expected_outputs
                    )
                    assert state == expected
                    cases += 1
    print(f"FI_GDN_REPLAY CPU index simulation passed ({cases} rounds)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="run the CPU index check")
    if parser.parse_args().simulate:
        simulate()
        return
    spec = importlib.util.find_spec("vllm")
    if spec is None or spec.origin is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found; run with the VM's venv Python")
    root = Path(spec.origin).resolve().parent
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
        sys.exit(f"FI_GDN_REPLAY patch failed: {exc}")
