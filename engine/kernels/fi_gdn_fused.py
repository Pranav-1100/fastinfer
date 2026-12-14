# SPDX-License-Identifier: Apache-2.0
# Recurrence adapted from vLLM's fused_sigmoid_gating.py, which incorporates
# MIT-licensed flash-linear-attention code (Copyright 2023-2025, Songlin Yang,
# Yu Zhang).
"""Single-bank FP32 replay and verification for Qwen4 GDN."""

from vllm.triton_utils import tl, triton


@triton.jit
def _advance(
    h, key, value, a, b, A_log, dt_bias, mask_k, mask_v,
    softplus_beta, threshold, beta_scale: tl.constexpr,
):
    # Keep the stock GDN arithmetic and reduction axes. The launcher also
    # matches its BK/BV, warps and stages and leaves FP contraction enabled.
    k = tl.load(key, mask_k, other=0).to(tl.float32)
    v = tl.load(value, mask_v, other=0).to(tl.float32)
    b_b = tl.load(b).to(tl.float32)
    x = tl.load(a).to(tl.float32) + tl.load(dt_bias).to(tl.float32)
    softplus_x = tl.where(
        softplus_beta * x <= threshold,
        (1 / softplus_beta) * tl.log(1 + tl.exp(softplus_beta * x)),
        x,
    )
    g = -tl.exp(tl.load(A_log).to(tl.float32)) * softplus_x
    beta = tl.sigmoid(b_b)
    if beta_scale != 1.0:
        beta *= beta_scale
    k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
    h *= tl.exp(g)
    v -= tl.sum(h * k[None, :], 1)
    v *= beta
    h += v[:, None] * k[None, :]
    return h


@triton.jit
def _load_streaming(ptr, mask):
    return tl.inline_asm_elementwise(
        asm="""{
            .reg .pred valid;
            setp.ne.u32 valid, $2, 0;
            mov.b32 $0, 0;
            @valid ld.global.cs.b32 $0, [$1];
        }""",
        constraints="=r,l,r",
        args=[ptr, mask.to(tl.int32)],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.float32, bitcast=True)


@triton.jit
def _replay_verify(
    A_log, dt_bias, old_k, old_v, old_a, old_b, q, k, v, a, b, out,
    state, pending, slots, offsets, active_rows, scale, softplus_beta, threshold,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BK: tl.constexpr, BV: tl.constexpr, STATE_STRIDE: tl.constexpr,
    SLOT_STRIDE: tl.constexpr, BETA_SCALE: tl.constexpr,
    FLUSH: tl.constexpr, PREFIX: tl.constexpr,
):
    tile, row_head = tl.program_id(1), tl.program_id(2)
    row, hv = row_head // HV, row_head % HV
    head = hv // (HV // H)
    slot = tl.load(slots + row * SLOT_STRIDE).to(tl.int64)
    if slot <= 0:
        return

    if not FLUSH:
        start = tl.load(offsets + row).to(tl.int64)
        end = tl.load(offsets + row + 1).to(tl.int64)
        if start == end:
            return

    # The low four bits hold zero to eight accepted inputs. The remainder
    # locates that prefix in the previous forward's packed record buffer.
    record = tl.load(pending + slot)
    count = record % 16
    if FLUSH:
        if count == 0:
            return
        if PREFIX:
            checkpoint = tl.load(slots + row * SLOT_STRIDE + 1).to(tl.int64)
            checkpoint_count = tl.load(slots + row * SLOT_STRIDE + 2)

    col = tl.program_id(0) * BK + tl.arange(0, BK)
    val = tile * BV + tl.arange(0, BV)
    mask_k = col < K
    mask_v = val < V
    mask_h = mask_v[:, None] & mask_k[None, :]
    state_tile = state + hv * V * K + val[:, None] * K + col[None, :]
    state_ptr = state_tile + slot * STATE_STRIDE
    h = tl.zeros([BV, BK], tl.float32)
    if tl.load(active_rows) >= 32:
        h += _load_streaming(state_ptr, mask_h)
    else:
        h += tl.load(state_ptr, mask_h, other=0).to(tl.float32)

    if count > 0:
        old_start = (record // 16).to(tl.int64)
        for token in range(old_start, old_start + count):
            h = _advance(
                h, old_k + (token * H + head) * K + col,
                old_v + (token * HV + hv) * V + val, old_a + token * HV + hv,
                old_b + token * HV + hv, A_log + hv, dt_bias + hv,
                mask_k, mask_v, softplus_beta, threshold, BETA_SCALE,
            )
            if FLUSH and PREFIX:
                if checkpoint > 0 and token - old_start + 1 == checkpoint_count:
                    tl.store(state_tile + checkpoint * STATE_STRIDE, h, mask_h)
        tl.store(state_ptr, h, mask_h)
        if not FLUSH:
            # Stock verify initializes its registers with +0 plus the reloaded
            # FP32 state. Preserve that boundary in the register-only path.
            h = tl.zeros([BV, BK], tl.float32) + h

    if not FLUSH:
        # No speculative SSM output pointer. Only the previous accepted prefix
        # above can publish a recurrent state.
        for token in range(start, end):
            b_q = tl.load(q + (token * H + head) * K + col, mask_k, other=0)
            b_q = b_q.to(tl.float32)
            b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6)
            b_q = b_q * scale
            h = _advance(
                h, k + (token * H + head) * K + col,
                v + (token * HV + hv) * V + val, a + token * HV + hv,
                b + token * HV + hv, A_log + hv, dt_bias + hv,
                mask_k, mask_v, softplus_beta, threshold, BETA_SCALE,
            )
            b_o = tl.sum(h * b_q[None, :], 1)
            tl.store(out + (token * HV + hv) * V + val, b_o.to(out.dtype.element_ty), mask_v)


def replay_verify(A_log, dt_bias, old, current, state, pending, slots, offsets,
                  active_rows, beta_scale, *, prefix=False):
    """Run fused verify, or replay the pending rows for a lifecycle flush."""
    old_k, old_v, old_a, old_b = old
    _, _, heads, key_dim = old_k.shape
    value_heads, value_dim = old_v.shape[2:]
    bk = triton.next_power_of_2(key_dim)
    bv = min(triton.next_power_of_2(value_dim), 32)
    if current is None:
        q = k = v = a = b = out = None
        rows = slots.size(0)
    else:
        q, k, v, a, b = (tensor.contiguous() for tensor in current)
        out = q.new_empty(v.shape)
        rows = offsets.numel() - 1
    _replay_verify[(1, triton.cdiv(value_dim, bv), rows * value_heads)](
        A_log, dt_bias, old_k, old_v, old_a, old_b, q, k, v, a, b, out,
        state, pending, slots, offsets, active_rows, key_dim ** -0.5, 1.0, 20.0,
        heads, value_heads, key_dim, value_dim, bk, bv, state.stride(0),
        slots.stride(0), beta_scale, current is None, prefix,
        num_warps=4, num_stages=3,
    )
    return out


@triton.jit
def plan_pending(
    sampler_rows, idx_mapping, rejected, offsets, slots, advances,
    pending, flush_rows, after_computed, block_table, sampled, mismatch_flags,
    SLOT_STRIDE: tl.constexpr, TABLE_STRIDE: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    batch_row = tl.load(sampler_rows + row)
    request = tl.load(idx_mapping + batch_row)
    slot = tl.load(slots + row * SLOT_STRIDE)
    start = tl.load(offsets + row)
    end = tl.load(offsets + row + 1)
    count = tl.minimum(tl.maximum(end - start - tl.load(rejected + batch_row), 0),
                       end - start)
    live = (request >= 0) & (slot > 0) & (start < end)
    count = tl.where(live, count, 0)
    tl.store(advances + row, count)
    if mismatch_flags is not None:
        if live & (count != tl.maximum(tl.load(sampled + batch_row), 1)):
            tl.store(mismatch_flags + row, 1)
    checkpoint = 0
    checkpoint_count = 0
    if BLOCK_SIZE > 0:
        after = tl.load(after_computed + request, live, other=0)
        boundary = (after // BLOCK_SIZE) * BLOCK_SIZE
        checkpoint_count = boundary - (after - count)
        dst = tl.load(
            block_table + request.to(tl.int64) * TABLE_STRIDE + boundary // BLOCK_SIZE - 1,
            live & (checkpoint_count > 0), other=0,
        )
        checkpoint = tl.where(dst != slot, dst, 0)
    if pending is not None:
        tl.store(pending + slot, start * 16 + count, count > 0)
        tl.store(flush_rows + row * 3, tl.where(count > 0, slot, 0))
        tl.store(flush_rows + row * 3 + 1, checkpoint)
        tl.store(flush_rows + row * 3 + 2, checkpoint_count)
    elif flush_rows is not None:
        tl.store(flush_rows + row * 3 + 1, checkpoint)
        tl.store(flush_rows + row * 3 + 2, checkpoint_count)


@triton.jit
def compact_prefix_conv(
    state, slots, advances, checkpoints,
    SLOT_STRIDE: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
    S2: tl.constexpr, CHANNELS: tl.constexpr, HISTORY: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_C: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    count = tl.load(advances + row)
    if count <= 0:
        return
    slot = tl.load(slots + row * SLOT_STRIDE).to(tl.int64)
    checkpoint = tl.load(checkpoints + row * 3 + 1).to(tl.int64)
    channel = tile * BLOCK_C + tl.arange(0, BLOCK_C)
    col = tl.arange(0, BLOCK_H)
    tile_ptr = state + channel[:, None] * S1 + col[None, :] * S2
    src = tile_ptr + slot * S0
    valid = (channel[:, None] < CHANNELS) & (col[None, :] < HISTORY)
    if checkpoint > 0:
        boundary_count = tl.load(checkpoints + row * 3 + 2)
        boundary_history = tl.load(src + (boundary_count - 1) * S2, valid, other=0)
        tl.store(tile_ptr + checkpoint * S0, boundary_history, valid)
    if count > 1:
        history = tl.load(src + (count - 1) * S2, valid, other=0)
        tl.debug_barrier()
        tl.store(src, history, valid)
