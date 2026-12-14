#!/usr/bin/env python3
"""Stage 0: compare the patched vLLM CUDA replay kernels with Triton snapshots."""

from itertools import accumulate
import sys
import traceback
from types import SimpleNamespace


def run_case(torch, k, capture):
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.models.qwen4_exp.common.ops.ple import ple_conv
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update,
    )
    from vllm.triton_utils import triton
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import (
        _fi_compact_conv_kernel,
        _fi_replay_plan_kernel,
    )

    width = k + 1
    live_rows = width + 1  # One row at each width, plus a zero-sampled prompt tail.
    rows = live_rows + 2  # One NULL row with tokens and one empty graph-padding row.
    live_tokens = sum(range(1, width + 1)) + 1
    tokens = live_tokens + 2 + 2  # Two NULL-row tokens and two unused token positions.
    mode = "graph" if capture else "eager"
    context = f"k={k} {mode}"
    heads, value_heads, head_dim = 16, 32, 128
    qkv_channels = (2 * heads + value_heads) * head_dim
    conv_kernel, ple_dilation, ple_channels = 4, 3, 537
    gdn_history = conv_kernel - 1
    ple_history = gdn_history * ple_dilation
    dtype = torch.bfloat16
    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(31415 + k)

    def ints(values):
        return torch.tensor(values, dtype=torch.int32, device=device)

    def normal(*shape, tensor_dtype=dtype):
        return torch.randn(shape, dtype=tensor_dtype, device=device, generator=rng)

    def same_bits(label, actual, expected):
        int_dtype = {
            torch.float32: torch.int32,
            torch.bfloat16: torch.int16,
            torch.int32: torch.int32,
        }[expected.dtype]
        a = actual.contiguous().view(int_dtype)
        b = expected.contiguous().view(int_dtype)
        if not torch.equal(a, b):
            differences = torch.count_nonzero(a != b).item()
            raise AssertionError(
                f"{context}: {label}: {differences} differing elements"
            )

    replay_indices = torch.zeros((rows, width + 1), dtype=torch.int32, device=device)
    replay_slots = replay_indices[:, -1]
    replay_slots[:live_rows] = ints(range(1, live_rows + 1))
    ple_slots = replay_slots.contiguous()
    snapshot_indices = torch.zeros((rows, width), dtype=torch.int32, device=device)
    snapshot_indices[:live_rows] = ints(range(1, live_rows * width + 1)).view(-1, width)
    snapshot_slots = snapshot_indices[:, 0]
    live_indices = torch.arange(live_rows, device=device)
    snapshot_start = torch.cat((ints([0]), snapshot_slots[:live_rows])).long()

    replay_state = normal(
        live_rows + 1, value_heads, head_dim, head_dim, tensor_dtype=torch.float32
    )
    snapshot_state = normal(
        live_rows * width + 1,
        value_heads,
        head_dim,
        head_dim,
        tensor_dtype=torch.float32,
    )
    snapshot_state.index_copy_(0, snapshot_start, replay_state)

    def conv_caches(history, channels, leading=0):
        # Store window-major with a strided [slot, channel, window] view.
        replay = normal(live_rows + 1, leading + history + k, channels).transpose(1, 2)
        stock = normal(
            live_rows * width + 1, leading + history + k, channels
        ).transpose(1, 2)
        stock.index_copy_(0, snapshot_start, replay)
        return stock, replay

    snapshot_gdn, replay_gdn = conv_caches(gdn_history, qkv_channels)
    snapshot_ple_cache, replay_ple_cache = conv_caches(
        ple_history, ple_channels, leading=2
    )
    snapshot_ple = snapshot_ple_cache[..., -(ple_history + k) :]
    replay_ple = replay_ple_cache[..., -(ple_history + k) :]
    caches = (
        snapshot_state,
        replay_state,
        snapshot_gdn,
        replay_gdn,
        snapshot_ple_cache,
        replay_ple_cache,
    )
    initial_caches = tuple(cache.clone() for cache in caches)

    ones = ints([1] * rows)
    snapshot_load = ones.clone()
    verify_load = ints([width + 1] * rows)
    commit_load = ints([width + 1] * (2 * rows))
    offsets = ints([0] * (rows + 1))
    commit_offsets = ints([0] * (2 * rows + 1))
    commit_indices = replay_indices.new_empty((2 * rows, width + 1))
    sampler_rows = torch.arange(0, 2 * rows, 2, dtype=torch.int64, device=device)
    idx_mapping = ints([-1] * (2 * rows))
    idx_mapping[sampler_rows[:-1]] = ints(range(rows - 1))
    num_sampled = ints([0] * (2 * rows))
    num_rejected = torch.zeros_like(num_sampled)
    mismatch_flags = torch.zeros_like(ones)
    gdn_advances = torch.empty_like(ones)
    ple_advances = torch.empty_like(ones)

    gdn_input = normal(tokens, qkv_channels)
    gdn_weight = normal(qkv_channels, conv_kernel)
    ple_input = normal(tokens, ple_channels)
    ple_residual = normal(tokens, ple_channels)
    ple_weight = normal(ple_channels, conv_kernel)
    a, b = normal(tokens, value_heads), normal(tokens, value_heads)
    record = SimpleNamespace(
        A_log=normal(value_heads, tensor_dtype=torch.float32),
        dt_bias=normal(value_heads),
        beta_scale=2.0,
        kv_cache=(replay_gdn, replay_state),
        _fi_replay_qkv=tuple(
            normal(1, tokens, h, head_dim) for h in (heads, heads, value_heads)
        ),
        _fi_replay_ab=(torch.empty_like(a), torch.empty_like(b)),
    )

    def set_round(round_index):
        # Rotate the widths among the same requests. Cycle through rejection,
        # full acceptance and an interior acceptance when the width permits it.
        lengths = [(row + round_index) % width + 1 for row in range(width)]
        counts = [
            (1, length, 1 + (length - 1) // 2)[(row + round_index * 2) % 3]
            for row, length in enumerate(lengths)
        ]
        offsets.copy_(ints(list(accumulate([*lengths, 1, 2, 0], initial=0))))
        num_sampled[sampler_rows] = ints([*counts, 0, 0, 0])
        num_rejected[sampler_rows] = ints(
            [length - count for length, count in zip(lengths, counts)] + [0, 0, 0]
        )
        for tensor in (gdn_input, ple_input, ple_residual, a, b):
            tensor.normal_(generator=rng)
        return ints([*counts, 1, 0, 0])

    def verify(*, replay):
        gdn = replay_gdn if replay else snapshot_gdn
        ple = replay_ple if replay else snapshot_ple
        indices = replay_indices if replay else snapshot_indices
        gdn_slots = replay_slots if replay else snapshot_slots
        conv_load = ones if replay else snapshot_load
        gdn_out = causal_conv1d_update(
            gdn_input.clone(),
            gdn,
            gdn_weight,
            activation="silu",
            conv_state_indices=gdn_slots,
            num_accepted_tokens=conv_load,
            query_start_loc=offsets,
            max_query_len=width,
        )
        ple_out = ple_residual.clone()
        ple_conv(
            ple_input,
            ple_out,
            ple,
            ple_weight,
            ple_slots if replay else snapshot_slots,
            None,
            mode="spec",
            dilation=ple_dilation,
            query_start_loc=offsets,
            num_accepted_tokens=conv_load,
            spec_query_len=width,
        )
        q, key, v = (
            x.reshape(1, tokens, h, head_dim)
            for x, h in zip(
                gdn_out.split(
                    (heads * head_dim, heads * head_dim, value_heads * head_dim), dim=-1
                ),
                (heads, heads, value_heads),
            )
        )
        inputs = (q, key, v, a, b)
        if replay:
            inputs = QwenGatedDeltaNetAttention._fi_record_verify_inputs(
                record, *inputs
            )
        q, key, v, gate_a, gate_b = inputs
        gdn_verify, _ = fused_sigmoid_gating_delta_rule_update(
            A_log=record.A_log,
            a=gate_a,
            b=gate_b,
            dt_bias=record.dt_bias,
            q=q,
            k=key,
            v=v,
            initial_state=replay_state if replay else snapshot_state,
            cu_seqlens=offsets,
            ssm_state_indices=indices,
            num_accepted_tokens=verify_load if replay else snapshot_load,
            use_qk_l2norm_in_kernel=True,
            beta_scale=record.beta_scale,
        )
        return gdn_verify, gdn_out, ple_out

    def verify_both():
        return verify(replay=False), verify(replay=True)

    def plan(slots, advances, output_offsets, output_indices, *, check_counts):
        _fi_replay_plan_kernel[(rows,)](
            sampler_rows,
            idx_mapping,
            num_rejected,
            offsets,
            slots,
            advances,
            output_offsets,
            output_indices,
            rows,
            SLOT_STRIDE=slots.stride(0),
            WIDTH=width,
            BLOCK_COL=triton.next_power_of_2(width + 1),
            num_sampled=num_sampled if check_counts else None,
            mismatch_flags=mismatch_flags if check_counts else None,
        )

    def compact(state, slots, advances, history):
        _fi_compact_conv_kernel[(rows, triton.cdiv(state.size(1), 128))](
            state,
            slots,
            advances,
            slots.stride(0),
            *state.stride(),
            state.size(1),
            history,
            triton.next_power_of_2(history),
            128,
        )

    def snapshot_window(state, columns, history):
        slots = snapshot_slots[:live_rows].long()
        indices = columns[:, None, None] + torch.arange(history, device=device)
        return state[slots].gather(2, indices.expand(-1, state.size(1), -1))

    graph = None
    if capture:
        set_round(0)
        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            verify_both()
        torch.cuda.current_stream().wait_stream(warmup)
        for cache, initial in zip(caches, initial_caches):
            cache.copy_(initial)
        graph = torch.cuda.CUDAGraph()
        # Capture both forwards once. Each replay reads updated metadata at
        # fixed addresses. Commit stays outside the graph as in the worker.
        with torch.cuda.graph(graph):
            snapshot_outputs, replay_outputs = verify_both()

    for round_index in range(3):
        context = f"k={k} {mode} round={round_index + 1}"
        counts = set_round(round_index)
        before_verify = replay_state.clone()
        if graph is None:
            snapshot_outputs, replay_outputs = verify_both()
        else:
            graph.replay()
        same_bits("verify preserved recurrent state", replay_state, before_verify)
        # The recurrent kernel leaves output for null and padded tokens unwritten.
        same_bits(
            "recurrent verify outputs",
            replay_outputs[0][:, :live_tokens],
            snapshot_outputs[0][:, :live_tokens],
        )
        same_bits("GDN convolution outputs", replay_outputs[1], snapshot_outputs[1])
        same_bits("PLE convolution outputs", replay_outputs[2], snapshot_outputs[2])

        mismatch_flags.zero_()
        check_counts = round_index != 1
        plan(
            replay_slots,
            gdn_advances,
            commit_offsets,
            commit_indices,
            check_counts=check_counts,
        )
        plan(ple_slots, ple_advances, None, None, check_counts=check_counts)
        same_bits("GDN planner advances", gdn_advances, counts)
        same_bits("PLE planner advances", ple_advances, counts)
        if mismatch_flags.any().item():
            raise AssertionError(
                f"{context}: replay count differs from max(num_sampled, 1)"
            )
        QwenGatedDeltaNetAttention._fi_commit_replay(
            record,
            tokens,
            commit_offsets,
            commit_indices,
            commit_load,
        )
        compact(replay_gdn, replay_slots, gdn_advances, gdn_history)
        compact(replay_ple, ple_slots, ple_advances, ple_history)

        columns = counts[:live_rows].long() - 1
        selected = snapshot_indices[live_indices, columns].long()
        same_bits(
            "committed FP32 recurrent state", replay_state[1:], snapshot_state[selected]
        )
        same_bits(
            "committed GDN history",
            replay_gdn[1:, :, :gdn_history],
            snapshot_window(snapshot_gdn, columns, gdn_history),
        )
        same_bits(
            "committed PLE history",
            replay_ple[1:, :, :ple_history],
            snapshot_window(snapshot_ple, columns, ple_history),
        )
        for cache, initial in zip(caches, initial_caches):
            same_bits("NULL slot", cache[0], initial[0])
        same_bits(
            "PLE columns outside the replay view",
            replay_ple_cache[..., :2],
            initial_caches[-1][..., :2],
        )
        # Stock loads the selected column and leaves its window at this offset.
        snapshot_load.copy_(counts.clamp_min(1))

    # A bad sampler count should flag the live row, but ignore the NULL and
    # padded rows even if their sampler counts are also inconsistent.
    num_sampled[sampler_rows[[0, -2, -1]]] = width + 1
    mismatch_flags.zero_()
    plan(replay_slots, gdn_advances, commit_offsets, commit_indices, check_counts=True)
    same_bits("debug mismatch detection", mismatch_flags, ints([1] + [0] * (rows - 1)))

    print(f"PASS k={k} {mode} (3 rounds)", flush=True)


def main():
    import torch

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("run with the patched vLLM venv Python on the NVIDIA VM")
    with torch.no_grad():
        for capture in (False, True):
            for k in (1, 3, 4, 7):
                run_case(torch, k, capture)
    print("PASS GDN replay Stage 0", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        sys.exit(f"FAIL GDN replay Stage 0: {exc}")
