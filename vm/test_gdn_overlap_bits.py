#!/usr/bin/env python3
"""Deferred CUDA gate for the installed fused GDN overlap overlay."""

import argparse
from itertools import accumulate
import os
import random
from time import perf_counter
from types import SimpleNamespace


def run(args):
    os.environ["FI_GDN_REPLAY_CHECK"] = "0"
    import numpy as np
    import torch

    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.third_party.flash_linear_attention.ops.fi_gdn_fused import replay_verify
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import _FiGDNFused

    device = torch.device("cuda")
    width, heads, value_heads, dim = 8, 16, 32, 128
    history, block_size = 3, 64

    def ints(values):
        return torch.tensor(values, device=device, dtype=torch.int32)

    def bits_equal(left, right, label):
        integer = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[left.dtype]
        assert torch.equal(left.view(integer), right.view(integer)), label

    def check(batch, prefix, graphs):
        rng = random.Random(32769 + batch)
        torch.manual_seed(71)
        num_slots = 2 * batch + 1
        max_tokens = batch * width
        a_log = torch.randn(value_heads, device=device) * 0.3
        bias = torch.randn_like(a_log)
        gdn_seed = torch.randn(num_slots, value_heads, dim, dim, device=device) * 0.125
        gdn_seed[1:, 0, 0, :4] = -0.0
        conv_seed = torch.randn(num_slots, (2 * heads + value_heads) * dim,
                                history + width - 1, device=device, dtype=torch.bfloat16)
        input_shapes = [(1, max_tokens, heads, dim)] * 2
        input_shapes += [(1, max_tokens, value_heads, dim)]
        input_shapes += [(max_tokens, value_heads)] * 2
        draft_matrix = torch.randn(args.draft_dim, args.draft_dim, device=device,
                                   dtype=torch.bfloat16)
        scheduled = SimpleNamespace(
            finished_req_ids=set(), preempted_req_ids=set(), new_block_ids_to_zero=[],
            kv_cache_block_copies=[], scheduled_new_reqs=[], total_num_scheduled_tokens=batch,
            num_scheduled_tokens=dict.fromkeys(range(batch), width),
        )
        group = SimpleNamespace(layer_names=["gdn"], metadata_builders=[object()])
        tables = ints([[i + batch + 1, i + 1] for i in range(batch)])
        cache = SimpleNamespace(num_blocks=num_slots, kv_cache_groups=[group])
        table_wrappers = SimpleNamespace(block_tables=[SimpleNamespace(gpu=tables)])
        draft_counts = torch.zeros(batch, dtype=torch.int32)
        slot_rows = torch.arange(1, batch + 1, device=device)
        identity = tuple(range(batch))

        class Target:
            def __init__(self, side):
                self.state = gdn_seed.clone()
                self.conv = conv_seed.clone()
                conv_view = self.conv if is_conv_state_dim_first() else self.conv.transpose(-1, -2)
                self.layer = SimpleNamespace(
                    fi_gdn_fused=True, kv_cache=(conv_view, self.state),
                    _fi_fused_replay=self.replay, conv_kernel_size=history + 1,
                )
                self.worker = _FiGDNFused({"gdn": self.layer}, width, prefix, 1)
                self.worker.bind_cache(cache, table_wrappers, device)
                # Stall side-stream commits during the bit checks so that a
                # missing join reads stale state instead of passing by timing.
                self.side_delay = args.side_delay_cycles if side else 0
                if side:
                    self.worker.enable_overlap(device)
                self.inputs = tuple(torch.zeros(shape, device=device, dtype=torch.bfloat16)
                                    for shape in input_shapes)
                self.old = tuple(torch.zeros_like(tensor) for tensor in self.inputs[1:])
                self.meta = object.__new__(GDNAttentionMetadata)
                self.meta.num_spec_decodes = batch
                self.meta.spec_state_indices_tensor = ints([[0, slot] for slot in range(1, batch + 1)])
                self.meta.spec_query_start_loc = ints(list(range(0, max_tokens + 1, width)))
                self.worker.active_rows.fill_(batch)
                self.output = self.verify()
                self.graph = None
                if graphs:
                    self.graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph):
                        self.output = self.verify()

            def replay(self, slots, current=None, offsets=None):
                ledger, active = self.layer._fi_fused_group
                if (self.side_delay and current is None
                        and torch.cuda.current_stream() == self.worker._fi_overlap_stream):
                    torch.cuda._sleep(self.side_delay)
                return replay_verify(a_log, bias, self.old, current, self.state, ledger,
                                     slots, offsets, active, 1.5, prefix=prefix)

            def verify(self):
                out = self.replay(self.meta.spec_state_indices_tensor[:, -1], self.inputs,
                                  self.meta.spec_query_start_loc)
                for dest, src in zip(self.old, self.inputs[1:]):
                    dest.copy_(src)
                return out

            def forward(self, step):
                order, lengths, accepts, start, offsets, slots, inputs, conv_tail, *_ = step
                self.worker.before_execute(scheduled, False)
                if prefix:
                    data = SimpleNamespace(
                        req_ids=order, num_computed_tokens_np=np.asarray(start),
                        num_scheduled_tokens=np.asarray(lengths),
                        is_prefilling_np=np.zeros(batch, dtype=bool),
                    )
                    self.worker.before_precopy(data, block_size)
                self.worker.record_step({"gdn": self.meta}, [[group]], draft_counts, False, order)
                self.meta.spec_state_indices_tensor.copy_(slots)
                self.meta.spec_query_start_loc.copy_(offsets)
                for dest, src in zip(self.inputs, inputs):
                    dest.copy_(src)
                # Emulate the speculative conv's appended window for each physical slot.
                self.conv[slot_rows, :, history:] = conv_tail
                if self.graph is None:
                    self.output = self.verify()
                else:
                    self.graph.replay()
                return self.output[:, :sum(lengths)]

            def commit(self, step):
                *_, mapping, rejected, sampled, computed = step
                self.worker.commit_step(mapping, rejected, sampled, computed, block_size)

            def reset(self):
                self.worker.flush()
                self.state.copy_(gdn_seed)
                self.conv.copy_(conv_seed)

        def make_step(i, crossing=False):
            order = list(identity)
            rng.shuffle(order)
            lengths = [rng.randint(1, width) for _ in order]
            accepts = [rng.randint(0, n) for n in lengths]
            # Force the extremes as well as random intermediate accept counts.
            accepts[0] = (0, 1, lengths[0])[i % 3]
            if crossing:
                lengths[0] = width
                accepts[0] = 1 if i % 2 else 3
            start = [block_size - 1 if crossing else block_size + 12] * batch
            computed = [0] * batch
            for req, pos, keep in zip(order, start, accepts):
                computed[req] = pos + keep
            offsets = ints(list(accumulate(lengths, initial=0)))
            slots = ints([[0, req + 1] for req in order])
            inputs = tuple(torch.randn(shape, device=device, dtype=torch.bfloat16)
                           for shape in input_shapes)
            conv_tail = torch.randn_like(conv_seed[1:batch + 1, :, history:])
            return (order, lengths, accepts, start, offsets, slots, inputs, conv_tail,
                    ints(order), ints([n - a for n, a in zip(lengths, accepts)]),
                    ints(accepts), ints(computed))

        baseline, overlap = Target(False), Target(True)
        for i in range(args.rounds):
            crossing = prefix and i % 7 == 3
            step = make_step(i, crossing)
            left = baseline.forward(step)
            right = overlap.forward(step)
            label = f"C={batch} prefix={prefix} graph={graphs} round={i}"
            bits_equal(left, right, label + " verify")
            bits_equal(baseline.state, overlap.state, label + " recurrent")
            bits_equal(baseline.conv, overlap.conv, label + " conv")
            baseline.commit(step)
            overlap.commit(step)
            assert overlap.worker._fi_overlap_inflight == (not crossing)
            bits_equal(baseline.conv, overlap.conv, label + " committed conv")
            if crossing:
                # Exercise a restore from the page saved by the real prefix kernels.
                bits_equal(baseline.state, overlap.state, label + " checkpoint")
                live = step[0][0] + 1
                checkpoint = live + batch
                if step[2][0] == 1:  # The accepted prefix ends exactly on the boundary.
                    bits_equal(overlap.state[live], overlap.state[checkpoint],
                               label + " boundary recurrent")
                    bits_equal(overlap.conv[live, :, :history],
                               overlap.conv[checkpoint, :, :history], label + " boundary conv")
                for target in (baseline, overlap):
                    target.state[live].copy_(target.state[checkpoint])
                    target.conv[live].copy_(target.conv[checkpoint])
            elif i % 11 == 5:
                scheduled.preempted_req_ids = {step[0][0]}
                baseline.worker.before_execute(scheduled, False)
                overlap.worker.before_execute(scheduled, False)
                assert not overlap.worker._fi_overlap_inflight
                bits_equal(baseline.state, overlap.state, label + " preempted state")
                slot = step[0][0] + 1
                for target in (baseline, overlap):
                    target.state[slot].zero_()
                    target.conv[slot].zero_()
                scheduled.preempted_req_ids.clear()
        baseline.worker.flush()
        overlap.worker.flush()
        bits_equal(baseline.state, overlap.state, "final recurrent state")
        bits_equal(baseline.conv, overlap.conv, "final conv state")
        print(f"PASS GPU GDN overlap C={batch} prefix={prefix} graph={graphs} ({args.rounds} rounds)")

        if prefix:
            return
        # Reuse the same preallocated inputs in both timed runs. The synthetic
        # drafter reads only its own weights and scratch and can also be replayed.
        draft_result = torch.empty_like(draft_matrix)

        def draft():
            for _ in range(args.draft_iters):
                torch.mm(draft_matrix, draft_matrix, out=draft_result)

        draft()
        draft_graph = None
        if graphs:
            draft_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(draft_graph):
                draft()
        steps = [make_step(i) for i in range(3)]

        def timed(target):
            target.reset()
            for i in range(6):
                step = steps[i % len(steps)]
                target.forward(step)
                target.commit(step)
                if draft_graph is None:
                    draft()
                else:
                    draft_graph.replay()
            target.reset()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            wall = perf_counter()
            start.record()
            for i in range(args.steps):
                step = steps[i % len(steps)]
                target.forward(step)
                target.commit(step)
                if draft_graph is None:
                    draft()
                else:
                    draft_graph.replay()
            target.worker.flush()
            stop.record()
            stop.synchronize()
            return (1000 * start.elapsed_time(stop) / args.steps,
                    1e6 * (perf_counter() - wall) / args.steps)

        overlap.side_delay = 0
        for label, target in (("fused", baseline), ("overlap", overlap)):
            gpu, wall = timed(target)
            print(f"C={batch} graph={graphs} {label}: GPU {gpu:.1f} us/step, "
                  f"wall {wall:.1f} us/step with synthetic draft")

    for batch in (1, 8, 32):
        for graphs in (False, True):
            check(batch, False, graphs)
            check(batch, True, graphs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=28)
    parser.add_argument("--steps", type=int, default=50, help="timed steps per arm")
    parser.add_argument("--draft-dim", type=int, default=1536)
    parser.add_argument("--draft-iters", type=int, default=4)
    parser.add_argument("--side-delay-cycles", type=int, default=2_000_000,
                        help="GPU sleep before each side-stream commit in the bit checks")
    args = parser.parse_args()
    if min(args.rounds, args.steps, args.draft_dim, args.draft_iters) < 1:
        parser.error("all counts and dimensions must be positive")
    if args.side_delay_cycles < 0:
        parser.error("--side-delay-cycles must be non-negative")
    run(args)


if __name__ == "__main__":
    main()
