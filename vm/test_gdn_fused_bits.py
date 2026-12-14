#!/usr/bin/env python3
"""CPU recurrence/lifecycle checks and optional VM CUDA parity and timings."""

import argparse
from itertools import accumulate
import math
import os
from pathlib import Path
import py_compile
import random
import struct
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def fp32_bits(matrix):
    return b"".join(struct.pack("<f", value) for row in matrix for value in row)


def dot(left, right):
    result = 0.0
    for x, y in zip(left, right):
        result = f32(result + f32(x * y))
    return result


def norm(vector):
    inv = f32(1 / math.sqrt(f32(dot(vector, vector) + 1e-6)))
    return tuple(f32(x * inv) for x in vector)


def advance(state, inputs):
    """Scalar FP32 reference with explicit rounding at each operation."""
    q, k, v, a, b = inputs
    k = norm(k)
    q = tuple(f32(x * 0.5) for x in norm(q))
    x = f32(a + 0.125)
    softplus = x if x > 20 else f32(math.log(f32(1 + f32(math.exp(x)))))
    decay = f32(math.exp(-softplus))
    beta = f32(1 / f32(1 + f32(math.exp(-b))))
    updated = []
    for row, value in zip(state, v):
        decayed = tuple(f32(entry * decay) for entry in row)
        residual = f32(f32(value - dot(decayed, k)) * beta)
        updated.append(tuple(f32(entry + f32(residual * key)) for entry, key in zip(decayed, k)))
    return tuple(updated), tuple(dot(row, q) for row in updated)


def scan(state, tokens):
    outputs = []
    for inputs in tokens:
        state, output = advance(state, inputs)
        outputs.append(output)
    return state, outputs


def reload_state(state):
    return [tuple(f32(0.0 + value) for value in row) for row in state]


def random_tokens(rng, width):
    def vector(size):
        return tuple(f32(rng.uniform(-1, 1)) for _ in range(size))

    return [(*[vector(size) for size in (4, 4, 2)], *vector(2)) for _ in range(width)]


def cpu_test():
    rng = random.Random(0xF5ED)
    initial = ((-0.0, 0.0, 0.25, -0.5), (0.0, 0.5, -0.25, -0.0))
    rounds = flushes = checkpoints = 0
    for k in range(1, 8):
        old = {}
        fused = {}
        pending = {}
        positions = {}
        for _ in range(900):
            rounds += 1
            residents = list(range(1, 1 + rng.randint(1, 12)))
            rng.shuffle(residents)
            # Admission, preemption, ordinary decode and state export can
            # all force the worker to drain before changing ownership.
            retired = set(old) - set(residents)
            reuse = set(rng.sample(residents, rng.randrange(len(residents) + 1))) if rng.random() < 0.12 else set()
            export = rng.random() < 0.13 or bool(retired or reuse)
            if export:
                for slot, accepted in pending.items():
                    fused[slot], _ = scan(reload_state(fused[slot]), accepted)
                pending.clear()
                for slot in old:
                    assert fp32_bits(old[slot]) == fp32_bits(fused[slot])
                flushes += 1
            for slot in retired | reuse:
                old.pop(slot, None)
                fused.pop(slot, None)
                positions.pop(slot, None)
            for slot in residents:
                state, before = old.get(slot, initial), positions.get(slot, 0)
                tokens = random_tokens(rng, rng.randint(1, k + 1))
                count = rng.randint(0, len(tokens))
                _, old_output = scan(reload_state(state), tokens)
                old[slot] = scan(reload_state(state), tokens[:count])[0] if count else state

                held = fused.get(slot, initial)
                previous = pending.pop(slot, ())
                if previous:
                    held, _ = scan(reload_state(held), previous)
                assert fp32_bits(held) == fp32_bits(state)
                fused[slot] = held
                _, fused_output = scan(reload_state(held), tokens)
                assert fp32_bits(old_output) == fp32_bits(fused_output)

                after = before + count
                boundary_count = after // 16 * 16 - before
                if boundary_count > 0:
                    # Model the boundary write and the live write from one
                    # scan. The accepted prefix can extend past the boundary.
                    expected = scan(reload_state(state), tokens[:boundary_count])[0]
                    partial = reload_state(held)
                    for i, token in enumerate(tokens[:count], 1):
                        partial, _ = advance(partial, token)
                        if i == boundary_count:
                            assert fp32_bits(partial) == fp32_bits(expected)
                    fused[slot] = partial
                    assert fp32_bits(fused[slot]) == fp32_bits(old[slot])
                    checkpoints += 1
                elif count:
                    pending[slot] = tokens[:count]
                positions[slot] = after
        for slot, accepted in pending.items():
            fused[slot], _ = scan(reload_state(fused[slot]), accepted)
        assert all(fp32_bits(old[slot]) == fp32_bits(fused[slot]) for slot in old)
    print(f"PASS CPU GDN fused: {rounds:,} rounds, {flushes:,} drains, "
          f"{checkpoints:,} prefix checkpoints, k=1..7")


def worker_lifecycle_test():
    from patch_vllm_gdn_fused import HYBRID

    class Replay:
        def __init__(self, forward_context, width):
            self.forward_context = forward_context

    namespace = {"_FiGDNReplay": Replay}
    exec(HYBRID, namespace)
    worker_class = namespace["_FiGDNFused"]
    for event in ("finish", "preempt", "zero", "cow", "unpacked", "dummy", "same"):
        calls = []
        layer = SimpleNamespace(_fi_fused_replay=calls.append)
        worker = worker_class({"gdn": layer}, 8, False, 2)
        worker.ledger = SimpleNamespace(zero_=lambda: calls.append("clear"))
        worker.pending = [(("gdn",), "records")]
        worker.pending_pages = {"request": None}
        scheduled = SimpleNamespace(
            finished_req_ids={"request"} if event == "finish" else set(),
            preempted_req_ids={"request"} if event == "preempt" else set(),
            new_block_ids_to_zero=[1] if event == "zero" else [],
            kv_cache_block_copies=[(1, 2)] if event == "cow" else [],
            num_scheduled_tokens={} if event == "unpacked" else {"request": 1},
        )
        worker.before_execute(scheduled, event == "dummy")
        worker.before_execute(scheduled, event == "dummy")
        if event == "same":
            assert not calls and worker.pending is not None
        else:
            assert calls == ["records", "clear"] and worker.pending is None
    print("PASS worker lifecycle guards: finish, preempt, page zero, CoW, omitted row, dummy, steady")


def gpu_test():
    import torch

    from vllm.third_party.flash_linear_attention.ops.fi_gdn_fused import (
        compact_prefix_conv,
        plan_pending,
        replay_verify,
    )
    from vllm.third_party.flash_linear_attention.ops.fused_sigmoid_gating import (
        fused_sigmoid_gating_delta_rule_update as stock,
    )

    def ints(values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    def bits_equal(left, right):
        dtype = torch.int32 if left.dtype == torch.float32 else torch.int16
        torch.testing.assert_close(left.view(dtype), right.view(dtype), atol=0, rtol=0)

    def make_inputs(num_tokens, heads, value_heads, dim):
        shapes = [(1, num_tokens, heads, dim)] * 2 + [(1, num_tokens, value_heads, dim)]
        shapes += [(num_tokens, value_heads)] * 2
        return tuple(torch.randn(shape, device="cuda", dtype=torch.bfloat16) for shape in shapes)

    def run_case(concurrency, width, heads, value_heads, dim, rounds):
        rng = random.Random(337 + concurrency * width)
        torch.manual_seed(71)
        beta_scale = 1.5
        A_log = torch.randn(value_heads, device="cuda") * 0.3
        dt_bias = torch.randn_like(A_log)
        state = torch.randn(concurrency + 2, value_heads, dim, dim, device="cuda") * 0.125
        baseline, fused = state.clone(), state.clone()
        pending = ints([0] * state.size(0))
        active_rows = ints([concurrency])
        count_vector = ints([width + 1] * (concurrency + 2))
        replay_columns = ints([width + 1] * (2 * concurrency))
        previous = None

        def old(inputs, state, offsets, indices, load_columns):
            q, k, v, a, b = inputs
            return stock(
                A_log, a, b, dt_bias, q, k, v, initial_state=state,
                cu_seqlens=offsets, ssm_state_indices=indices,
                num_accepted_tokens=load_columns, use_qk_l2norm_in_kernel=True,
                beta_scale=beta_scale,
            )[0]

        def batch(iteration):
            slots = list(range(1, concurrency + 1))
            rng.shuffle(slots)
            lengths = [rng.randint(1, width) for _ in slots]
            if iteration == 0:
                lengths = [width] * concurrency
            accepts = [rng.randint(0, n) for n in lengths]
            offsets = list(accumulate(lengths, initial=0))
            indices = [[0] * width + [slot] for slot in slots]
            replay_offsets = [x for i, n in enumerate(accepts)
                              for x in (offsets[i], offsets[i] + n)] + [offsets[-1]]
            replay_indices = []
            for slot, count in zip(slots, accepts):
                row = [0] * (width + 1)
                if count:
                    row[count - 1] = row[-1] = slot
                replay_indices.extend((row, [0] * (width + 1)))
            # Simulate a padded FULL graph with two trailing NULL rows.
            indices.extend([[0] * (width + 1) for _ in range(2)])
            offsets.extend([offsets[-1]] * 2)
            return (make_inputs(offsets[-1], heads, value_heads, dim), ints(offsets),
                    ints(indices), ints(replay_offsets), ints(replay_indices),
                    ints([n - a for n, a in zip(lengths, accepts)]))

        def publish(batch):
            _, offsets, indices, _, _, rejected = batch
            pending.zero_()
            advances = torch.empty_like(rejected)
            flush = torch.empty((concurrency, 3), dtype=torch.int32, device="cuda")
            mapping = ints(list(range(concurrency)))
            plan_pending[(concurrency,)](
                mapping, mapping, rejected, offsets, indices[:, -1], advances,
                pending, flush, None, None, None, None, indices.stride(0), 0, 0,
                num_warps=1,
            )
            return flush

        def fused_call(prior, current):
            inputs, offsets, indices, *_ = current
            prior_inputs = prior[0] if prior is not None else inputs
            return replay_verify(A_log, dt_bias, prior_inputs[1:], inputs, fused,
                                 pending, indices[:, -1], offsets, active_rows, beta_scale)

        for iteration in range(rounds):
            current = batch(iteration)
            inputs, offsets, indices, *_ = current
            if previous is not None:
                old(previous[0], baseline, previous[3], previous[4], replay_columns)
            output = old(inputs, baseline, offsets, indices, count_vector)
            combined = fused_call(previous, current)
            bits_equal(baseline, fused)
            bits_equal(output, combined)
            flush = publish(current)
            previous = current

        old(previous[0], baseline, previous[3], previous[4], replay_columns)
        replay_verify(A_log, dt_bias, previous[0][1:], None, fused, pending, flush,
                      None, active_rows, beta_scale)
        bits_equal(baseline, fused)

        # Time the recurrent launches in captured steady state. Start with a
        # fresh identical bank for both graphs. Record staging and conv are
        # outside these timings and covered by the server benchmark.
        if (heads, value_heads, dim) != (16, 32, 128):
            return
        current = batch(0)
        prior = batch(0)
        publish(prior)
        baseline.copy_(state)
        fused.copy_(state)

        def two_launches():
            old(prior[0], baseline, prior[3], prior[4], replay_columns)
            return old(current[0], baseline, current[1], current[2], count_vector)

        def one_launch():
            return fused_call(prior, current)

        two_launches()
        one_launch()
        bits_equal(baseline, fused)

        def timing(operation):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(20):
                    output = operation()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):
                graph.replay()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) * 1000 / 100, output

        separate, separate_output = timing(two_launches)
        combined, combined_output = timing(one_launch)
        bits_equal(baseline, fused)
        bits_equal(separate_output, combined_output)
        print(f"CUDA k={width - 1} C={concurrency}: old {separate:.2f} us, "
              f"fused {combined:.2f} us, {separate / combined:.3f}x")

    def prefix_checkpoint_test():
        # The running page is 2 (scheduled past the boundary). Two of the
        # accepted rows belong to page 1 and the third belongs to page 2.
        q, k, v, a, b = make_inputs(4, 2, 4, 32)
        A_log = torch.zeros(4, device="cuda")
        bias = torch.zeros_like(A_log)
        seed = torch.randn(3, 4, 32, 32, device="cuda")
        expected, actual = seed.clone(), seed.clone()
        slots, offsets, rejects = ints([2]), ints([0, 4]), ints([1])
        count, pending = ints([0]), ints([0, 0, 0])
        flush_rows = torch.empty((1, 3), dtype=torch.int32, device="cuda")
        plan_pending[(1,)](
            ints([0]), ints([0]), rejects, offsets, slots, count, pending,
            flush_rows, ints([17]), ints([[1, 2]]), None, None, 1, 2, 16, num_warps=1,
        )
        torch.testing.assert_close(flush_rows, ints([[2, 1, 2]]))
        stock(A_log, a[:3], b[:3], bias, q[:, :3], k[:, :3], v[:, :3],
              initial_state=expected, cu_seqlens=ints([0, 3]),
              ssm_state_indices=ints([[0, 1, 2, 2]]), num_accepted_tokens=ints([4]),
              use_qk_l2norm_in_kernel=True)
        replay_verify(A_log, bias, (k, v, a, b), None, actual, pending,
                      flush_rows, None, ints([1]), 1.0, prefix=True)
        bits_equal(expected, actual)

        for layout in ("token", "channel"):
            conv = torch.randn((3, 9, 129) if layout == "token" else (3, 129, 9),
                               dtype=torch.bfloat16, device="cuda")
            if layout == "token":
                conv = conv.transpose(1, 2)
            initial = conv.clone()
            compact_prefix_conv[(1, 2)](conv, slots, count, flush_rows, 1,
                                        *conv.stride(), 129, 6, 8, 128)
            bits_equal(conv[1, :, :6].contiguous(), initial[2, :, 1:7].contiguous())
            bits_equal(conv[2, :, :6].contiguous(), initial[2, :, 2:8].contiguous())

    with torch.inference_mode():
        for k in range(1, 8):
            run_case(7, k + 1, 2, 4, 32, 8)
        prefix_checkpoint_test()
        for k in (3, 7):
            for concurrency in (1, 32, 128):
                run_case(concurrency, k + 1, 16, 32, 128, 4)
    print("PASS GPU GDN fused: raw output/state bits, prefix checkpoint and conv layouts")


def composition_test():
    """Strict pinned-tree variant of vm/test_moe_route_fi.py --compose."""
    vm = Path(__file__).resolve().parent
    repo = vm.parent / "ref_repos/vllm"
    # Pin the 17 existing run27 installers so newer experiments in the shared
    # workspace cannot change the composition gate for this overlay.
    suffixes = (
        "bi", "bi_nopad", "c12_head", "dflash", "dflash_body", "dflash_head",
        "dflash_suffix", "dflash_vocab", "dflash_width", "expert_dump",
        "gdn_fused", "gdn_replay", "hc_fuse", "moe_fi", "moe_route",
        "moe_route_fi", "mtp_vocab", "sm120_plans",
    )
    patches = sorted(vm / f"patch_vllm_{suffix}.py" for suffix in suffixes)
    pin = "32f238dfd7a7c9675fc3ab70ea8632c9d4bcb180"
    with tempfile.TemporaryDirectory(prefix="fi-gdn-fused-compose-") as tmp:
        root = Path(tmp) / "vllm"
        archive = Path(tmp) / "pinned.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git", "-C", str(repo), "archive", pin, "vllm"],
                           stdout=stream, check=True)
        with tarfile.open(archive) as stream:
            if hasattr(tarfile, "data_filter"):
                stream.extractall(tmp, filter="data")
            else:
                stream.extractall(tmp)

        def snapshot():
            return {p.relative_to(root): p.read_bytes() for p in root.rglob("*.py")}

        original = snapshot()
        env = {**os.environ, "PYTHONPATH": tmp}
        for attempt in (1, 2):
            for patch in patches:
                result = subprocess.run(
                    [sys.executable, str(patch)], cwd=tmp, env=env,
                    capture_output=True, text=True,
                )
                assert result.returncode == 0, (patch.name, result.stdout, result.stderr)
                if attempt == 2 and patch.name == "patch_vllm_gdn_fused.py":
                    assert "Already patched" in result.stdout
            print(f"PASS composition pass {attempt}: all {len(patches)} sorted patches")
            if attempt == 1:
                once = snapshot()
        assert once == snapshot(), "round two changed installed Python sources"
        changed = [path for path, source in once.items() if original.get(path) != source]
        assert any(path.name == "fi_gdn_fused.py" for path in changed)
        for index, path in enumerate(changed):
            py_compile.compile(str(root / path), str(Path(tmp) / f"{index}.pyc"), doraise=True)
        print(f"PASS composition idempotency and py_compile: {len(changed)} changed Python files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gpu", action="store_true", help="run CUDA parity and timings on the VM")
    mode.add_argument("--compose", action="store_true", help="apply all patches twice to pinned vLLM")
    args = parser.parse_args()
    if args.gpu:
        gpu_test()
    elif args.compose:
        composition_test()
    else:
        cpu_test()
        worker_lifecycle_test()


if __name__ == "__main__":
    main()
