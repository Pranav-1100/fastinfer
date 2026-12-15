#!/usr/bin/env python3
"""CPU-only archive, composition, dispatch and adaptive-width policy checks."""

import ast
from dataclasses import dataclass, replace
from math import isclose
from pathlib import Path
import py_compile
import random
import re
import tempfile
from types import SimpleNamespace
from unittest import SkipTest

import patch_vllm_dflash_adapt as adapt
from test_run36_patches_cpu import ROOT, VM, archive, full_stack_test, run_patch, snapshot


def choose(confidence, ema=(0.75, 0.75), threshold=0.25):
    observed, expected = ema
    correction = min(1.5, max(0.2, observed / max(expected, 1e-6)))
    survival = 1.0
    width = 0
    for prob in confidence:
        survival *= min(1.0, correction * prob)
        if survival < threshold:
            break
        width += 1
    return width


def observe(ema, confidence, width, accepted):
    if width:
        assert 0 <= accepted <= width
        trials = min(accepted + 1, width)
        outcome = accepted / trials
        prediction = sum(confidence[:trials]) / trials
    else:
        outcome = prediction = 0.75
    return 0.95 * ema[0] + 0.05 * outcome, 0.95 * ema[1] + 0.05 * prediction


def test_rule():
    assert choose([0.9] * 7) == 7
    assert choose([0.7] * 7) == 3
    assert choose([0.49] * 7) == 1
    assert choose([0.24] * 7) == 0
    assert choose([0.5] * 7, threshold=0.25) == 2
    assert choose([0.5] * 7, threshold=0.26) == 1
    assert choose([0.9] * 7, ema=(0.35, 0.75)) == 1

    # A rejected position counts, with no observations from unvisited positions.
    prior = (0.75, 0.75)
    expected = observe(prior, [0.8, 0.7, 0.3], 3, 1)
    assert observe(prior, [0.8, 0.7, 0.99], 3, 1) == expected
    assert isclose(expected[0], 0.7375) and isclose(expected[1], 0.75)
    assert observe(prior, [0.8, 0.7, 0.3], 2, 2)[0] > prior[0]
    assert observe((0.2, 0.75), [0.8], 0, 0)[0] > 0.2


def test_sampled_stopping():
    """Enumerate two binary positions with confidence dependent on the prefix."""
    # Position one has p(1)=0.35, q(1)=0.15, so q's top-1 confidence is 0.85.
    # Position two is retained only after drafting a one at position one.
    p1, q1 = (0.65, 0.35), (0.85, 0.15)
    p2 = ((0.55, 0.45), (0.7, 0.3))
    q2 = ((0.5, 0.5), (0.85, 0.15))
    threshold = 0.65
    result = [[0.0, 0.0], [0.0, 0.0]]
    for x in range(2):
        accept = min(p1[x], q1[x])
        for y in range(2):
            result[x][y] += max(p1[x] - q1[x], 0) * p2[x][y]
            width = choose([max(q1), max(q2[x])], threshold=threshold)
            assert width == 1 + x
            if width == 1:
                result[x][y] += accept * p2[x][y]
            else:
                result[x][y] += accept * (
                    min(p2[x][y], q2[x][y]) + max(p2[x][y] - q2[x][y], 0)
                )
            assert isclose(result[x][y], p1[x] * p2[x][y])


def read_histograms():
    """Find low/high-acceptance windows whose entire histogram was offered K=7."""
    sources = [
        *sorted(ROOT.glob("out/smoke_g4v3*.run.log")),
        ROOT / "out/run9_early/dflw7.server.log",
        ROOT / "out/run31_g4/runs/run31_d_gdn_fused.torch.server.log",
    ]
    for path in sources:
        if not path.exists():
            continue
        for row in path.read_text(errors="replace").splitlines():
            if "FI_DFL_WIDTH stats" not in row:
                continue
            fields = {
                field: ast.literal_eval(values)
                for field, values in re.findall(
                    r"(k_eff|accepted_hist|verified_by_k)=\[([\d, ]+)\]", row
                )
            }
            hist = fields.get("accepted_hist", ())
            if len(hist) != 8 or not sum(hist):
                continue
            windows = sum(hist)
            if (
                list(fields.get("k_eff", ())) == [0] * 7 + [windows]
                and list(fields.get("verified_by_k", ())) == [0] * 7 + [7 * windows]
            ):
                yield path, list(hist)
                break


def test_recorded_histograms():
    replays = list(read_histograms())
    if not replays:
        raise SkipTest("no archived fixed-K acceptance histogram available")
    for path, hist in replays:
        # Histograms have neither confidence nor ordering. Use the same unit-
        # temperature confidence proxy in every trace and seed the permutation.
        confidence = [0.85] * 7
        trace = [k for k, count in enumerate(hist) for _ in range(count)]
        random.Random(35).shuffle(trace)
        ema = (0.75, 0.75)
        widths, kept = [], []
        for recorded in trace:
            width = choose(confidence, ema)
            accepted = min(width, recorded)
            widths.append(width)
            kept.append(accepted)
            ema = observe(ema, confidence, width, accepted)
        mean_width = sum(widths) / len(trace)
        baseline = sum(trace) / len(trace)
        if baseline < 2:
            assert 0 < mean_width < 3
        elif baseline > 6:
            assert mean_width > 6
        assert all(a <= w for a, w in zip(kept, widths))
        print(
            f"CPU: {path.relative_to(ROOT)} ({len(trace)} windows) "
            f"baseline_accepted={baseline:.3f} simulated_width={mean_width:.3f} "
            f"simulated_accepted={sum(kept) / len(kept):.3f}"
        )


@dataclass
class Output:
    num_scheduled_tokens: dict
    total_num_scheduled_tokens: int
    scheduled_spec_decode_tokens: dict
    has_structured_output_requests: bool = False
    scheduled_new_reqs: tuple = ()
    scheduled_encoder_inputs: tuple = ()


def check_dispatch(runtime):
    tree = ast.parse(runtime.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in cls.body if getattr(node, "name", "") == "execution_view")
    ns = {"CUDAGraphMode": SimpleNamespace(FULL="full"), "replace": replace}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(runtime), "exec"), ns)

    ready = False
    graphs = {(1, 4): "captured"}
    queries = []

    def dispatch(n, tokens, uniform, loras, *, max_query_len):
        assert tokens == max_query_len == uniform and not loras
        queries.append(uniform)
        graph = graphs.get((n, tokens))
        return Descriptor("full" if graph else "eager", n, tokens, uniform)

    @dataclass(frozen=True)
    class Descriptor:
        cg_mode: str
        num_reqs: int
        num_tokens: int
        uniform_token_count: int

    runner = SimpleNamespace(
        cudagraph_manager=SimpleNamespace(
            dispatch=dispatch, graphs={Descriptor("full", 1, 4, 4): "captured"}
        ),
        req_states=SimpleNamespace(
            req_id_to_index={"test": 0},
            num_computed_prefill_tokens=[10],
            prefill_len=SimpleNamespace(np=[10]),
        ),
    )
    policy = SimpleNamespace(
        pending_req="test",
        pending_current=True,
        event=SimpleNamespace(query=lambda: ready),
        width_cpu=[2],
    )
    output = Output({"test": 8}, 8, {"test": list(range(7))})
    run = ns[method.name]
    assert run(policy, runner, output) is output
    assert policy.pending_req == "test" and not queries
    ready = True
    trimmed = run(policy, runner, output)
    assert queries == [3, 4]
    assert trimmed == Output({"test": 4}, 4, {"test": [0, 1, 2]})
    assert output.total_num_scheduled_tokens == 8

    for fallback in (
        replace(output, has_structured_output_requests=True),
        replace(output, scheduled_new_reqs=("test",)),
        Output({"test": 8, "other": 8}, 16, output.scheduled_spec_decode_tokens),
    ):
        policy.pending_req = "test"
        assert run(policy, runner, fallback) is fallback
    policy.pending_req = "test"
    policy.pending_current = False
    assert run(policy, runner, output) is output
    policy.pending_req = "test"
    policy.pending_current = True
    runner.cudagraph_manager.graphs.clear()
    assert run(policy, runner, output) is output


def check_archive(root):
    archive(root)
    package = root / "vllm"
    script = Path(adapt.__file__)
    for legacy in sorted(VM.glob("patch_vllm_dflash*.py")):
        if legacy != script:
            run_patch(legacy, root)
    before = snapshot(package)
    # Break each upstream contract in turn, including the sampler boundary.
    for name, anchors in adapt.CHECKS.items():
        path = package / name
        original = path.read_text()
        assert original.count(anchors[0]) == 1
        path.write_text(original.replace(anchors[0], "# missing contract", 1))
        broken = snapshot(package)
        run_patch(script, root, failure=True)
        assert snapshot(package) == broken
        path.write_text(original)
    assert snapshot(package) == before
    run_patch(script, root)
    after = snapshot(package)
    changed = {path for path in after if before.get(path) != after[path]}
    assert changed == {Path(path) for path in (*adapt.EDITS, adapt.RUNTIME)}
    assert "Already patched" in run_patch(script, root)
    assert snapshot(package) == after
    for name in changed:
        py_compile.compile(str(package / name), str(root / "bytecode.pyc"), doraise=True)
    for name, edits in adapt.EDITS.items():
        path = package / name
        installed = path.read_text()
        assert installed.count(edits[0][1]) == 1
        path.write_text(installed.replace(edits[0][1], "# missing installed hook\n", 1))
        broken = snapshot(package)
        run_patch(script, root, failure=True)
        assert snapshot(package) == broken
        path.write_text(installed)
    runtime = package / adapt.RUNTIME
    assert ".item(" not in runtime.read_text() and ".synchronize(" not in runtime.read_text()
    check_dispatch(runtime)
    print("CPU: archive, anchor refusal, idempotence, bytecode and dispatch checks passed")


def test_archive_overlay():
    with tempfile.TemporaryDirectory(prefix="dflash-adapt-archive-") as directory:
        check_archive(Path(directory))


def test_full_stack_reapply():
    with tempfile.TemporaryDirectory(prefix="dflash-adapt-full-") as directory:
        full_stack_test(Path(directory))


if __name__ == "__main__":
    test_rule()
    test_sampled_stopping()
    try:
        test_recorded_histograms()
    except SkipTest as exc:
        print(f"SKIP: {exc}")
    test_archive_overlay()
    test_full_stack_reapply()
