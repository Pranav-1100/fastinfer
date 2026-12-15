#!/usr/bin/env python3
"""Verify the pinned patch composition and event ordering without importing CUDA."""

import ast
import io
from pathlib import Path
import py_compile
import subprocess
import sys
import tarfile
import tempfile
from types import SimpleNamespace

import patch_vllm_gdn_fused as fused
import patch_vllm_gdn_overlap as overlap
import patch_vllm_gdn_replay as replay


PIN = "32f238dfd7"
HERE = Path(__file__).resolve().parent


def composition(root, tmp):
    patched = set(replay.PATCHES) | set(fused.EDITS) | {fused.KERNEL}
    replay.install(root)
    fused.install(root)
    baseline = {name: (root / name).read_bytes() for name in patched}

    # A stale anchor must fail before touching either destination.
    path = root / replay.RUNNER
    source = path.read_text()
    anchor = "    get_kv_cache_layer_configs,\n"
    assert source.count(anchor) == 1
    path.write_text(source.replace(anchor, "    get_kv_cache_layer_configs as drifted,\n", 1))
    refused = subprocess.run(
        [sys.executable, str(HERE / "patch_vllm_gdn_overlap.py"), "--root", str(root)],
        capture_output=True, text=True,
    )
    assert refused.returncode and "validate draft and target cache binding" in refused.stderr
    assert (root / replay.HYBRID).read_bytes() == baseline[replay.HYBRID]
    path.write_text(source)

    command = [sys.executable, str(HERE / "patch_vllm_gdn_overlap.py"), "--root", str(root)]
    subprocess.run(command, check=True)
    first = {name: (root / name).read_bytes() for name in patched}
    subprocess.run(command, check=True)
    assert all((root / name).read_bytes() == data for name, data in first.items())
    assert {name for name in patched if first[name] != baseline[name]} == set(overlap.EDITS)
    for index, name in enumerate(sorted(patched)):
        py_compile.compile(str(root / name), str(tmp / f"{index}.pyc"), doraise=True)

    runner = (root / replay.RUNNER).read_text()
    # FI_DFL_WIDTH re-verifies the runner's module import block on every pass.
    head = runner[:runner.index("logger = init_logger(__name__)")]
    old_head = baseline[replay.RUNNER].decode()
    old_head = old_head[:old_head.index("logger = init_logger(__name__)")]
    assert head == old_head.replace(
        "    get_kv_cache_layer_configs,\n",
        "    get_kv_cache_layer_configs,\n    get_shared_kv_cache_layers,\n", 1,
    )
    assert runner.index(".before_execute(scheduler_output, dummy_run)") < runner.index(
        "self.finish_requests(scheduler_output)"
    )
    assert runner.index("self.model_state.preprocess_state(") < runner.index(
        "attn_metadata = self.model_state.prepare_attn("
    )
    assert runner.index("self.postprocess_sampled(\n            input_batch.idx_mapping") < runner.index(
        "draft_tokens = self.speculator.propose("
    )
    hybrid = (root / replay.HYBRID).read_text()
    assert "for_capture, input_batch.req_ids, input_batch.is_prefilling_np," in hybrid
    print(f"PASS overlap composition, anchor rejection, idempotency and py_compile ({len(patched)} files)")


def lifecycle(root):
    from contextlib import contextmanager

    calls = []
    capturing = False

    class Stream:
        def __init__(self, name):
            self.name = name

        def wait_event(self, event):
            calls.append((self.name, "wait", event.name))

    main = Stream("main")
    side = Stream("side")
    current = main

    @contextmanager
    def stream(selected):
        nonlocal current
        old, current = current, selected
        try:
            yield
        finally:
            current = old

    class Event:
        def __init__(self, name):
            self.name = name

        def record(self):
            calls.append((current.name, "record", self.name))

    class Replay:
        def __init__(self, forward_context, width):
            self.forward_context = forward_context

        def record_step(self, *args):
            self.step = None

    def append(action):
        calls.append((current.name, action))

    class RestorePlanning(Exception):
        pass

    class PrefixBatch:
        @property
        def num_computed_tokens_np(self):
            assert calls[-1] == ("main", "wait", "done")
            raise RestorePlanning

    tree = ast.parse((root / replay.HYBRID).read_text())
    worker_class = next(node for node in tree.body
                        if isinstance(node, ast.ClassDef) and node.name == "_FiGDNFused")
    namespace = {
        "_FiGDNReplay": Replay,
        "logger": SimpleNamespace(info_once=lambda msg, *args: calls.append(msg % args)),
        "torch": SimpleNamespace(cuda=SimpleNamespace(
            Stream=lambda device: side, Event=lambda: Event(next(event_names)),
            current_stream=lambda: current, stream=stream,
            is_current_stream_capturing=lambda: capturing,
        )),
    }
    event_names = iter(())
    exec(compile(ast.Module(body=[worker_class], type_ignores=[]), "<worker>", "exec"), namespace)
    worker_type = namespace["_FiGDNFused"]

    for hazard in ("finish", "preempt", "zero", "cow", "admit", "empty",
                   "dummy", "precopy", "verify", "flush", "capture"):
        event_names = iter(("ready", "done"))
        layer = SimpleNamespace(_fi_fused_replay=lambda rows: append("replay"))
        worker = worker_type({"gdn": layer}, 8, hazard == "precopy", 1)
        worker.enable_overlap("fake")
        calls.clear()
        worker.ledger = SimpleNamespace(zero_=lambda: append("clear"))
        worker.active_rows = SimpleNamespace(fill_=lambda rows: append("active rows"))
        desc = SimpleNamespace(record_stream=lambda s: append("record descriptor"))
        worker.pending = [(("gdn",), desc)]
        worker.pending_pages = {"req": None}
        capturing = hazard == "capture"
        worker._queue_overlap()
        capturing = False
        if hazard == "capture":
            assert calls == ["FI_GDN_OVERLAP disabled during CUDA graph capture"]
            assert worker.pending and not worker._fi_overlap_inflight
            worker.flush()
            assert calls[-2:] == [("main", "replay"), ("main", "clear")]
            continue
        assert worker.pending is None and worker.pending_pages is None
        assert calls == [
            ("main", "record", "ready"), ("side", "wait", "ready"),
            ("side", "record descriptor"), ("side", "replay"), ("side", "clear"),
            ("side", "record", "done"),
        ]
        scheduled = SimpleNamespace(
            finished_req_ids={"req"} if hazard == "finish" else set(),
            preempted_req_ids={"req"} if hazard == "preempt" else set(),
            new_block_ids_to_zero=[1] if hazard == "zero" else [],
            kv_cache_block_copies=[(1, 2)] if hazard == "cow" else [],
            scheduled_new_reqs=["new"] if hazard == "admit" else [],
            total_num_scheduled_tokens=0 if hazard == "empty" else 1,
            num_scheduled_tokens={"req": 1},
        )
        worker.before_execute(scheduled, hazard == "dummy")
        join = ("main", "wait", "done")
        if hazard in {"precopy", "verify", "flush"}:
            assert join not in calls
        if hazard == "precopy":
            try:
                worker.before_precopy(PrefixBatch(), 64)
            except RestorePlanning:
                pass
            else:
                raise AssertionError("prefix restore planning was skipped")
        elif hazard == "verify":
            worker.record_step({}, [], None, False, [])
            assert calls[-2:] == [join, ("main", "active rows")]
        elif hazard == "flush":
            worker.flush()
        assert calls.count(join) == 1 and not worker._fi_overlap_inflight
        worker.wait_overlap()
        assert calls.count(join) == 1
    print("PASS producer, descriptor lifetime, consumer, slot lifecycle and capture fences")

    for cap, mask, expected in (
        (None, None, True),
        (4, (False,) * 4, True),
        (4, (False,) * 5, False),
        (4, (False,) * 4 + (True,) * 4, True),
        (4, (False,) * 8, False),
        (4, (False,) * 32, False),
    ):
        event_names = iter(("ready", "done"))
        calls.clear()
        worker = worker_type({"gdn": layer}, 8, False, 1)
        worker.enable_overlap("fake", cap)
        assert calls.count("FI_GDN_OVERLAP max_reqs=4") == int(cap is not None)
        worker.active_rows = SimpleNamespace(fill_=lambda rows: append("active rows"))
        worker.ledger = SimpleNamespace(zero_=lambda: append("clear"))
        # Model only the CPU mask's sum. An attempt to access a device counter fails.
        host_mask = None if mask is None else SimpleNamespace(sum=lambda: sum(mask))
        worker.record_step({}, [], None, False, list(range(len(mask or ()))), host_mask)
        worker.pending, worker.pending_pages = [(("gdn",), desc)], {"req": None}
        calls.clear()
        worker._queue_overlap()
        assert worker._fi_overlap_inflight is expected
        assert ("side", "replay") in calls if expected else not calls
        assert (worker.pending is None) is expected
        worker.flush()
        if not expected:
            assert calls == [("main", "replay"), ("main", "clear")]
    print("PASS uncapped, <=4 decode, >4 decode and mixed prefill/decode overlap dispatch")


def main():
    with tempfile.TemporaryDirectory(prefix="fi-gdn-overlap-") as directory:
        tmp = Path(directory)
        archive = subprocess.check_output(
            ["git", "-C", str(HERE.parent / "ref_repos" / "vllm"),
             "archive", PIN, "vllm/"]
        )
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(tmp, filter="data")
            else:
                tar.extractall(tmp)  # The archive comes from the pinned local tree.
        root = tmp / "vllm"
        composition(root, tmp)
        lifecycle(root)


if __name__ == "__main__":
    main()
