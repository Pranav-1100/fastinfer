#!/usr/bin/env python3
"""Install the opt-in GDN commit overlap after replay and fused on vLLM 32f238dfd7."""

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import sys

import patch_vllm_gdn_fused as fused
import patch_vllm_gdn_replay as replay


MARKER = "# fastinfer: FI_GDN_OVERLAP v2 (32f238dfd)"
LEGACY_MARKER = "# fastinfer: FI_GDN_OVERLAP v1 (32f238dfd)"
before, after, block = replay.insert_before, replay.insert_after, replay.block

# These methods run in the worker, outside the captured target and draft graphs.
# The only transient side-stream inputs are the per-group flush descriptors.
FLUSH = '''
def enable_overlap(self, device, max_reqs=None):
    if max_reqs is not None and max_reqs < 1:
        raise ValueError("FI_GDN_OVERLAP_MAX_REQS must be a positive integer")
    self._fi_overlap_max_reqs = max_reqs
    self._fi_overlap_stream = torch.cuda.Stream(device=device)
    self._fi_overlap_ready = torch.cuda.Event()
    self._fi_overlap_done = torch.cuda.Event()
    logger.info_once("FI_GDN_OVERLAP enabled: GDN commit runs beside DFlash2")
    if max_reqs is not None:
        logger.info_once("FI_GDN_OVERLAP max_reqs=%d", max_reqs)

def wait_overlap(self):
    if self._fi_overlap_inflight:
        assert not torch.cuda.is_current_stream_capturing()
        torch.cuda.current_stream().wait_event(self._fi_overlap_done)
        self._fi_overlap_inflight = False

def flush(self):
    self.wait_overlap()
    self._flush_pending()

def drain_overlap(self):
    self.flush()
    if self._fi_overlap_stream is not None:
        self._fi_overlap_stream.synchronize()

def _queue_overlap(self):
    side = self._fi_overlap_stream
    if side is None or not self._fi_overlap_allowed:
        return
    if torch.cuda.is_current_stream_capturing():
        logger.info_once("FI_GDN_OVERLAP disabled during CUDA graph capture")
        return
    assert not self._fi_overlap_inflight
    self._fi_overlap_ready.record()
    side.wait_event(self._fi_overlap_ready)
    with torch.cuda.stream(side):
        try:
            self._flush_pending(stream=side)
        finally:
            self._fi_overlap_done.record()
            self._fi_overlap_inflight = True

def _flush_pending(self, stream=None):
    pending, self.pending = self.pending, None
    self.pending_pages = None
    if pending is not None:
        for names, rows in pending:
            if stream is not None:
                rows.record_stream(stream)
            for name in names:
                self.forward_context[name]._fi_fused_replay(rows)
        self.ledger.zero_()

'''

FUSED_FLUSH = '''
def flush(self):
    pending, self.pending = self.pending, None
    self.pending_pages = None
    if pending is not None:
        for names, rows in pending:
            for name in names:
                self.forward_context[name]._fi_fused_replay(rows)
        self.ledger.zero_()

'''

# Function-local import: FI_DFL_WIDTH already rewrites the runner's module
# import block and re-verifies it on every launcher pass, so this overlay must
# not edit that block (a second `import os` broke its reapplication).
CONFIGURE = '''
import os as _fi_overlap_os

if _fi_overlap_os.environ.get("FI_GDN_OVERLAP") == "1" and not is_profiling:
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import DFlash2Speculator

    if not self._fi_gdn_fused:
        logger.info_once("FI_GDN_OVERLAP disabled: FI_GDN_FUSED=1 is required")
    elif (
        self.model_config.quantization is not None
        or not isinstance(self.speculator, DFlash2Speculator)
        or self.vllm_config.kv_transfer_config is not None
        or get_shared_kv_cache_layers(self.vllm_config)
        or any(
            getattr(self.compilation_config.static_forward_context.get(name),
                    "fi_gdn_fused", False)
            for name in self.speculator.draft_attn_layer_names
        )
    ):
        logger.info_once(
            "FI_GDN_OVERLAP disabled: requires original BF16 weights and "
            "DFlash2 with separate layer caches and no KV transfer"
        )
    else:
        max_reqs = _fi_overlap_os.environ.get("FI_GDN_OVERLAP_MAX_REQS")
        self.model_state.fi_gdn_replay.enable_overlap(
            self.device, None if max_reqs is None else int(max_reqs)
        )

'''

EDITS = {
    replay.HYBRID: (
        after("initialize side-stream state",
              "        self.step_pages = None\n        self.pending_pages = None\n",
              "        self._fi_overlap_stream = None\n"
              "        self._fi_overlap_inflight = False\n"
              "        self._fi_overlap_max_reqs = None\n"
              "        self._fi_overlap_allowed = True\n"),
        ("share the existing flush arithmetic", block(FUSED_FLUSH, 4), block(FLUSH, 4)),
        ("check lifecycle hazards for in-flight as well as deferred commits",
         "        if self.pending is None:\n            return\n        if (\n            dummy\n",
         "        if self.pending is None and not self._fi_overlap_inflight:\n"
         "            return\n"
         "        if self._fi_overlap_inflight and (\n"
         "            dummy or scheduled.scheduled_new_reqs\n"
         "            or not scheduled.total_num_scheduled_tokens\n"
         "        ):\n"
         "            self.wait_overlap()\n"
         "        if (\n            dummy\n"),
        ("allow a side commit to have no host-side deferred page descriptors",
         "            or not self.pending_pages.keys() <= scheduled.num_scheduled_tokens.keys()\n",
         "            or (self.pending_pages is not None\n"
         "                and not self.pending_pages.keys() <= scheduled.num_scheduled_tokens.keys())\n"),
        before("join before native prefix migration reads or moves the live state",
               "        # GPU computed counts can trail the scheduler's optimistic count.\n",
               "        self.wait_overlap()\n"),
        before("join before target metadata stages active rows and verify overwrites records",
               "        self.active_rows.fill_(len(rows))\n",
               "        self.wait_overlap()\n"),
        ("carry the host prefill mask into fused decode metadata",
         "                    req_ids):\n"
         "        super().record_step(metadata_by_layer, attn_groups, draft_counts, for_capture)\n",
         "                    req_ids, is_prefilling_np=None):\n"
         "        super().record_step(metadata_by_layer, attn_groups, draft_counts, for_capture)\n"
         "        if not for_capture and self._fi_overlap_max_reqs is not None:\n"
         "            # One CPU mask entry per unpadded scheduled request, including decode without drafts.\n"
         "            decode_reqs = len(req_ids) - is_prefilling_np.sum()\n"
         "            self._fi_overlap_allowed = decode_reqs <= self._fi_overlap_max_reqs\n"),
        ("pass the CPU mask prepared from scheduler request state",
         "                for_capture, input_batch.req_ids,\n"
         "            )\n",
         "                for_capture, input_batch.req_ids, input_batch.is_prefilling_np,\n"
         "            )\n"),
        after("overlap the stable accepted-prefix commit after conv compaction",
              "                self.pending_pages = dict.fromkeys(self.step_reqs)\n",
              "            # Crossing a prefix boundary already flushed on the main stream.\n"
              "            if self.pending is not None:\n"
              "                self._queue_overlap()\n"),
    ),
    replay.RUNNER: (
        after("validate draft and target cache binding", "    get_kv_cache_layer_configs,\n",
              "    get_shared_kv_cache_layers,\n"),
        after("configure after binding target and draft caches",
              "        self.model_state.initialize_kv_cache(self.kv_cache_config, self.block_tables)\n",
              "\n" + block(CONFIGURE, 8)),
        *(
            (label, head + fused.RUNNER_FLUSH + tail,
             head + fused.RUNNER_FLUSH.replace(".flush()", ".drain_overlap()") + tail)
            for label, head, tail in (
                ("finish side-stream work before explicit graph capture",
                 "    def capture_model(self, *, profile_only: bool = False) -> int:\n", ""),
                ("finish side-stream work before replacing the cache allocation", "",
                 "        # GPUWorker finalizes the PD interleave before KV cache initialization.\n"),
            )
        ),
        after("fence reads of recurrent parameters before reloading model weights",
              '        """Reload weights in place."""\n',
              '        if self._fi_gdn_fused and hasattr(self, "model_state"):\n'
              "            self.model_state.fi_gdn_replay.wait_overlap()\n"),
    ),
}

# Verify pinned control-flow anchors that the new event ordering relies on.
CHECKS = {
    replay.RUNNER: (
        ("lifecycle fence precedes retirement, zero and CoW",
         "            self.model_state.fi_gdn_replay.before_execute(scheduler_output, dummy_run)\n"
         "        # Drain transfers that still read pages this step may reuse.\n"),
        ("prefix restore runs before model attention metadata",
         "            self.model_state.preprocess_state(\n"),
        ("commit is outside forward capture and before proposing",
         "        self.postprocess_sampled(\n            input_batch.idx_mapping,\n"
         "            sampler_output.sampled_token_ids,\n"),
        ("drain before releasing cache", fused.RUNNER_FLUSH +
         "        torch.accelerator.synchronize()\n        if current_platform.is_rocm():\n"),
    ),
    replay.HYBRID: (
        ("native prefix restore calls the fused fence",
         "            self.fi_gdn_replay.before_precopy(input_batch, block_size)\n"
         "        if not self.prefix_caching:\n"),
        ("fused prefix commit owns checkpoint saves",
         "            self.prefix_caching\n            and not fused\n"
         "            and num_computed_tokens is not None\n"),
    ),
    replay.GDN: (
        ("forward only touches state via the existing fused path",
         "    def _fi_fused_replay(self, slots, current=None, offsets=None):\n"),
    ),
    fused.KERNEL: (
        ("keep the existing recurrent write and FP32 reload boundary",
         "        tl.store(state_ptr, h, mask_h)\n        if not FLUSH:\n"),
    ),
}


def install(root):
    sources = {name: (root / name).read_text(encoding="utf-8") for name in EDITS | CHECKS}
    for name, source in sources.items():
        if name != fused.KERNEL and not {
            replay.MARKER, fused.MARKER
        }.issubset(source.splitlines()):
            raise ValueError(f"{name}: install FI_GDN_REPLAY and FI_GDN_FUSED first")
    if sources[fused.KERNEL] != fused.kernel_source():
        raise ValueError("FI_GDN_FUSED kernel differs from the expected source")
    for name, checks in CHECKS.items():
        for label, anchor in checks:
            replay.anchor_line(name, sources[name], label, anchor)

    marked = [name for name in EDITS if MARKER in sources[name].splitlines()]
    if any(LEGACY_MARKER in sources[name].splitlines() for name in EDITS):
        raise ValueError("FI_GDN_OVERLAP v1 detected; restore the fused sources before installing v2")
    if marked:
        if len(marked) != len(EDITS):
            raise ValueError("mixed FI_GDN_OVERLAP markers; restore the fused sources")
        for name, edits in EDITS.items():
            for label, _, replacement in edits:
                replay.anchor_line(name, sources[name], label, replacement)
        print(f"Already patched {root} with FI_GDN_OVERLAP")
        return

    updated = {}
    for name, edits in EDITS.items():
        source = sources[name]
        for label, anchor, replacement in edits:
            replay.anchor_line(name, source, label, anchor)
            source = source.replace(anchor, replacement, 1)
        updated[name] = source.rstrip("\n") + "\n\n" + MARKER + "\n"
        compile(updated[name], str(root / name), "exec")

    staged, backups, installed = {}, {}, []
    try:
        for name, source in updated.items():
            path = root / name
            mode = path.stat().st_mode
            staged[name] = replay.stage(path, source.encode("utf-8"), mode)
            backups[name] = replay.stage(path, path.read_bytes(), mode)
        try:
            for name, tmp in staged.items():
                os.replace(tmp, root / name)
                installed.append(name)
        except BaseException:
            for name in reversed(installed):
                os.replace(backups[name], root / name)
            raise
    finally:
        for tmp in (*staged.values(), *backups.values()):
            tmp.unlink(missing_ok=True)
    print(f"Patched {len(updated)} files under {root} for FI_GDN_OVERLAP")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="path to the vllm package directory")
    root = parser.parse_args().root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            raise ValueError("vLLM package not found; use the VM's venv Python or --root")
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
        sys.exit(f"FI_GDN_OVERLAP patch failed: {exc}")
