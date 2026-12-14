#!/usr/bin/env python3
"""Install the FI_GDN_FUSED overlay for the pinned vLLM replay patch."""

import fcntl
import importlib.util
import os
from pathlib import Path
import sys

import patch_vllm_gdn_replay as replay


MARKER = "# fastinfer: FI_GDN_FUSED v1 (32f238dfd)"
KERNEL = "third_party/flash_linear_attention/ops/fi_gdn_fused.py"
KERNEL_IMPORT = "from vllm.third_party.flash_linear_attention.ops.fi_gdn_fused import "
GATE_IMPORT = (
    "from vllm.model_executor.layers.mamba.abstract import fi_gdn_fused_enabled\n"
)
before, after, block = replay.insert_before, replay.insert_after, replay.block

GATE = '''
def fi_gdn_fused_enabled() -> bool:
    return os.environ.get("FI_GDN_FUSED") == "1"


'''

LAYER_METHOD = '''
def _fi_record_fused_inputs(self, k, v, a, b):
    for target, source in zip(self._fi_replay_qkv[1:], (k, v)):
        target = target[:, :source.size(1)]
        # Same host-only guard as the replay recorder: a silent downcast
        # would make the next round's replay diverge from this verify.
        assert target.dtype == source.dtype and target.shape == source.shape
        target.copy_(source)
    for target, source in zip(self._fi_replay_ab, (a, b)):
        target = target[:source.size(0)]
        assert target.dtype == source.dtype and target.shape == source.shape
        target.copy_(source)


def _fi_fused_replay(self, slots, current=None, offsets=None):
    pending, active_rows = self._fi_fused_group
    _, k, v = self._fi_replay_qkv
    a, b = self._fi_replay_ab
    return fi_gdn_replay_verify(
        self.A_log, self.dt_bias, (k, v, a, b), current, self.kv_cache[1],
        pending, slots, offsets, active_rows, self.beta_scale,
        prefix=self._fi_fused_prefix,
    )


'''

FUSED_VERIFY = '''
if self._fi_fused_group is not None:
    assert spec_state_indices_tensor is not None and spec_query_start_loc is not None
    rows = attn_metadata.num_spec_decodes
    current = query_spec, key_spec, value_spec, a_spec, b_spec
    core_attn_out_spec = self._fi_fused_replay(
        spec_state_indices_tensor[:rows, -1], current, spec_query_start_loc[:rows + 1]
    )
    last_recurrent_state = ssm_state
    # The previous packed records remain read-only until all replay CTAs
    # have finished. Save this round's inputs on the same stream afterward.
    self._fi_record_fused_inputs(key_spec, value_spec, a_spec, b_spec)
else:
'''

HYBRID = '''
class _FiGDNFused(_FiGDNReplay):
    def __init__(self, forward_context, width, prefix, max_concurrent_batches):
        super().__init__(forward_context, width)
        self.prefix = prefix
        self.optimistic_rows = max_concurrent_batches * (width - 1)
        self.pending = None
        self.step_pages = None
        self.pending_pages = None

    def bind_cache(self, kv_cache_config, block_tables, device):
        self.active_rows = torch.zeros(1, dtype=torch.int32, device=device)
        groups = []
        for group in kv_cache_config.kv_cache_groups:
            names = [
                name for name in group.layer_names
                if getattr(self.forward_context.get(name), "fi_gdn_fused", False)
            ]
            if names:
                groups.append(names)
        self.ledger = torch.zeros(
            (len(groups), kv_cache_config.num_blocks), dtype=torch.int32, device=device
        )
        for index, names in enumerate(groups):
            for name in names:
                self.forward_context[name]._fi_fused_group = self.ledger[index], self.active_rows
        self.table_by_layer = {
            name: block_tables.block_tables[gid].gpu
            for gid, group in enumerate(kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        } if self.prefix else {}
        logger.info_once("FI_GDN_FUSED enabled: deferred single-bank Triton verify")

    def flush(self):
        pending, self.pending = self.pending, None
        self.pending_pages = None
        if pending is not None:
            for names, rows in pending:
                for name in names:
                    self.forward_context[name]._fi_fused_replay(rows)
            self.ledger.zero_()

    def before_execute(self, scheduled, dummy):
        if self.pending is None:
            return
        if (
            dummy
            or scheduled.finished_req_ids
            or scheduled.preempted_req_ids
            or scheduled.new_block_ids_to_zero
            or scheduled.kv_cache_block_copies
            or not self.pending_pages.keys() <= scheduled.num_scheduled_tokens.keys()
        ):
            self.flush()

    def before_precopy(self, batch, block_size):
        self.step_pages = None
        if not self.prefix:
            return
        # GPU computed counts can trail the scheduler's optimistic count.
        # Each in-flight batch can reject at most width-1 inputs. Only keep a
        # deferred state if the whole interval has the same physical column.
        upper = batch.num_computed_tokens_np
        lower = np.maximum(upper - self.optimistic_rows, 0)
        scheduled = batch.num_scheduled_tokens
        end_page = (upper + scheduled - 1) // block_size
        low_end_page = (lower + scheduled - 1) // block_size
        if self.pending is not None:
            next_pages = dict(zip(batch.req_ids, zip(low_end_page, end_page)))
            if any(next_pages.get(req) != (page, page)
                   for req, page in self.pending_pages.items()):
                self.flush()
        # A potentially crossed boundary (including an exact block end) or
        # a prompt-tail checkpoint is published before sampling returns.
        stable = (lower // block_size == (upper + scheduled) // block_size)
        stable &= ~batch.is_prefilling_np
        self.step_pages = {
            req: int(page) for req, page, keep in zip(batch.req_ids, end_page, stable)
            if keep
        }

    def record_step(self, metadata_by_layer, attn_groups, draft_counts, for_capture,
                    req_ids):
        super().record_step(metadata_by_layer, attn_groups, draft_counts, for_capture)
        if for_capture:
            return
        rows = self.step[0].tolist() if self.step is not None else []
        self.step_reqs = {req_ids[row] for row in rows}
        if self.pending is not None and not self.pending_pages.keys() <= self.step_reqs:
            self.flush()
        self.active_rows.fill_(len(rows))

    def commit_step(self, idx_mapping, num_rejected, num_sampled, after_computed, block_size):
        step, self.step = self.step, None
        if self.pending is not None:
            # Each still-pending row was consumed by verify. Previous records
            # have now been replaced, so drop the old descriptors.
            self.ledger.zero_()
            self.pending = None
            self.pending_pages = None
        if step is None:
            return
        cpu_rows, groups = step
        sampler_rows = async_tensor_h2d(cpu_rows, device=num_rejected.device)
        rows = sampler_rows.numel()
        mismatch_flags = num_sampled.new_zeros((rows,)) if self.check_counts else None
        pending = []
        for meta, names in groups:
            is_gdn = isinstance(meta, GDNAttentionMetadata)
            slots = meta.spec_state_indices_tensor
            offsets = meta.spec_query_start_loc
            assert slots is not None and offsets is not None
            if is_gdn:
                slots = slots[:, -1]
                ledger = self.forward_context[names[0]]._fi_fused_group[0]
            else:
                ledger = None
            table = self.table_by_layer[names[0]] if self.prefix else None
            advances = offsets.new_empty((rows,))
            flush_rows = offsets.new_empty((rows, 3)) if is_gdn or self.prefix else None
            fi_gdn_plan_pending[(rows,)](
                sampler_rows, idx_mapping, num_rejected, offsets, slots, advances,
                ledger, flush_rows, after_computed, table, num_sampled, mismatch_flags,
                SLOT_STRIDE=slots.stride(0),
                TABLE_STRIDE=table.stride(0) if table is not None else 0,
                BLOCK_SIZE=block_size if self.prefix else 0,
                num_warps=1,
            )
            if is_gdn:
                pending.append((names, flush_rows))
            for name in names:
                layer = self.forward_context[name]
                conv = layer.kv_cache[0]
                if not is_conv_state_dim_first():
                    conv = conv.transpose(-1, -2)
                if is_gdn:
                    history = layer.conv_kernel_size - 1
                else:
                    history = layer.conv_state_len
                    conv = conv[..., -(history + layer.num_spec_tokens):]
                if history:
                    grid = rows, triton.cdiv(conv.size(1), 128)
                    layout = (slots.stride(0), *conv.stride(), conv.size(1),
                              history, triton.next_power_of_2(history), 128)
                    if self.prefix:
                        fi_gdn_compact_prefix_conv[grid](
                            conv, slots, advances, flush_rows, *layout
                        )
                    else:
                        _fi_compact_conv_kernel[grid](conv, slots, advances, *layout)

        self._report_mismatches(mismatch_flags)
        if pending:
            self.pending = pending
            if self.prefix:
                self.pending_pages = self.step_pages or {}
                if not self.step_reqs <= self.pending_pages.keys():
                    self.flush()
                else:
                    self.pending_pages = {req: self.pending_pages[req] for req in self.step_reqs}
            else:
                self.pending_pages = dict.fromkeys(self.step_reqs)


'''

REPLAY_COMMIT = '''        if self._fi_gdn_replay:
            self.model_state.fi_gdn_replay.commit_step(
                idx_mapping, num_rejected, num_sampled
            )
'''
RUNNER_FLUSH = '''        if self._fi_gdn_fused and hasattr(self, "model_state"):
            self.model_state.fi_gdn_replay.flush()
'''

EDITS = {
    replay.ABSTRACT: (
        before("add fused runtime flag", "def fi_gdn_replay_enabled", GATE.lstrip("\n")),
        ("select replay allocation for the fused mode",
         '    if os.environ.get("FI_GDN_REPLAY") != "1":\n',
         '    if not fi_gdn_fused_enabled() and os.environ.get("FI_GDN_REPLAY") != "1":\n'),
        ("use fused prefix handling when requested", "        cache.enable_prefix_caching\n",
         "        (cache.enable_prefix_caching and not fi_gdn_fused_enabled())\n"),
    ),
    replay.GDN: (
        before("import the fused kernel", "from vllm.model_executor.layers.mamba.abstract import (\n",
               GATE_IMPORT + KERNEL_IMPORT + "replay_verify as fi_gdn_replay_verify\n"),
        after("initialize the fused binding",
              "        self.fi_gdn_replay = fi_gdn_replay_enabled(vllm_config)\n",
              block('''
                  self.fi_gdn_fused = fi_gdn_fused_enabled()
                  self._fi_fused_group = None
                  self._fi_fused_prefix = (
                      self.fi_gdn_fused and vllm_config.cache_config.enable_prefix_caching
                  )
              ''', 8)),
        before("add the fused layer launcher", "    def _fi_commit_replay(", block(LAYER_METHOD, 4)),
    ),
    replay.HYBRID: (
        before("import the fused worker kernel helpers", "from vllm.logger import init_logger\n",
               GATE_IMPORT + KERNEL_IMPORT + "(\n"
               "    compact_prefix_conv as fi_gdn_compact_prefix_conv,\n"
               "    plan_pending as fi_gdn_plan_pending,\n"
               ")\n"),
        ("share replay count diagnostics",
         "        if mismatch_flags is not None:\n            mismatches = mismatch_flags.sum()\n",
         "        self._report_mismatches(mismatch_flags)\n\n"
         "    def _report_mismatches(self, mismatch_flags):\n"
         "        if mismatch_flags is not None:\n            mismatches = mismatch_flags.sum()\n"),
        before("add the deferred worker state", "@dataclass\nclass MambaHybridAttnMetadata",
               HYBRID.lstrip("\n")),
        after("use fused worker state when enabled",
              "            if fi_gdn_replay_enabled(vllm_config) else None\n        )\n",
              block('''
                  if fi_gdn_fused_enabled():
                      self.fi_gdn_replay = _FiGDNFused(
                          vllm_config.compilation_config.static_forward_context,
                          self.num_speculative_tokens + 1,
                          self.prefix_caching,
                          vllm_config.max_concurrent_batches,
                      )
              ''', 8)),
        before("bind fixed graph addresses for each target GDN cache group",
               "        if self.cache_config.use_replayssm:\n",
               block('''
                   if isinstance(self.fi_gdn_replay, _FiGDNFused):
                       self.fi_gdn_replay.bind_cache(kv_cache_config, block_tables, self.device)
               ''', 8)),
        before("check deferred pages before native prefix migration",
               "        if not self.prefix_caching:\n",
               block('''
                   if isinstance(self.fi_gdn_replay, _FiGDNFused):
                       block_size = self._mamba_ctx.block_size if self.prefix_caching else 0
                       self.fi_gdn_replay.before_precopy(input_batch, block_size)
               ''', 8)),
        ("prepare request identity and the runtime cache-load policy",
         "        if self.fi_gdn_replay is not None:\n"
         "            self.fi_gdn_replay.record_step(\n",
         "        if isinstance(self.fi_gdn_replay, _FiGDNFused):\n"
         "            self.fi_gdn_replay.record_step(\n"
         "                attn_metadata, attn_groups, num_decode_draft_tokens_cpu,\n"
         "                for_capture, input_batch.req_ids,\n"
         "            )\n"
         "        elif self.fi_gdn_replay is not None:\n"
         "            self.fi_gdn_replay.record_step(\n"),
        before("keep the native prefix pre-copy offset neutral after compaction",
               "        # Chunked prefill does not sample a token, so num_sampled can be 0.\n",
               block('''
                   fused = isinstance(self.fi_gdn_replay, _FiGDNFused)
                   if fused:
                       num_sampled = 1
               ''', 8)),
        ("use the fused replay checkpoint instead of stock snapshot indices",
         "            self.prefix_caching\n            and num_computed_tokens is not None\n",
         "            self.prefix_caching\n            and not fused\n"
         "            and num_computed_tokens is not None\n"),
    ),
    replay.RUNNER: (
        before("import the fused runtime gate",
               "from vllm.model_executor.layers.mamba.abstract import fi_gdn_replay_enabled\n",
               GATE_IMPORT),
        after("cache the flag in the GPU runner",
              "        self._fi_gdn_replay = fi_gdn_replay_enabled(vllm_config)\n",
              "        self._fi_gdn_fused = fi_gdn_fused_enabled()\n"),
        ("defer the recurrent commit after sampling", REPLAY_COMMIT,
         block('''
             if self._fi_gdn_fused:
                 self.model_state.fi_gdn_replay.commit_step(
                     idx_mapping, num_rejected, num_sampled,
                     self.req_states.num_computed_tokens.gpu,
                     self.cache_config.mamba_block_size,
                 )
             elif self._fi_gdn_replay:
                 self.model_state.fi_gdn_replay.commit_step(
                     idx_mapping, num_rejected, num_sampled
                 )
         ''', 8)),
        before("drain before finish, preemption, CoW or zeroing retired pages",
               "        # Drain transfers that still read pages this step may reuse.\n",
               block('''
                   if self._fi_gdn_fused:
                       self.model_state.fi_gdn_replay.before_execute(scheduler_output, dummy_run)
               ''', 8)),
        before("drain before rebuilding KV cache",
               "        # GPUWorker finalizes the PD interleave before KV cache initialization.\n",
               RUNNER_FLUSH),
        after("drain before capture uses the record buffers",
              "    def capture_model(self, *, profile_only: bool = False) -> int:\n",
              RUNNER_FLUSH),
        before("drain before runner teardown", "        torch.accelerator.synchronize()\n"
               "        if current_platform.is_rocm():\n", RUNNER_FLUSH),
    ),
}


def kernel_source():
    here = Path(__file__).resolve().parent
    for path in (here.parent / "engine/kernels/fi_gdn_fused.py", here / "fi_gdn_fused.py"):
        if path.is_file():
            return path.read_text(encoding="utf-8")
    raise ValueError("ship engine/kernels/fi_gdn_fused.py with the patch")


def layer_source(source):
    from textwrap import indent

    head = "        # 2.1: Process the multi-query part\n        if spec_sequence_masks is not None:\n"
    tail = "        else:\n            core_attn_out_spec, last_recurrent_state = None, None\n"
    replay.anchor_line(replay.GDN, source, "GDN spec start", head)
    replay.anchor_line(replay.GDN, source, "GDN spec end", tail)
    start = source.index(head) + len(head)
    end = source.index(tail, start)
    return source[:start] + block(FUSED_VERIFY, 12) + indent(source[start:end], "    ") + source[end:]


def install(root):
    kernel = kernel_source()
    kernel_path = root / KERNEL
    sources = {name: (root / name).read_text(encoding="utf-8") for name in EDITS}
    marked = [name for name, source in sources.items() if MARKER in source.splitlines()]
    if marked or kernel_path.exists():
        if (len(marked) != len(EDITS) or not kernel_path.is_file()
                or kernel_path.read_text(encoding="utf-8") != kernel):
            raise ValueError("inconsistent FI_GDN_FUSED installation; restore pinned sources")
        print(f"Already patched {root} with FI_GDN_FUSED")
        return
    # gdn_fused sorts before gdn_replay by filename. Install the prerequisite
    # under the same lock so the later replay CLI sees its normal no-op.
    if not all(replay.MARKER in source.splitlines() for source in sources.values()):
        replay.install(root)
        sources = {name: (root / name).read_text(encoding="utf-8") for name in EDITS}

    updated = {}
    for name, edits in EDITS.items():
        source = sources[name]
        for label, anchor, replacement in edits:
            replay.anchor_line(name, source, label, anchor)
            source = source.replace(anchor, replacement, 1)
        if name == replay.GDN:
            source = layer_source(source)
        updated[name] = source.rstrip("\n") + "\n\n" + MARKER + "\n"
    updated[KERNEL] = kernel
    for name, source in updated.items():
        compile(source, str(root / name), "exec")

    staged = {}
    backups = {}
    installed = []
    try:
        for name, source in updated.items():
            path = root / name
            mode = path.stat().st_mode if path.exists() else 0o644
            staged[name] = replay.stage(path, source.encode("utf-8"), mode)
            if path.exists():
                backups[name] = replay.stage(path, path.read_bytes(), mode)
        try:
            for name, tmp in staged.items():
                os.replace(tmp, root / name)
                installed.append(name)
        except BaseException:
            for name in reversed(installed):
                if name in backups:
                    os.replace(backups[name], root / name)
                else:
                    (root / name).unlink()
            raise
    finally:
        for tmp in (*staged.values(), *backups.values()):
            tmp.unlink(missing_ok=True)
    print(f"Patched {len(updated)} files under {root} for FI_GDN_FUSED")


if __name__ == "__main__":
    try:
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            raise ValueError("vLLM package not found; use the VM's venv Python")
        root = Path(spec.origin).resolve().parent
        fd = os.open(root, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            install(root)
        finally:
            os.close(fd)
    except (OSError, ValueError, SyntaxError) as exc:
        sys.exit(f"FI_GDN_FUSED patch failed: {exc}")
