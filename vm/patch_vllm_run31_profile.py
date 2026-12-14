#!/usr/bin/env python3
"""Add run31 step metadata and a separate routed-expert observation mode."""
import argparse
import importlib.util
import os
from pathlib import Path
import tempfile

MARKER = "# fastinfer: run31 profile metadata"
RUNNER = "v1/worker/gpu/model_runner.py"
WORKER = "v1/worker/gpu_worker.py"

ROUTES_INIT = '''
        if self._fi_run31_route_path:
            from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
                RoutedExpertsCapturer,
                bind_routed_experts_capturer,
            )

            self._fi_run31_routes = RoutedExpertsCapturer(self.max_num_tokens, self.vllm_config)
            self._fi_run31_routes.device_buffer.fill_(-1)
            bind_routed_experts_capturer(self.model, self._fi_run31_routes)
'''

ROUTES_WRITE = '''
        if (
            self._fi_run31_routes is not None and not input_batch.has_prefill
            and not dummy_run and not is_profile
        ):
            import json

            # The separate diagnostic intentionally synchronizes here. The normal
            # server has no capture buffer and adds no graph nodes for this.
            rows = input_batch.num_tokens
            ids = self._fi_run31_routes.device_buffer[:rows].cpu().numpy()
            n_experts = self.model_config.get_num_experts()
            if ids.min() < 0 or ids.max() >= n_experts:
                raise ValueError("run31 routed-expert capture produced invalid IDs")
            # Keep IDs by layer, including the union across all verify rows.
            active_ids = [np.unique(layer).tolist() for layer in ids.transpose(1, 0, 2)]
            with open(self._fi_run31_route_path, "a") as stream:
                stream.write(json.dumps({
                    "requests": input_batch.num_reqs, "rows": rows,
                    "padded_rows": input_batch.num_tokens_after_padding,
                    "active_ids": active_ids, "experts": n_experts, "wave": fi_run31_wave,
                }) + "\\n")
'''


def append_before(anchor, added):
    return anchor, added + anchor


def append_after(anchor, added):
    return anchor, anchor + added


def draft_scope(block):
    indented = "".join("    " + line if line.strip() else line for line in block.splitlines(keepends=True))
    return block, '            with _fi_profile_range(self._fi_profile, "fi_drafter"):\n' + indented


EDITS = {
    RUNNER: (
        append_after('        self._fi_profile = os.getenv("FI_PROFILE_RANGES", "")\n',
                     f'        {MARKER}\n'
                     '        self._fi_run31_routes = None\n'
                     '        self._fi_run31_route_path = os.getenv("FI_RUN31_ROUTES")\n'),
        append_before("        time_after_load = time.perf_counter()\n", ROUTES_INIT),
        append_after('        phase = "fi_prefill" if input_batch.has_prefill else "fi_target"\n',
                     '        if self._fi_profile or self._fi_run31_routes is not None:\n'
                     '            waves = {req.partition("r31_")[2].partition("-")[0] for req in input_batch.req_ids}\n'
                     '            fi_run31_wave = (waves.pop() or "unknown") if len(waves) == 1 else "mixed"\n'
                     '        if self._fi_profile:\n'
                     '            phase = (f"{phase}|{input_batch.num_reqs}|{input_batch.num_tokens}|"\n'
                     '                     f"{input_batch.num_tokens_after_padding}|{batch_desc.cg_mode.name}|"\n'
                     '                     f"{fi_run31_wave}")\n'
                     '        if self._fi_run31_routes is not None and not (dummy_run or is_profile):\n'
                     '            self._fi_run31_routes.device_buffer[:input_batch.num_tokens].fill_(-1)\n'),
        append_before("        self.kv_connector.finish_forward()\n", ROUTES_WRITE),
        (
            "        sampler_output, num_sampled, num_rejected = self.sample(\n"
            "            hidden_states, input_batch, grammar_output\n"
            "        )\n",
            '        with _fi_profile_range(self._fi_profile, "fi_sampler"):\n'
            "            sampler_output, num_sampled, num_rejected = self.sample(\n"
            "                hidden_states, input_batch, grammar_output\n"
            "            )\n",
        ),
        draft_scope(
            "            if isinstance(self.speculator, DraftModelSpeculator):\n"
            "                self.speculator.prepare_propose(\n"
            "                    input_batch, num_sampled, num_rejected, self.sampler\n"
            "                )\n"
            "            spec_hidden_states = get_drafter_hidden_states(\n"
            "                self.model, draft_hidden_states\n"
            "            )\n"
        ),
        draft_scope(
            "            if num_spec_tokens < self.num_speculative_steps:\n"
            "                draft_tokens[:, num_spec_tokens:] = -1\n"
            "            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n"
            "            if self.adaptive_verification is not None:\n"
            "                self.adaptive_verification.record_confidences(\n"
            "                    self.speculator.draft_token_confidence_probs, input_batch\n"
            "                )\n"
        ),
    ),
}

# The worker toggles these scopes only for a live endpoint capture. Other plans
# use FI_PROFILE_RANGES in the width patch and do not install this overlay.
EDITS[WORKER] = (
    (
        "                max_iterations=max_iterations,\n"
        "            )\n"
        "        else:\n"
        "            if self.profiler is None:\n",
        "                max_iterations=max_iterations,\n"
        "            )\n"
        f"            {MARKER}\n"
        "            self.model_runner._fi_profile = (\n"
        '                "nsys" if self.profiler_config.profiler == "cuda" else "torch"\n'
        "            )\n"
        "        else:\n"
        '            self.model_runner._fi_profile = ""\n'
        "            if self.profiler is None:\n",
    ),
)


def patch(source, edits, name):
    marked = MARKER in source
    if name == RUNNER and "self._fi_dflash_struct.apply_plan(" in source:
        # The structural drafter inserts a post-write branch. Its overlay
        # validates the branch's indentation on reinstall.
        old, _ = edits[-1]
        pad, tail = old.split("            self.req_states.draft_tokens[input_batch.idx_mapping] = draft_tokens\n")
        edits = (*edits[:-1], draft_scope(pad), draft_scope(tail))
    for old, new in edits:
        anchor = new if marked else old
        if source.count(anchor) != 1:
            raise ValueError(f"{name}: expected one anchor for {old.strip()!r}")
    if not marked:
        for old, new in edits:
            source = source.replace(old, new, 1)
    compile(source, name, "exec")
    return source


def install(root):
    updates = {}
    for name, edits in EDITS.items():
        path = root / name
        source = path.read_text()
        updated = patch(source, edits, name)
        if source != updated:
            updates[path] = updated
    for path, updated in updates.items():
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
            try:
                os.chmod(staged, path.stat().st_mode & 0o777)
                stream.write(updated)
                stream.flush()
                staged.replace(path)
            finally:
                staged.unlink(missing_ok=True)
    print("run31 profiling overlay:", "installed" if updates else "already installed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    install(args.root or Path(importlib.util.find_spec("vllm").origin).parent)
