"""Install opt-in measurement hooks after the run38 DFlash overlays."""
import argparse
from importlib.util import find_spec
from pathlib import Path

DRAFT = "v1/worker/gpu/spec_decode/dflash2/speculator.py"
REJECT = "v1/worker/gpu/spec_decode/rejection_sampler.py"
SAMPLE = "v1/worker/gpu/sample/sampler.py"
RUNNER = "v1/worker/gpu/model_runner.py"
LOADER = "model_executor/model_loader/utils.py"
MARK = "# fastinfer: FI_RUN39 instrumentation"
CAPTURE = "from vllm import fi_run39_capture\n"


def before(anchor, content):
    return anchor, content + anchor


def after(anchor, content):
    return anchor, anchor + content


EDITS = {
    DRAFT: (
        before("from vllm.config import VllmConfig\n", CAPTURE),
        before("    def draft_logits_spec(", """
        if fi_run39_capture.ROUND_PATH:
            if self.top_k != 16:
                raise ValueError("run39 expects selector_top_k=16")
            shape = (self.max_num_reqs, self.num_speculative_steps, self.top_k)
            self.fi_run39_ids = torch.empty(shape, device=device, dtype=torch.long)
            self.fi_run39_scores = torch.empty((*shape, self.top_k), device=device,
                                               dtype=torch.float32)

""".lstrip("\n")),
        after("        candidate_ids, scores = self._prepare_candidates(model_output, num_reqs)\n",
              """        if fi_run39_capture.ROUND_PATH:
            # Fixed-address copies participate in the existing DFlash CUDA graph.
            self.fi_run39_ids[:num_reqs].copy_(candidate_ids)
            self.fi_run39_scores[:num_reqs].copy_(scores)
"""),
    ),
    REJECT: (
        before("from vllm.config import SpeculativeConfig\n", CAPTURE),
        before("            chunk_logprobs = self._get_logprobs_tensors(\n",
               """            if fi_run39_capture.ROUND_PATH:
                assert num_reqs == 1 and not self.enable_adaptive_verification
                fi_run39_capture.verify(processed_logits, input_batch, pos[lo:hi],
                                        draft_sampled[lo:hi], sampled, int(num_sampled[0]))
"""),
    ),
    SAMPLE: (
        before("        if self.trace_replay_state is not None:\n            # Overwrite sampled tokens",
               """        from vllm import fi_run39_capture
        if fi_run39_capture.ROUND_PATH or fi_run39_capture.ALT_PATH:
            fi_run39_capture.ordinary(processed_logits, input_batch, pos, input_ids, sampled)

"""),
    ),
    RUNNER: (
        after("        time_after_load = time.perf_counter()\n",
               """        from vllm import fi_run39_capture
        if fi_run39_capture.ROUTE_PATH:
            from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
                RoutedExpertsCapturer, bind_routed_experts_capturer,
            )
            self._fi_run39_routes = RoutedExpertsCapturer(self.max_num_tokens, self.vllm_config)
            bind_routed_experts_capturer(self.model, self._fi_run39_routes)
"""),
        before("        self.step_timing.forward_start()\n",
               """        if hasattr(self, "_fi_run39_routes") and not (dummy_run or is_profile):
            self._fi_run39_routes.device_buffer[:input_batch.num_tokens].fill_(-1)

"""),
        after("        self.kv_connector.finish_forward()\n",
               """        if hasattr(self, "_fi_run39_routes") and not (dummy_run or is_profile):
            from vllm import fi_run39_capture
            fi_run39_capture.record_routes(self._fi_run39_routes, input_batch)

"""),
        after("        model_runner_output.ec_connector_output = ec_connector_output\n",
              """        from vllm import fi_run39_capture
        if fi_run39_capture.ROUND_PATH and self.speculator is not None and num_spec_tokens:
            fi_run39_capture.proposal(self.speculator, input_batch, draft_tokens,
                                      num_spec_tokens, num_sampled)
"""),
        before("        execution_output = scheduler_output\n",
               """        if hasattr(self, "_fi_run39_routes") and not (dummy_run or is_profile):
            from vllm import fi_run39_capture
            req_id, = scheduler_output.num_scheduled_tokens
            width = fi_run39_capture.request_key(req_id, "route")
            self._fi_dflash_width.forced_cap = int(width) - 1 if width else None

"""),
    ),
    LOADER: (
        before("    finalize_model_weights(model, target_device)\n",
               """    from vllm.fi_run39_hc_quant import simulate_hc
    simulate_hc(model)
"""),
    ),
}


def install(root, helpers):
    updates = {}
    for name, edits in EDITS.items():
        path = root / name
        source = path.read_text()
        if MARK in source:
            if not all(after_text in source for _, after_text in edits):
                raise ValueError(f"partially installed run39 hooks in {name}")
            continue
        for anchor, replacement in edits:
            if source.count(anchor) != 1:
                raise ValueError(f"{name}: missing or ambiguous anchor {anchor!r}")
            source = source.replace(anchor, replacement, 1)
        source += f"\n{MARK}\n"
        compile(source, name, "exec")
        updates[path] = source
    for name in ("capture", "hc_quant"):
        data = (helpers / f"run39_{name}.py").read_text()
        compile(data, name, "exec")
        updates[root / f"fi_run39_{name}.py"] = data
    for path, source in updates.items():
        path.write_text(source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    args = parser.parse_args()
    root = args.root or Path(next(iter(find_spec("vllm").submodule_search_locations)))
    install(root, Path(__file__).resolve().parent)
