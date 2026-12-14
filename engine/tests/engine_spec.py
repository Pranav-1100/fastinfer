r"""Exact greedy Qwen4 MTP decoding on fastinfer's dense QSA path.

On the G4 VM, rebuild the v2 cubin from the current source, then run:

  cd /content/fi
  /usr/local/cuda/bin/nvcc -O3 -cubin -gencode arch=compute_120a,code=sm_120a \
    -o engine/kernels/fi_kernels_v2_sm120a.cubin engine/kernels/fi_kernels_v2.cu
  .venv/bin/python engine/tests/engine_spec.py /content/models/Qwen4-35B-A3B \
    engine/kernels/fi_kernels_sm120a.cubin engine/kernels/fi_kernels_v2_sm120a.cubin \
    engine/kernels/qsa_sm120a.cubin --fuse --hc-v2 --glue --moe-c12 --ref-moe kernel \
    --k all --draft-head bf16 --n 64 --vllm-run runs/nospec.jsonl --out runs/engine_spec.json

The same BF16 command supports sm80 with the corresponding cubins. Use --n 256
for a longer smoke run, --k 7 for eight-row verification, or --draft-head fp8
for the G4 weight-only E4M3 head.
The dense QSA kernels cover contexts up to 2051 tokens, including the verify
suffix. MTP uses all causal keys in this range.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys
import time

import torch

from engine_step import (
    BF, DENSE_LIMIT, EOS, F32, FINAL, H, HC, ROOT, STREAMS, V,
    Model, Module, PositionReplay, Reference, Replay, Step,
    gpu, load_prompts, matched_prefix, optional_cubin, prefill, read_jsonl,
    timings, write_report,
)


VLLM_G4 = {"plain": 153.0, "exact_mtp3": 235.0, "exact_dflash2": 220.8}
# Same run 6 G4 benchmark, rounded per kind in the run 6 results.
VLLM_G4_BY_KIND = {
    "prose": dict(plain=153, exact_mtp3=179, exact_dflash2=144),
    "chat": dict(plain=153, exact_mtp3=216, exact_dflash2=188),
    "code": dict(plain=153, exact_mtp3=314, exact_dflash2=388),
    "math": dict(plain=156, exact_mtp3=328, exact_dflash2=487),
    "json": dict(plain=156, exact_mtp3=335, exact_dflash2=523),
}


class PromptReference(Reference):
    """Run the same prefill as engine_step, saving the pre-final HC streams."""

    prompt_carry = None

    def prefill_with_carry(self, prompt):
        self.prompt_carry = gpu((len(prompt), HC))
        self.final_norm = self.W.get(FINAL + "hc_norm.weight")
        try:
            return prefill(self, prompt), self.prompt_carry
        finally:
            self.prompt_carry = None

    def hc_norm(self, x, weight):
        if self.prompt_carry is not None and weight is self.final_norm:
            self.prompt_carry[self.p].copy_(x)
        return super().hc_norm(x, weight)


class VerifyStep(Step):
    """Fixed-width target verification with one snapshot after each causal row."""

    snapshot_gdn = True

    def __init__(self, model, rows, capacity):
        super().__init__(model, rows, capacity)
        self.layer_slot = {i: slot for slot, i in enumerate(self.gdn_layers)}
        # Each complete row is contiguous across layers for a two-copy commit.
        self.committed_conv = gpu((len(self.conv), HC, 3))
        self.committed_recur = gpu((len(self.recur), 32, 128, 128), F32)
        self.conv = {i: self.committed_conv[j] for i, j in self.layer_slot.items()}
        self.recur = {i: self.committed_recur[j] for i, j in self.layer_slot.items()}
        self.conv_rows = gpu((rows, *self.committed_conv.shape))
        self.recur_rows = gpu((rows, *self.committed_recur.shape), F32)
        self.ple_before = torch.empty_like(self.ple_state)
        self.mtp_hidden = gpu((rows, HC))

    def gdn_update(self, i, qkv, a, b, wconv, alog, bias, state_slot):
        slot = self.layer_slot[i]
        self.launch(self.model.v2, "gdn_conv_snapshots", (HC // 64,), (64,),
                    [qkv, wconv, self.conv[i], self.conv_rows[0, slot],
                     self.gdn_u, self.m, self.conv_rows.stride(0)])
        self.launch(self.model.v2, "gdn_recur_snapshots", (8, 32), (128,),
                    [self.gdn_u, a, b, alog, bias, self.recur[i], self.recur_rows[0, slot],
                     self.gdn_pre, self.m, self.recur_rows.stride(0)])

    def ple(self, x):
        self.ple_before.copy_(self.ple_state)
        return super().ple(x)

    def hc_mix(self, x, weights, *, slot=0, pending=None, combined=None, final=False):
        if final and self.model.hc_v2:
            combined = self.mtp_hidden  # the fused mixer materializes the pending MoE combine
        hidden = super().hc_mix(x, weights, slot=slot, pending=pending,
                                combined=combined, final=final)
        if final and not self.model.hc_v2:
            self.mtp_hidden.copy_(x)
        return hidden

    def commit(self, rows):
        if not 1 <= rows <= self.m:
            raise ValueError(f"cannot commit {rows} of {self.m} verification rows")
        self.committed_conv.copy_(self.conv_rows[rows - 1])
        self.committed_recur.copy_(self.recur_rows[rows - 1])
        if rows < self.m:
            # The final window contains all M newly generated C values (M <= 8,
            # window = 9). Keep its first 'rows' new entries, after the old tail.
            kept = self.ple_state[:, 9 - self.m:9 - self.m + rows]
            self.ple_state.copy_(torch.cat((self.ple_before[:, rows:], kept), dim=1))
        # QSA prep overwrites the suffix at the next position. Attention only
        # reads keys/values at or before the position of each query.


class DraftHead(Step):
    gdn_layers = qsa_layers = ()

    def __init__(self, model, precision, mixer):
        super().__init__(model, 1, 1)
        self.mixer = mixer
        self.fp8 = None
        if precision == "fp8":
            self.fp8 = gpu((V, H), torch.float8_e4m3fn)
            self.scales = gpu((V,), F32)
            limit = torch.finfo(self.fp8.dtype).max
            weight = model.g("lm_head.weight")
            for start in range(0, V, 4096):
                rows = slice(start, start + 4096)
                values = weight[rows].float()
                scales = (values.abs().amax(-1) / limit).clamp_min(torch.finfo(F32).tiny)
                self.scales[rows].copy_(scales)
                self.fp8[rows].copy_((values / scales[:, None]).clamp(-limit, limit))

    def predict(self, carry):
        h = self.hc_mix(carry, self.mixer, final=True)
        if self.fp8 is not None:
            logits = self.dense_out.view(1, V)
            self.launch(self.model.v2, "draft_head_fp8", ((V + 3) // 4,), (128,),
                        [self.fp8, self.scales, h, logits, V, H])
        else:
            logits = self.dense(self.model.head, h, "mtp_lm_head", raw=True).to(BF).float()
        self.launch(self.model.legacy, "argmax_rows", (1,), (1024,), [logits, V, self.top])
        return h, logits


class DraftStep(Step):
    gdn_layers = ()
    qsa_layers = (0,)

    def __init__(self, model, rows, capacity, weights, head, kv):
        super().__init__(model, rows, capacity)
        self.weights, self.head = weights, head
        self.kv[0] = kv
        self.input_hidden = torch.zeros((rows, HC), device="cuda", dtype=BF)
        self.tokens.zero_()
        self.en, self.hn = gpu((rows, H)), gpu((rows, HC))
        self.projected, self.carry = gpu((rows, HC)), gpu((rows, HC))

    def run(self, pos, mode, *, state_slot=None, predict=True):
        en_w, hn_w, e_proj, h_proj, hc_attn, attn, hc_mlp, moe = self.weights
        # The hidden RMS spans all four streams before the shared 2048-wide FC.
        self.launch(self.model.v2, "mtp_pre_fc_norms", (2, self.m), (256,),
                    [self.model.embed, self.tokens, self.input_hidden, en_w, hn_w, self.en, self.hn])
        hn = self.hn.view(self.m, STREAMS, H)
        embedded = self.dense(e_proj, self.en, "mtp_fc_embedding", aux=True)
        streams = self.projected.view(self.m, STREAMS, H)
        for s in range(STREAMS):
            projected = self.dense(h_proj, hn[:, s].contiguous(), "mtp_fc_hidden")
            streams[:, s].copy_((embedded.float() + projected.float()).to(BF))
        x = self.projected
        a = self.qsa(0, self.hc_mix(x, hc_attn), pos, attn, mode, None)
        if self.model.hc_v2:
            h = self.hc_mix(x, hc_mlp, slot=1, pending=a, combined=self.combined[0])
            x, slot = self.combined[0], 1
        else:
            x = self.hc_combine(x, a)
            h, slot = self.hc_mix(x, hc_mlp), 0
        self.hc_combine(x, self.moe(h, moe, mode, None), slot=slot, out=self.carry)
        if predict:
            return self.head.predict(self.carry[-1:])


class Drafter:
    """A shared MTP KV cache, with one draft-prefill graph per committed width."""

    def __init__(self, model, capacity, max_k, precision, mode):
        self.mode = mode
        prefix = next((p for p in ("model.mtp.", "mtp.")
                       if p + "fc_embedding.weight" in model.ref.W.idx), None)
        if prefix is None:
            raise ValueError("checkpoint has no native MTP head (model.mtp.* or mtp.*)")
        layer = prefix + "layers.0."
        weights = (model.g(prefix + "pre_fc_norm_embedding.weight"),
                   model.g(prefix + "pre_fc_norm_hidden.weight"),
                   model.pack(prefix + "fc_embedding.weight"), model.pack(prefix + "fc_hidden.weight"),
                   model.hc_weights(layer + "attn_hyper_connection."), model.qsa_weights(layer),
                   model.hc_weights(layer + "mlp_hyper_connection."), model.moe_weights(layer))
        self.head = DraftHead(model, precision, model.hc_weights(prefix + "hyper_connection_mixer.", inject=False))
        kv = (gpu((capacity, 2, 256)), gpu((capacity, 2, 256)))
        self.widths = tuple(DraftStep(model, m, capacity, weights, self.head, kv)
                            for m in range(1, max_k + 2))
        self.graphs = tuple(PositionReplay(step, 0, mode, lambda: step.run(0, mode))
                            for step in self.widths)
        for graph in self.graphs:
            graph.run_at(0)
        self.proposals = gpu((max_k,), torch.int32)

    @staticmethod
    def stage(step, hidden, tokens):
        step.input_hidden.copy_(hidden)
        step.tokens.copy_(tokens)

    def prefill(self, hidden, next_tokens):
        """Prime MTP at q with target H[q] and committed token x[q+1]."""
        tokens = torch.tensor(next_tokens, dtype=torch.int64, device="cuda")
        width = len(self.widths)
        for pos in range(0, len(next_tokens), width):
            end = min(pos + width, len(next_tokens))
            step = self.widths[end - pos - 1]
            self.stage(step, hidden[pos:end], tokens[pos:end])
            step.run(pos, self.mode, predict=end == len(next_tokens))
        # Drafts may overwrite positions after the prompt. Retain the immutable
        # prompt seed separately so each k can restart from the same prompt KV.
        return self.head.top.clone(), step.carry[-1:].clone()

    def propose(self, k, pos, seed, previous, committed):
        if previous is None:
            token, carry = seed
        else:
            graph = self.graphs[committed - 1]
            step = graph.step
            self.stage(step, previous.mtp_hidden[:committed], previous.top[:committed])
            graph.set_position(pos - committed)
            graph.launch()
            token, carry = self.head.top, step.carry[-1:]
        self.proposals[:1].copy_(token)
        single = self.graphs[0]
        for j in range(1, k):
            self.stage(single.step, carry, token)
            single.set_position(pos + j - 1)
            single.launch()
            token, carry = self.head.top, single.step.carry
            self.proposals[j:j + 1].copy_(token)
        return self.proposals[:k]


def greedy_commit(drafts, target, remaining):
    """Return emitted tokens and how many of them came from matched drafts."""
    matched = matched_prefix(drafts, target)
    tokens = []
    for token in target[:min(matched + 1, remaining)]:
        tokens.append(token)
        if token in EOS:
            break
    return tokens, min(matched, len(tokens))


def state_checks(batch, plain, start, end):
    """Compare newly committed KV plus all recurrent state with the scalar path."""
    yield "ple_conv", batch.ple_state, plain.ple_state
    conv, recur = plain.conv, plain.recur
    if plain.swap_gdn:
        conv, recur = plain.conv_banks[plain.state_slot], plain.recur_banks[plain.state_slot]
    for i in batch.conv:
        yield f"gdn_conv.{i}", batch.conv[i], conv[i]
        yield f"gdn_recur.{i}", batch.recur[i], recur[i]
    for i in batch.kv:
        for name, a, b in zip(("keys", "values"), batch.kv[i], plain.kv[i]):
            yield f"qsa_{name}.{i}", a[start:end], b[start:end]


def bitwise_scalar(a, b):
    # Compare signed zero and NaN payloads as well as ordinary values, without
    # a device synchronization for each tensor.
    dtype = torch.int16 if a.dtype == BF else torch.int32
    return (a.view(dtype) == b.view(dtype)).all()


def run_case(ref, first, n, seed, drafter, verify, plain):
    batch, scalar = verify.step, plain.step
    k = batch.m - 1
    batch.load(ref)
    scalar.load(ref)
    torch.cuda.synchronize()
    first_pos = ref.p
    ids, plain_ids = [first], [first]
    rounds, plain_us, plain_wall = [], [], []
    draft_start, draft_end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    commit_end = torch.cuda.Event()
    previous = None
    committed = 0
    failure = None
    while len(ids) < n and ids[-1] not in EOS:
        start = time.perf_counter()
        pos = first_pos + len(ids) - 1
        draft_start.record()
        proposals = drafter.propose(k, pos, seed, previous, committed)
        draft_end.record()
        drafts = proposals.tolist()
        # ids[-1] is the pending bonus/correction. It has been emitted, but
        # the committed target state and PLE predecessors end one token before it.
        batch.stage([ids[-1], *drafts], ref.hist[-2:] + ids[-3:-1])
        verify_us = verify.run_at(pos)
        predictions = batch.top.tolist()
        emitted, accepted = greedy_commit(drafts, predictions, n - len(ids))
        committed = len(emitted)
        batch.commit(committed)
        commit_end.record()
        commit_end.synchronize()
        wall = time.perf_counter() - start
        rounds.append({"drafts": k, "accepted_drafts": accepted, "emitted": committed,
                       "wall_s": wall, "verify_us": verify_us,
                       "draft_us": 1000 * draft_start.elapsed_time(draft_end)})
        ids.extend(emitted)
        previous = batch

        # Independently greedy-decode the same number of steps with engine_step
        # and compare every committed boundary. Audit time is outside round timing.
        checks = []
        for row in range(committed):
            scalar_start = time.perf_counter()
            scalar.stage([plain_ids[-1]], ref.hist[-2:] + plain_ids[-3:-1])
            plain_us.append(plain.run_at(pos + row))
            plain_ids.append(int(scalar.top.item()))
            plain_wall.append(time.perf_counter() - scalar_start)
            checks.append((f"logits.{pos + row}", bitwise_scalar(verify.logits[row], plain.logits[0])))
            if plain_ids[-1] != emitted[row]:
                break
        tokens_identical = ids == plain_ids
        if tokens_identical:
            checks.extend((label, bitwise_scalar(a, b))
                          for label, a, b in state_checks(batch, scalar, pos, pos + committed))
        failures = [label for (label, _), ok in zip(checks, torch.stack([ok for _, ok in checks]).tolist())
                    if not ok]
        if failures or not tokens_identical:
            failure = {"round_position": pos, "mismatched_tensors": failures,
                       "first_token_mismatch": None if tokens_identical else matched_prefix(ids, plain_ids)}
            break

    return {"k": k, "token_ids": ids, "plain_token_ids": plain_ids,
            "tokens_identical": ids == plain_ids, "committed_state_and_logits_bitwise": failure is None,
            "passed": failure is None, "failure": failure, "rounds": rounds,
            "plain": timings(plain_us, plain_wall)}


def summarize(rounds, vllm=VLLM_G4):
    count = len(rounds)
    emitted = sum(r["emitted"] for r in rounds)
    accepted = sum(r["accepted_drafts"] for r in rounds)
    proposed = sum(r["drafts"] for r in rounds)
    wall_s = sum(r["wall_s"] for r in rounds)
    graph_us = sum(r["draft_us"] + r["verify_us"] for r in rounds)
    tps = emitted / wall_s if wall_s else None
    return {
        "round_count": count, "emitted_after_prefill": emitted, "drafts": proposed,
        "accepted_drafts": accepted, "accepted_drafts_mean": accepted / count if count else None,
        "acceptance_fraction": accepted / proposed if proposed else None,
        "acceptance_histogram": dict(sorted(Counter(r["accepted_drafts"] for r in rounds).items())),
        "emitted_per_round": emitted / count if count else None,
        "round_ms_mean": 1000 * wall_s / count if count else None,
        "round_ms_median": 1000 * statistics.median(r["wall_s"] for r in rounds) if count else None,
        "draft_ms_mean": sum(r["draft_us"] for r in rounds) / (1000 * count) if count else None,
        "verify_ms_mean": sum(r["verify_us"] for r in rounds) / (1000 * count) if count else None,
        "draft_verify_gpu_tok_s": emitted * 1e6 / graph_us if graph_us else None,
        "decode_tok_s_including_host": tps,
        "ratios_vs_vllm_g4": {name: tps / value for name, value in vllm.items()} if tps else {},
    }


@torch.inference_mode()
def benchmark(args):
    ks = (1, 2, 3, 4) if args.k == "all" else (int(args.k),)
    prompts, trace = load_prompts(args.model_dir, args.vllm_run)
    path = next(p for p in (ROOT / "bench/prompts_smoke.jsonl", ROOT / "prompts_smoke.jsonl") if p.is_file())
    kinds = {r["id"]: r["kind"] for r in read_jsonl(path)}
    capacity = max(len(prompt) for _, prompt, _ in prompts) + max(1, args.n - 1) + max(ks)
    if capacity > DENSE_LIMIT:
        raise ValueError(f"verification needs {capacity} positions, beyond the dense QSA limit {DENSE_LIMIT}")
    if args.draft_head == "fp8" and torch.cuda.get_device_capability()[0] != 12:
        raise ValueError("--draft-head fp8 requires sm_120")
    cubins = {name: optional_cubin(args.v2_cubin, stem, getattr(args, name))
              for name, stem in (("hc_v2", "fi_hc_v2"), ("moe_c12", "moe_c12_v2"), ("glue", "fi_glue"))}
    ref = PromptReference(args.model_dir, args.ref_moe, host_experts=args.moe_c12)
    model = Model(ref, Module(args.fi_kernels_cubin), Module(args.v2_cubin), Module(args.qsa_cubin),
                  args.c12 is not None, args.fuse,
                  **{name: Module(path) for name, path in cubins.items() if path})
    mode = "fused" if model.fuse else "unfused"
    drafter = Drafter(model, capacity, max(ks), args.draft_head, mode)
    scalar = Step(model, 1, capacity)
    plain = None
    verifiers = {}
    cases = []
    report = {"gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
              "n": args.n, "ks": ks, "draft_head": args.draft_head,
              "prompt_trace": str(trace) if trace else None, "capacity": capacity,
              "dense_c12": model.compressed, "fuse": args.fuse, "hc_v2": args.hc_v2,
              "glue": args.glue, "moe_c12": args.moe_c12, "ref_moe": args.ref_moe,
              "vllm_g4_decode_tok_s": VLLM_G4, "vllm_g4_by_kind": VLLM_G4_BY_KIND,
              "cases": cases, "partial": True}
    for ident, prompt, _ in prompts:
        print(f"{ident} prefill ({len(prompt)} tokens)", flush=True)
        logits, carry = ref.prefill_with_carry(prompt)
        model.legacy.launch("argmax_rows", (1,), (1024,), [logits.float(), V, scalar.top])
        first = int(scalar.top.item())
        seed = drafter.prefill(carry, prompt[1:] + [first])
        if plain is None:
            plain = Replay(scalar, ref, first, mode=mode)
            plain.run_at(ref.p)
            if scalar.swap_gdn:
                plain.run_at(ref.p)
            for k in ks:
                verifiers[k] = Replay(VerifyStep(model, k + 1, capacity), ref, first, mode=mode)
                verifiers[k].run_at(ref.p)
        for k in ks:
            case = run_case(ref, first, args.n, seed, drafter, verifiers[k], plain)
            summary = summarize(case["rounds"], VLLM_G4_BY_KIND.get(kinds[ident], VLLM_G4))
            case.update(id=ident, kind=kinds[ident], prompt_token_ids=prompt, summary=summary)
            cases.append(case)
            status = "PASS" if case["passed"] else f"FAIL {case['failure']}"
            print(f"{ident} k={k} {status} | accepted {summary['accepted_drafts_mean'] or 0:.2f}"
                  f" | round {summary['round_ms_mean'] or 0:.2f} ms"
                  f" | {summary['decode_tok_s_including_host'] or 0:.1f} tok/s", flush=True)
            if args.out:
                write_report(args.out, report)
    report["summary"] = {}
    for k in ks:
        selected = [case for case in cases if case["k"] == k]
        report["summary"][k] = {
            "overall": summarize([r for case in selected for r in case["rounds"]]),
            "by_kind": {kind: summarize([r for case in selected if case["kind"] == kind for r in case["rounds"]],
                                        VLLM_G4_BY_KIND.get(kind, VLLM_G4))
                        for kind in sorted(set(kinds.values()))},
            "passed": all(case["passed"] for case in selected),
        }
    report.update(partial=False, passed=all(case["passed"] for case in cases))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("fi_kernels_cubin")
    parser.add_argument("v2_cubin")
    parser.add_argument("qsa_cubin")
    parser.add_argument("--c12", nargs="?", const=True, type=Path, metavar="LEGACY_MOE_CUBIN",
                        help="enable dense c12 in the target and shared BF16 drafter head")
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--hc-v2", action="store_true")
    parser.add_argument("--glue", action="store_true")
    parser.add_argument("--moe-c12", action="store_true")
    parser.add_argument("--ref-moe", choices=("original", "kernel"), default="original")
    parser.add_argument("--n", type=int, default=64, help="maximum generated tokens per prompt")
    parser.add_argument("--k", choices=("1", "2", "3", "4", "7", "all"), default="all",
                        help="draft tokens per round; all runs widths 1 through 4")
    parser.add_argument("--draft-head", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--vllm-run", type=Path, help="use exact chat-templated IDs from a smoke trace")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be at least 1")
    result = benchmark(args)
    if args.out:
        write_report(args.out, result)
    else:
        print(json.dumps(result, indent=2))
    print(json.dumps(result["summary"]), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
