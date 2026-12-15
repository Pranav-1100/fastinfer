"""Measure run32 arm E's HC drift criteria for group-64 simulated weights."""
import argparse
import json
from pathlib import Path
from shutil import disk_usage

from run39_hc_quant import MODES, hc_weights, simulated_weight
from test_k30 import Checkpoint, Projection, hc_projections, normalized_errors, vllm_context

GATES = (0.012, 0.08, 0.08)


def cases():
    attn_d, attn_u, moe_d, moe_u = hc_projections((0,), n=272)
    prefix = "model.language_model.hyper_connection_mixer."
    final_d = Projection("final_down", (prefix + "input_mix_weight_down.weight",), 256, 8192)
    final_u = Projection("final_up", (prefix + "input_mix_weight_up.weight",), 8192, 256)
    for label, down, up in (("attn", attn_d, attn_u), ("moe", moe_d, moe_u), ("final", final_d, final_u)):
        norm = up.weight_keys[0].removesuffix("input_mix_weight_up.weight") + "hc_norm.weight"
        yield label, down, up, norm


def prepare(repo, revision, dest):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    index = hf_hub_download(repo, "model.safetensors.index.json", revision=revision, local_dir=dest)
    weights = json.loads(Path(index).read_text())["weight_map"]
    keys = [key for _, down, up, norm in cases() for key in (*down.weight_keys, *up.weight_keys, norm)]
    shards = sorted({weights[key] for key in keys})
    files = HfApi().model_info(repo, revision=revision, files_metadata=True, timeout=30).siblings
    sizes = {item.rfilename: item.size for item in files}
    required = sum(sizes[shard] for shard in shards if not (dest / shard).is_file())
    if disk_usage(dest).free < required + 15_000_000_000:
        raise RuntimeError("free space below selected HC shards plus 15 GB")
    print(f"RUN39 B pinned HC gate shards: {shards}", flush=True)
    snapshot_download(repo, revision=revision, allow_patterns=shards, local_dir=dest, max_workers=3)


def gate(model, path, out):
    import torch
    from hc_reference import hc
    from vllm.models.qwen4_exp.nvidia.hyperconnection import GatedResidual, HyperConnectionConfig
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput

    checkpoint = Checkpoint(path)
    worst = {mode: [0.0] * 3 for mode in ("off", *MODES)}
    oracle_errors = {mode: 0.0 for mode in worst}
    config = HyperConnectionConfig(hc_count=4, hidden_size=2048, hc_lowrank=256, hc_per_branch_norm=True,
                                   params_dtype=torch.bfloat16, rms_norm_eps=1e-6)
    with vllm_context(model), out.open("w", buffering=1) as stream:
        for label, down, up, norm_key in cases():
            inject = label != "final"
            module = GatedResidual(config, use_combine=inject, prefix=f"run39_gate_{label}")
            weights = hc_weights(module)
            base = [checkpoint.load(proj) for proj in (down, up)]
            with checkpoint.open(checkpoint.path / checkpoint.files[norm_key], framework="pt", device="cpu") as shard:
                module.hc_norm.weight.copy_(shard.get_tensor(norm_key))
            norm = module.hc_norm.weight.float().cpu().numpy()
            rows = [torch.randn((9, n + 8), device="cuda", dtype=torch.bfloat16)[:, :n]
                    for n in (8192, 2048, 4, 2048, 1)]
            cpu_rows = [x.float().cpu().numpy() for x in rows]
            stock = {}
            for mode in worst:
                effective = base if mode == "off" else [
                    simulated_weight(w, mode) for w in base]
                for dst, src in zip(weights, effective):
                    dst.copy_(src)
                wd, wu = [w.float().cpu().numpy() for w in effective]
                for mix_only in (False, True):
                    for m in range(1, 10):
                        res, routed, previous, shared, mix_gate = [x[:m] for x in rows]
                        if mix_only:
                            got = module.mix(res)
                        else:
                            if label == "moe":
                                routed = GatedSharedMoEOutput(routed, shared, mix_gate.contiguous())
                            got = module.combine_and_mix(res, routed, previous if inject else None)
                        c_res, block, prev, c_shared, c_gate = [x[:m] for x in cpu_rows]
                        opts = dict(inject=inject, stock_final=not inject, eps=config.rms_norm_eps)
                        if not mix_only:
                            opts.update(block=block, previous=prev if inject else None)
                            if label == "moe":
                                opts.update(shared=c_shared, gate=c_gate)
                        ref = hc(c_res, norm, wd, wu, **opts)
                        if mode == "off":
                            stock[mix_only, m] = tuple(x.clone() if x is not None else None for x in got)
                        for i, (value, oracle, control) in enumerate(zip(got, ref, stock[mix_only, m])):
                            if oracle is None:
                                assert value is control is None
                                continue
                            oracle_error = max(normalized_errors(value, torch.as_tensor(oracle, device="cuda")))
                            drift = normalized_errors(value, control)
                            if m <= 8:
                                worst[mode][i] = max(worst[mode][i], *drift)
                                oracle_errors[mode] = max(oracle_errors[mode], oracle_error)
                            stream.write(json.dumps(dict(mode=mode, site=label, M=m, mix_only=mix_only,
                                                         output=i, drift_max=drift[0], drift_l2=drift[1],
                                                         drift_limit=GATES[i], oracle_error=oracle_error),
                                                    allow_nan=False) + "\n")
    return {mode: dict(worst_by_output=values, limits=GATES, max_oracle_error=oracle_errors[mode],
                       passes=oracle_errors[mode] <= 0.012 and all(v <= g for v, g in zip(values, GATES)))
            for mode, values in worst.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", nargs=2, metavar=("REPO", "REVISION"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.prepare:
        prepare(*args.prepare, args.weights)
    else:
        summary = gate(args.model, args.weights, args.out)
        args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
