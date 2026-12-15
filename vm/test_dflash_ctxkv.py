#!/usr/bin/env python3
"""CUDA gate for the run36 DFlash drafter backport on random weights/inputs.

Runs the patched Qwen3 DFlash2 attention and context methods, the pinned
FlashInfer cache update and the DFlash2 edge scorer/greedy candidate sampler.
The small fixture reads the same cache layout with dense causal attention so
it needs no target model or checkpoint. Run a matched engine parity wave
separately for FlashInfer metadata, verifier scheduling and target outputs.
"""

import argparse
import os
from types import SimpleNamespace


def gate(batches, repeats, cache_dtypes):
    import torch
    from torch import nn
    from torch.nn import functional as f
    from vllm.config import CompilationConfig, VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationMode
    from vllm.forward_context import get_forward_context, set_forward_context
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention
    from vllm.model_executor.models.qwen3_dflash2 import DFlash2Qwen3Model, _score_edges
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend, FlashInferImpl
    from vllm.v1.worker.gpu.spec_decode.dflash2.speculator import CandidateSampler

    torch.manual_seed(36)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    dim, heads, layers, page = 128, 2, 5, 16
    context_rows, query_rows, steps, top_k, vocab, rank = 8, 8, 7, 8, 128, 16
    width = heads * dim

    def random(*shape, scale=1.0):
        return (torch.randn(shape, device=device) * scale).to(dtype)

    class Projection(nn.Linear):
        def __init__(self, inputs, outputs):
            super().__init__(inputs, outputs, bias=False, dtype=dtype, device=device)
            self.quant_method = UnquantizedLinearMethod()
            self.weight.copy_(random(outputs, inputs, scale=inputs**-0.5))

        def forward(self, inputs):
            return super().forward(inputs), None

    def update_cache(layer, key, value, cache, slots):
        FlashInferImpl.do_kv_cache_update(layer.impl, layer, key, value, cache, slots)

    class CacheAttention(nn.Module):
        attn_backend = FlashInferBackend
        kv_sharing_target_layer_name = None
        num_kv_heads = 1
        head_size = dim

        def __init__(self, batch, idx, cache_dtype):
            super().__init__()
            self.layer_name = f"run36.drafter.layers.{idx}.attn"
            self.kv_cache_dtype = cache_dtype
            self.impl = SimpleNamespace(
                dcp_world_size=1,
                kv_sharing_target_layer_name=None,
                nvfp4_fa2=False,
                is_kvcache_nvfp4=False,
                head_size=dim,
                num_kv_heads=1,
                cache_dtype=cache_dtype,
            )
            self.impl.do_kv_cache_update = update_cache
            self._k_scale = torch.tensor(0.5 + idx / 8, device=device)
            self._v_scale = torch.tensor(0.75 + idx / 8, device=device)
            self.kv_cache = torch.zeros(
                (batch, 1, page, 2 * dim),
                device=device,
                dtype=dtype if cache_dtype == "auto" else torch.uint8,
            )
            query_slots = torch.arange(context_rows, page, device=device)
            key_slots = torch.arange(page, device=device)
            self.mask = (key_slots <= query_slots[:, None]) & (
                key_slots != context_rows - 1
            )

        def forward(self, q, k, v):
            if k is not None:
                slots = get_forward_context().slot_mapping[self.layer_name]
                update_cache(
                    self,
                    k.reshape(-1, 1, dim),
                    v.reshape(-1, 1, dim),
                    self.kv_cache,
                    slots,
                )
            cache = self.kv_cache
            if self.kv_cache_dtype != "auto":
                cache = cache.view(torch.float8_e4m3fn).to(dtype)
                k, v = cache.split(dim, -1)
                k, v = k * self._k_scale, v * self._v_scale
            else:
                k, v = cache.split(dim, -1)
            q = q.view(-1, query_rows, heads, dim).transpose(1, 2)
            return (
                f.scaled_dot_product_attention(
                    q,
                    k.expand(-1, heads, -1, -1),
                    v.expand(-1, heads, -1, -1),
                    attn_mask=self.mask,
                )
                .transpose(1, 2)
                .reshape(-1, width)
            )

    def make_layer(batch, index, cache_dtype):
        layer = DFlashQwen3Attention.__new__(DFlashQwen3Attention)
        nn.Module.__init__(layer)
        layer.qkv_proj, layer.o_proj = (
            Projection(width, width + 2 * dim),
            Projection(width, width),
        )
        layer.q_size, layer.kv_size, layer.head_dim, layer.num_kv_heads = (
            width,
            dim,
            dim,
            1,
        )
        layer.q_norm = RMSNorm(dim, dtype=dtype).to(device)
        layer.k_norm = RMSNorm(dim, dtype=dtype).to(device)
        for norm in (layer.q_norm, layer.k_norm):
            norm.weight.copy_(1 + random(dim, scale=0.1))
        layer.rotary_emb = RotaryEmbedding(dim, dim, 512, 10000, True, dtype).to(device)
        layer.v_scale = None
        layer.attn = CacheAttention(batch, index, cache_dtype)
        return SimpleNamespace(self_attn=layer)

    def exercise(batch, cache_dtype):
        config = VllmConfig(
            compilation_config=CompilationConfig(
                mode=CompilationMode.NONE,
                custom_ops=["all"],
            )
        )
        with set_current_vllm_config(config):
            model = DFlash2Qwen3Model.__new__(DFlash2Qwen3Model)
            nn.Module.__init__(model)
            model._context_kv_proj = None
            model.hidden_norm = RMSNorm(width, dtype=dtype).to(device)
            model.layers = [make_layer(batch, i, cache_dtype) for i in range(layers)]
        attns = [layer.self_attn.attn for layer in model.layers]
        config.compilation_config.static_forward_context.update(
            {attn.layer_name: attn for attn in attns}
        )

        pages = page * torch.arange(batch, device=device)[:, None]
        ctx_positions = torch.arange(context_rows, device=device).repeat(batch)
        q_positions = torch.arange(context_rows, page, device=device).repeat(batch)
        ctx_slots = (pages + torch.arange(context_rows, device=device)).flatten()
        q_slots = (pages + torch.arange(context_rows, page, device=device)).flatten()
        ctx_slots[context_rows - 1 :: context_rows] = -1
        q_slots[-1] = -1
        slot_map = {attn.layer_name: q_slots for attn in attns}
        context_input = random(batch * context_rows, width)
        query_input = random(batch * query_rows, width)
        lm_head = random(vocab, width, scale=width**-0.5)
        hidden_proj = random(rank, width, scale=width**-0.5)
        pred, succ = random(vocab, rank, scale=0.1), random(vocab, rank, scale=0.1)
        anchors = torch.randint(vocab, (batch,), device=device)
        sample_pos = q_positions.reshape(batch, query_rows)[:, :steps].flatten()
        index = torch.arange(batch, device=device, dtype=torch.int32).repeat_interleave(
            steps
        )
        temperature = torch.zeros(batch, device=device)
        seeds = torch.zeros(batch, device=device, dtype=torch.int64)
        sampler = CandidateSampler(batch, steps, top_k, device)

        def select_mode(fused):
            os.environ["FI_DFL_CTXKV"] = "1" if fused else "0"
            model._build_fused_kv_buffers()
            assert (model._fused_context_kv_writer is not None) == fused
            assert all(
                layer.self_attn.fuse_qknorm_rope_kv_insert == fused
                for layer in model.layers
            )

        def capture():
            # Warm the cache pointer table and all kernels before graph capture.
            step()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = step()
            return graph, outputs

        def step():
            for attn in attns:
                attn.kv_cache.zero_()
            model.precompute_and_store_context_kv(
                context_input, ctx_positions, ctx_slots
            )
            context = torch.stack([attn.kv_cache for attn in attns])
            hidden = query_input
            with set_forward_context(None, config, slot_mapping=slot_map):
                for layer in model.layers:
                    hidden = hidden + layer.self_attn(q_positions, hidden)
            hidden = hidden.reshape(batch, query_rows, width)[:, :steps].contiguous()
            logits = f.linear(hidden, lm_head).float()
            unary, candidates = logits.topk(top_k, dim=-1)
            fr = f.linear(hidden, hidden_proj)
            scores = _score_edges(pred, succ, candidates, unary, fr, anchors, top_k)
            tokens = torch.empty((batch, steps), device=device, dtype=torch.int64)
            sampler.sample(
                candidates,
                scores,
                batch,
                sample_pos,
                index,
                temperature,
                seeds,
                tokens,
                None,
                False,
            )
            return context, torch.stack([a.kv_cache for a in attns]), tokens

        def ulp_rank(raw, values):
            # Consecutive finite values have consecutive ranks, with ±0 sharing
            # a rank. This counts steps even across exponent boundaries.
            storage = torch.int16 if cache_dtype == "auto" else torch.int8
            bits = raw.view(storage).int()
            magnitude = bits & torch.iinfo(storage).max
            rank = torch.where(bits < 0, -magnitude, magnitude)
            return torch.where(values.isfinite(), rank.float(), values)

        with set_current_vllm_config(config):
            # Keep the fused writer alive with its captured graph.
            select_mode(False)
            reference_graph, reference = capture()
            select_mode(True)
            fused_graph, actual = capture()

            matches = count = 0
            max_key_error = 0.0
            for trial in range(repeats):
                context_input.copy_(random(*context_input.shape))
                query_input.copy_(random(*query_input.shape))
                anchors.random_(vocab)
                ctx_positions.add_(1)
                q_positions.add_(1)
                reference_graph.replay()
                fused_graph.replay()
                checks = []
                for name, snapshot, start, end in (
                    ("context snapshot", 0, 0, page),
                    ("context after query", 1, 0, context_rows),
                    ("query", 1, context_rows, page),
                ):
                    for layer in range(layers):
                        for kv, offset in (("K", 0), ("V", dim)):
                            rows = slice(start, end)
                            columns = slice(offset, offset + dim)
                            a, b = (
                                cache[snapshot][layer, :, :, rows, columns]
                                for cache in (actual, reference)
                            )
                            x, y = a, b
                            if cache_dtype != "auto":
                                x, y = (t.view(torch.float8_e4m3fn) for t in (a, b))
                            x, y = x.float(), y.float()
                            error = (x - y).abs()
                            max_abs, worst = error.flatten().max(dim=0)
                            max_abs = max_abs.item()
                            max_rel = (error / y.abs()).where(error != 0, 0.0).max()
                            block_head, col = divmod(worst.item(), dim)
                            block_head, row = divmod(block_head, end - start)
                            block, head = divmod(block_head, a.shape[1])
                            label = f"B={batch} cache={cache_dtype} replay={trial} {name} {kv}"
                            print(
                                f"{label}: max abs={max_abs:.6g} "
                                f"max rel={max_rel.item():.6g} "
                                f"worst (layer, row, head, dim)="
                                f"{(layer, block * page + start + row, head, col)}",
                                flush=True,
                            )
                            if kv == "K":
                                max_key_error = max(max_key_error, max_abs)
                            checks.append((name, layer, kv, label, a, b, x, y))

                # Print every layer's diagnostics before any comparison can fail.
                for name, layer, kv, label, a, b, x, y in checks:
                    atol, rtol = (
                        (0.025, 0.025) if cache_dtype == "auto" else (0.035, 0.14)
                    )
                    if name == "context snapshot" and kv == "V":
                        x, y, atol, rtol = a, b, 0, 0
                    elif name == "query" and layer == 0:
                        # Both paths start from the same query input in layer 0.
                        x, y = ulp_rank(a, x), ulp_rank(b, y)
                        atol, rtol = 2, 0
                        label += " (cache ULPs)"
                    elif name == "query":
                        # Earlier attention outputs feed later query projections.
                        # Budget the expected ~1% accumulated drift as one extra
                        # percentage point relative to the reference, with 1% of
                        # its RMS as an absolute allowance near zero.
                        atol += 0.01 * y.square().mean().sqrt().item()
                        rtol += 0.01
                    elif cache_dtype == "auto":
                        x, y = a, b
                    torch.testing.assert_close(
                        x,
                        y,
                        atol=atol,
                        rtol=rtol,
                        msg=lambda msg: f"{msg}\n{label}, layer={layer}",
                    )
                matches += (actual[2] == reference[2]).sum().item()
                count += actual[2].numel()
        ratio = matches / count
        print(
            f"B={batch} cache={cache_dtype}: max |ΔK|={max_key_error:.6g}, "
            f"greedy proposals={matches}/{count} ({ratio:.3%})"
        )
        return matches, count

    with torch.inference_mode():
        totals = [
            exercise(batch, cache_dtype)
            for cache_dtype in cache_dtypes
            for batch in batches
        ]
    matches, count = map(sum, zip(*totals))
    if matches / count < 0.999:
        raise SystemExit(
            f"Proposal agreement failed the 99.9% gate ({matches}/{count})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument(
        "--cache-dtypes",
        nargs="+",
        choices=("auto", "fp8_e4m3"),
        default=["auto", "fp8_e4m3"],
    )
    options = parser.parse_args()
    if not 1 <= options.repeats <= 480 or any(batch < 1 for batch in options.batches):
        parser.error("repeats must be 1–480 and batch sizes must be positive")
    gate(options.batches, options.repeats, options.cache_dtypes)
