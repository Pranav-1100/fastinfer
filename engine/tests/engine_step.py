"""Qwen4-35B-A3B BF16 decode on the fastinfer cubins.

python engine_step.py MODEL FI_CUBIN V2_CUBIN QSA_CUBIN [--c12] [--fuse] [--hc-v2]
    [--moe-c12] [--glue] [--ref-moe kernel] [--n 64] [--out report.json]

The optional cubins are resolved next to V2_CUBIN using the same architecture suffix.
The QSA cubin and fi_ref cover the dense-equivalent context (up to 2051 tokens).
"""

import argparse
from collections import Counter
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import weakref

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "bench")]
import c12
from cu import Module, _ck, _cuda
import fi_ref
import moe_c12_encode

BF, F32 = torch.bfloat16, torch.float32
H, L, I, TOPK, V, STREAMS = fi_ref.H, fi_ref.L, fi_ref.I, fi_ref.TOPK, fi_ref.V, fi_ref.HCN
HC = H * STREAMS
P = "model.language_model."
PLE = P + "layers.1.ple."
FINAL = P + "hyper_connection_mixer."
EOS = (fi_ref.EOS, 248046)
DENSE_LIMIT, QSA_TILE, EARLY = 2051, 32, 4
QSA_LAYERS = tuple(range(3, L, 4))
C12_KEYS = ("mant", "expn", "esc_off", "esc_idx", "esc_val", "e0")
NULL = ("u64", 0)
TORCH_OPS = (
    "token gather and HC stream replication",
    "FP32/BF16 projection boundary casts",
    "PLE host hash and lookup, small gate/norms, dilated conv, and residual",
    "shared expert SiLU product and FP32 shared/routed blend",
    "state and input copies",
)
NUMERICS = (
    "moe_router_topk_v2 breaks ties by expert ID; torch.topk does not guarantee this order.",
    "The CUDA kernels use their own FP32 reduction orders and fused operations.",
)


def gpu(shape, dtype=BF):
    return torch.empty(shape, dtype=dtype, device="cuda")


def tap(trace, name, value):
    if trace is not None:
        trace.append((name, value.to(BF).flatten().clone()))
    return value


class Reference(fi_ref.Ref):
    """Use Ref's forward/state logic with lazy weights and a final hidden tap."""

    def __init__(self, model_dir, moe_mode, host_experts=False):
        self.moe_mode = moe_mode
        self.host_experts = host_experts
        self.trace = None
        self.W = fi_ref.Weights(model_dir)
        self.P = P
        prefix = PLE + "ple_embedding."
        self.mult, self.off, self.size = (
            self.W.get(prefix + name, "cpu").tolist()
            for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
        )
        self.shards = [self.W.get(prefix + f"ngram_embedding.shard_{i}.weight", "cpu")
                       for i in range(128)]
        self.rows_per_shard = self.shards[0].shape[0]
        self.reset()

    def traced_step(self, token):
        self.trace = trace = []
        try:
            return self.step(token), trace
        finally:
            self.trace = None

    def hc_norm(self, X, w):
        return tap(self.trace, "hc_norm", super().hc_norm(X, w))

    def hc_mix(self, Xn, pfx, inject):
        y, inj = super().hc_mix(Xn, pfx, inject)
        if not inject:
            self.hidden = y
        return tap(self.trace, "hc_mix", y), inj

    def hc_combine(self, R, B, inj):
        return tap(self.trace, "hc_combine", super().hc_combine(R, B, inj))

    def ple(self, X, x, t1, t2):
        return tap(self.trace, "ple", super().ple(X, x, t1, t2))

    def gdn(self, i, x):
        return tap(self.trace, "gdn", super().gdn(i, x))

    def qsa(self, i, x):
        return tap(self.trace, "qsa", super().qsa(i, x))

    def moe(self, i, x):
        kernel_rounding = self.moe_mode == "kernel"
        result = (self.reference_moe(i, x, kernel_rounding)
                  if kernel_rounding or self.host_experts else super().moe(i, x))
        return tap(self.trace, "moe", result)

    def reference_moe(self, i, x, kernel_rounding):
        g, p = self.W.get, self.P + f"layers.{i}.mlp."
        logits = fi_ref.mm(x, g(p + "gate.weight"))
        probs = logits.float().softmax(dim=0)
        if kernel_rounding:
            ids = probs.argsort(descending=True, stable=True)[:TOPK]
            weights = probs[ids]
            total = weights[0]
            for weight in weights[1:]:
                total = total + weight
        else:
            weights, ids = torch.topk(probs, TOPK)
            total = weights.sum()
        weights = weights / total
        if self.host_experts:
            # The compressed engine and the full BF16 reference banks do not
            # fit together on the target GPUs. Load just the selected experts.
            selected = ids.cpu()
            gu = g(p + "experts.gate_up_proj", "cpu").index_select(0, selected).to(x.device)
            down = g(p + "experts.down_proj", "cpu").index_select(0, selected).to(x.device)
            ids = range(TOPK)
        else:
            gu, down = g(p + "experts.gate_up_proj"), g(p + "experts.down_proj")
            ids = ids.tolist()
        acc = torch.zeros(H, dtype=F32, device=x.device)
        for expert, weight in zip(ids, weights):
            gate, up = fi_ref.mm(x, gu[expert]).split(I)
            act = (F.silu(gate.float()) * up.float()).to(BF)
            contribution = weight * fi_ref.mm32(act, down[expert])
            acc = acc + (contribution.to(BF).float() if kernel_rounding else contribution)
        gate = fi_ref.mm(x, g(p + "shared_expert.gate_proj.weight"))
        up = fi_ref.mm(x, g(p + "shared_expert.up_proj.weight"))
        act = (F.silu(gate.float()) * up.float()).to(BF)
        shared = fi_ref.mm(act, g(p + "shared_expert.down_proj.weight"))
        scale = fi_ref.mm(x, g(p + "shared_expert_gate.weight"))
        return acc.to(BF).float() + scale.float().sigmoid() * shared.float()


class Dense:
    """A v2 packed projection, with the split and grid rules from test_v2.py."""

    def __init__(self, module, weight, sms, compressed):
        self.n, self.k = n, k = weight.shape
        tiles = (n + 15) // 16
        gy = 1
        kb8 = k // 128
        while tiles * gy < 2 * sms and gy * 2 <= kb8 and kb8 % (gy * 2) == 0:
            gy *= 2
        self.gy = gy
        self.grid = 8 * sms if tiles >= 16 * sms else tiles
        self.tiny = weight.numel() * weight.element_size() <= 2**20
        self.tiles = tiles
        packed = gpu((tiles * 16 * k,))
        module.launch("permute_mma_v2", (8 * sms,), (256,), [weight, packed, n, k])
        self.suffix = ""
        self.args = (packed,)
        if compressed:
            enc = c12.encode(packed, n, k)
            if not c12.verify(enc, packed, n, k):
                raise RuntimeError(f"c12 round trip failed for {n}x{k}")
            self.args = tuple(enc[key] for key in C12_KEYS)
            self.suffix = "_c12"


class Model:
    def __init__(self, ref, legacy, v2, qsa, compressed, fuse, *, hc_v2=None, moe_c12=None, glue=None):
        self.ref, self.legacy, self.v2, self.qsa = ref, legacy, v2, qsa
        self.hc_v2, self.moe_c12, self.glue = hc_v2, moe_c12, glue
        self.sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        self.compressed = compressed
        self.fuse = fuse
        self.g = g = ref.W.get
        self.partial_size = 1
        self.split_tiles = 1
        self.max_n = 1
        # Encode the largest matrix before loading the expert banks, so encoder
        # scratch does not compete with the resident model.
        self.head = self.pack("lm_head.weight", compress=True)
        self.embed = g(P + "embed_tokens.weight")
        self.no_inject = torch.zeros((STREAMS, HC), device="cuda", dtype=BF)
        self.final = self.hc_weights(FINAL, inject=False)
        self.ple_key = self.pack(PLE + "key_proj.weight")
        self.ple_val = self.pack(PLE + "value_proj.weight")
        self.ple_norms = tuple(g(PLE + f"norm_{which}.weight").view(STREAMS, H)
                               for which in ("key", "query", "conv"))
        self.ple_conv = g(PLE + "conv1d.weight").view(HC, 4)
        self.layers = []
        for i in range(L):
            layer = P + f"layers.{i}."
            hc_attn = self.hc_weights(layer + "attn_hyper_connection.")
            hc_mlp = self.hc_weights(layer + "mlp_hyper_connection.")
            if i in QSA_LAYERS:
                attn = self.qsa_weights(layer)
            else:
                p = layer + "linear_attn."
                projections = self.pack_group(
                    ("gdn_qkv", (p + "in_proj_qkv.weight",), True),
                    ("gdn_z", (p + "in_proj_z.weight",), True),
                    ("gdn_ba", (p + "in_proj_b.weight", p + "in_proj_a.weight"), False),
                )
                attn = (projections, self.pack(p + "out_proj.weight"), g(p + "conv1d.weight"),
                        g(p + "A_log"), g(p + "dt_bias"), g(p + "norm.weight"))
            self.layers.append((hc_attn, attn, hc_mlp, self.moe_weights(layer)))

    def qsa_weights(self, layer):
        p = layer + "self_attn."
        projections = self.pack_group(
            ("qsa_q", (p + "q_proj.weight",), True),
            ("qsa_k", (p + "k_proj.weight",), False),
            ("qsa_v", (p + "v_proj.weight",), False),
            extra=("qsa_index_qk", (p + "indexer.index_qk_proj.weight",), False),
        )
        return (projections, self.pack(p + "o_proj.weight"),
                self.g(p + "q_norm.weight"), self.g(p + "k_norm.weight"))

    def moe_weights(self, layer):
        p = layer + "mlp."
        projections = self.pack_group(
            ("moe_router_proj", (p + "gate.weight",), False),
            ("shared_gate_up", (p + "shared_expert.gate_proj.weight",
                                p + "shared_expert.up_proj.weight"), False),
        )
        return (projections, self.expert_weights(p + "experts.gate_up_proj", 4),
                self.expert_weights(p + "experts.down_proj", 8),
                self.pack(p + "shared_expert.down_proj.weight"),
                self.pack(p + "shared_expert_gate.weight"))

    def pack(self, *names, compress=False):
        weights = [self.g(name) for name in names]
        w = weights[0] if len(weights) == 1 else torch.cat(weights)
        dense = Dense(self.v2, w, self.sms, compress and self.compressed)
        if names != ("lm_head.weight",):
            self.max_n = max(self.max_n, dense.n)
        if not dense.tiny and dense.gy > 1:
            stride = 16 * dense.tiles if self.glue else dense.n
            self.partial_size = max(self.partial_size, dense.gy * 8 * stride)
            self.split_tiles = max(self.split_tiles, dense.tiles)
        return dense

    def pack_group(self, *specs, extra=None):
        parts = tuple((label, self.pack(*names, compress=compress)) for label, names, compress in specs)
        self.max_n = max(self.max_n, sum(w.n for _, w in parts))
        if not self.fuse:
            return parts, (), None
        # Dense QSA only consumes Q/K/V. Include the indexer in the fused group
        # and its parity check, while keeping the original unfused timing path.
        extra_parts = ()
        if extra is not None:
            label, names, compress = extra
            extra_parts = ((label, self.pack(*names, compress=compress)),)
            specs += (extra,)
        fused = self.pack(*(name for _, names, _ in specs for name in names),
                          compress=any(compress for _, _, compress in specs))
        return parts, extra_parts, fused

    def hc_weights(self, prefix, inject=True):
        return (self.g(prefix + "hc_norm.weight"), self.g(prefix + "input_mix_weight_down.weight"),
                self.g(prefix + "block_inject_weight.weight") if inject else self.no_inject,
                self.g(prefix + "input_mix_weight_up.weight"))

    def expert_weights(self, name, tile_rows):
        if self.moe_c12 is None:
            return (self.g(name),)
        weight = self.g(name, "cpu").to("cuda")
        enc = moe_c12_encode.encode(weight, tile_rows=tile_rows)
        if not moe_c12_encode.verify(enc, weight):
            raise RuntimeError(f"routed c12 round trip failed for {name}")
        return tuple(enc[key] for key in C12_KEYS) + (enc["tile_rows"],)


class Step:
    """One fixed row count. M=4 rows extend one history in causal order."""

    qsa_layers = QSA_LAYERS
    gdn_layers = tuple(i for i in range(L) if i not in QSA_LAYERS)
    snapshot_gdn = False

    def __init__(self, model, rows, capacity):
        if not 1 <= rows <= 8:
            raise ValueError(f"unsupported decode row count {rows}")
        self.model, self.m, self.capacity = model, rows, capacity
        self.events = None
        self.audit = None
        self.state_slot = 0
        self.token_host = torch.empty(rows, dtype=torch.int64, pin_memory=True)
        self.ple_host = torch.empty((rows, 16, 128), dtype=BF, pin_memory=True)
        self.tokens = gpu((rows,), torch.int64)
        self.ple_embed = gpu((rows, H))
        self.ple_state = gpu((HC, 9))
        self.conv = {i: gpu((HC, 3)) for i in self.gdn_layers}
        self.recur = {i: gpu((32, 128, 128), F32) for i in self.conv}
        self.swap_gdn = bool(model.glue and self.conv and not self.snapshot_gdn)
        if self.swap_gdn:
            self.conv_banks = (self.conv, {i: torch.empty_like(s) for i, s in self.conv.items()})
            self.recur_banks = (self.recur, {i: torch.empty_like(s) for i, s in self.recur.items()})
        elif self.conv and not self.snapshot_gdn:
            self.conv_out, self.recur_out = gpu((HC, 3)), gpu((32, 128, 128), F32)
        self.kv = {i: (gpu((capacity, 2, 256)), gpu((capacity, 2, 256))) for i in self.qsa_layers}
        self.dense_out = gpu((rows * V,), F32)
        self.partial = gpu((model.partial_size,), F32)
        if model.glue:
            self.dense_bf = gpu((rows * model.max_n,))
            self.dense_aux, self.dense_wide = gpu((rows * H,)), gpu((rows, H), F32)
            self.gemv_arrivals = torch.zeros(model.split_tiles, dtype=torch.int32, device="cuda")
            self.shared_act, self.blended = gpu((rows, I)), gpu((rows, H), F32)
        self.top = gpu((rows,), torch.int32)
        self.hc_norm = gpu((rows, HC))
        self.hc_out = gpu((rows, H))
        self.inj = tuple(gpu((rows, STREAMS)) for _ in range(2 if model.hc_v2 else 1))
        if model.hc_v2:
            self.combined = tuple(gpu((rows, HC)) for _ in range(2))
            self.hc_part, self.hc_u = gpu((8, 32, rows, 36), F32), gpu((rows, 256), F32)
            self.hc_arrivals = torch.zeros(8, dtype=torch.int32, device="cuda")
        else:
            self.hc_part = gpu((32, 8, 260), F32)
        self.gdn_u, self.gdn_pre, self.gdn_n = gpu((rows, HC)), gpu((rows, 4096)), gpu((rows, 4096))
        self.q, self.gate, self.qsa_out = gpu((rows, 4096)), gpu((rows, 4096)), gpu((rows, 4096))
        splits = (capacity + QSA_TILE - 1) // QSA_TILE
        self.qsa_stats, self.qsa_acc = gpu((rows, 16, splits, 2), F32), gpu((rows, 16, splits, 256), F32)
        self.route_ids = gpu((rows, TOPK), torch.int32)
        self.route_weights = gpu((rows, TOPK), F32)
        self.route_union = (gpu((TOPK * rows,), torch.int32), gpu((TOPK * rows,), torch.int32),
                            gpu((1,), torch.int32))
        self.expert_act = gpu((TOPK * rows, rows, I))
        self.expert_parts = gpu((rows, TOPK, H), F32)
        self.routed = gpu((rows, H), F32)

    def load(self, ref):
        """Copy the exact post-prefill state into stable graph storage."""
        if ref.p + self.m > self.capacity:
            raise ValueError("prefill state exceeds decode cache capacity")
        self.state_slot = 0
        for i in self.conv:
            self.conv[i].copy_(ref.gdn_conv[i])
            self.recur[i].copy_(ref.gdn_state[i])
        for i, (keys, values) in self.kv.items():
            if ref.p:
                keys[:ref.p].copy_(torch.stack(ref.kc[i]))
                values[:ref.p].copy_(torch.stack(ref.vc[i]))
        self.ple_state.copy_(ref.ple_conv)
        # The HC streams are rebuilt from the input embedding at each step.
        # The two token predecessors are taken from ref.hist by the caller.

    def stage(self, tokens, predecessors):
        """Gather PLE rows on the host for these rows and exact n-gram history."""
        ref = self.model.ref
        t2, t1 = ([fi_ref.EOS, fi_ref.EOS] + predecessors[-2:])[-2:]
        for row, token in enumerate(tokens):
            self.token_host[row] = token
            for col, idx in enumerate(ref.ngram_ids(token, t1, t2)):
                shard, offset = divmod(idx, ref.rows_per_shard)
                self.ple_host[row, col].copy_(ref.shards[shard][offset])
            t2, t1 = t1, token

    def mark(self, label):
        if self.events is not None:
            event = torch.cuda.Event(enable_timing=True, external=True)
            event.record()
            self.events.append((label, event))

    def launch(self, module, name, grid, block, args, smem=0, label=None):
        module.launch(name, grid, block, args, smem=smem)
        self.mark(label or name)

    def record(self, label, value):
        if self.audit is not None:
            self.audit.append((label, value.clone(memory_format=torch.contiguous_format)))

    def dense(self, w, x, label, *, raw=False, widened=False, keep_raw=False, gy=None, offset=0, aux=False):
        n, k, m = w.n, w.k, self.m
        gy = w.gy if gy is None else gy
        out = self.dense_out[:m * n].view(m, n)
        if self.model.glue:
            rounded = NULL
            if not raw and (not widened or self.audit is not None):
                buffer = self.dense_aux if aux else self.dense_bf
                rounded = buffer[m * offset:m * (offset + n)].view(m, n)
            wide = self.dense_wide if widened else NULL
            fp32 = out if raw or keep_raw or self.audit is not None else NULL
            args = [*w.args, x, fp32, rounded, wide]
            name = "glue_gemv" + w.suffix
            if w.tiny:
                self.launch(self.model.glue, name + "_tiny", (w.tiles * 8,), (512,),
                            [*args, n, k, m, gy], smem=gy * 8 * 4 * 16, label=label)
            else:
                self.launch(self.model.glue, name, (w.grid, gy), (256,),
                            [*args, self.partial, self.gemv_arrivals, n, k, m], label=label)
            self.record(label + ".fp32", out)
            if not raw and self.audit is not None:
                self.record(label + ".bf16", rounded)
            return out if raw else wide if widened else rounded
        if w.tiny:
            self.launch(self.model.v2, "gemv_mma2" + w.suffix + "_tiny",
                        (w.tiles * 8,), (512,), [*w.args, x, out, n, k, m, gy],
                        smem=gy * 8 * 4 * 16, label=label)
        else:
            target = out if gy == 1 else self.partial
            self.launch(self.model.v2, "gemv_mma2" + w.suffix, (w.grid, gy), (256,),
                        [*w.args, x, target, n, k, m], label=label)
            if gy > 1:
                self.launch(self.model.v2, "gemv_mma2_reduce", ((m * n + 255) // 256,), (256,),
                            [self.partial, out, n, m, gy])
        self.record(label + ".fp32", out)
        if raw:
            return out
        result = out.to(BF)
        self.mark("torch_projection_cast")
        self.record(label + ".bf16", result)
        return result

    def dense_group(self, group, x, label, mode, projections):
        parts, extra, fused = group
        if mode != "unfused":
            parts += extra
        if mode == "fused":
            result = self.dense(fused, x, label, keep_raw=projections is not None)
            sizes = [w.n for _, w in parts]
            if projections is not None:
                raw = self.dense_out[:self.m * fused.n].view(self.m, fused.n)
                projections.extend((name, out.clone())
                                   for (name, _), out in zip(parts, raw.split(sizes, dim=1)))
            return result.split(sizes, dim=1)
        # N-dependent launch heuristics would otherwise change the FP32 sum.
        # Use the same K split as the fused launch for the bitwise check.
        outputs = []
        offset = 0
        for name, w in parts:
            outputs.append(self.dense(w, x, name, gy=fused.gy if mode == "matched" else None,
                                      keep_raw=projections is not None, offset=offset))
            if projections is not None:
                raw = self.dense_out[:self.m * w.n].view(self.m, w.n)
                projections.append((name, raw.clone()))
            offset += w.n
        return outputs

    def hc_mix(self, x, weights, *, slot=0, pending=None, combined=None, final=False):
        norm, down, inject, up = weights
        if self.model.hc_v2:
            previous, dest = self.inj[1 - slot], self.inj[slot]
            assert previous.data_ptr() != dest.data_ptr()
            assert combined is None or x.data_ptr() != combined.data_ptr()
            if pending is not None and pending.dtype == BF:
                pending = pending.float()
                self.mark("torch_projection_cast")
            self.launch(self.model.hc_v2, "hc_combine_norm_down_v2", (32, 8), (256,),
                        [x, pending if pending is not None else NULL, previous if pending is not None else NULL,
                         norm, down,
                         NULL if final else inject, combined if combined is not None else NULL,
                         self.hc_norm, self.hc_part, self.hc_arrivals, self.hc_u,
                         NULL if final else dest, self.m])
            self.launch(self.model.hc_v2, "hc_up_mix_v2", (256,), (256,),
                        [self.hc_u, up, self.hc_norm, self.hc_out, self.m])
        else:
            dest = self.inj[0]
            self.launch(self.model.legacy, "hc_norm_down", (32, 4), (256,),
                        [x, norm, down, inject, self.hc_norm, self.hc_part, self.m])
            self.launch(self.model.legacy, "hc_up_mix", (128,), (256,),
                        [self.hc_part, up, self.hc_norm, self.hc_out, dest, self.m])
        if not final:
            self.record("hc_inj", dest)
        return self.hc_out

    def hc_combine(self, residual, block_out, *, slot=0, out=None):
        x = gpu((self.m, HC)) if out is None else out
        if block_out.dtype == BF:
            block_out = block_out.float()
            self.mark("torch_projection_cast")
        self.launch(self.model.legacy, "hc_combine", (self.m * HC // 256,), (256,),
                    [residual, block_out, self.inj[slot], x, self.m])
        return x

    def ple(self, x):
        model = self.model
        key = self.dense(model.ple_key, self.ple_embed, "ple_key")
        val = self.dense(model.ple_val, self.ple_embed, "ple_value", aux=True)
        nk, nq, nc = model.ple_norms
        w = model.ple_conv.float()
        output = []
        # Preserve Ref.ple's per-row reduction shape and BF16 round boundaries.
        for row in range(self.m):
            X = x[row]
            kn = fi_ref.gemma_rms(key[row].view(STREAMS, H), nk).to(BF)
            qn = fi_ref.gemma_rms(X.view(STREAMS, H), nq).to(BF)
            pr = (kn.float() * qn.float()).to(BF)
            dot = pr.float().sum(-1).to(BF)
            d = (dot.float() / math.sqrt(H)).to(BF)
            mag = d.float().abs().clamp_min(1e-6).sqrt().to(BF)
            gate = (torch.sign(d.float()) * mag.float()).sigmoid().to(BF)
            G = (gate.float().view(STREAMS, 1) * val[row].float().view(1, H)).to(BF)
            C = fi_ref.gemma_rms(G, nc).to(BF).view(-1)
            S = self.ple_state.float()
            acc = w[:, 0] * S[:, 0] + w[:, 1] * S[:, 3] + w[:, 2] * S[:, 6] + w[:, 3] * C.float()
            y = F.silu(acc.to(BF).float()).to(BF)
            self.ple_state.copy_(torch.cat((self.ple_state[:, 1:], C.view(-1, 1)), dim=1))
            output.append((X.float() + (G.view(-1).float() + y.float()).to(BF).float()).to(BF))
        x = torch.stack(output)
        self.mark("torch_ple_gate_conv_residual")
        return x

    def gdn(self, i, x, weights, mode, projection_trace, state_slot):
        group, wo, wconv, alog, bias, wnorm = weights
        qkv, z, ba = self.dense_group(group, x, "gdn_qkv_z_ba", mode, projection_trace)
        b, a = (part.contiguous() for part in ba.split(32, dim=1))
        self.mark("torch_gdn_unpack_ba")
        self.gdn_update(i, qkv.contiguous(), a, b, wconv, alog, bias, state_slot)
        self.launch(self.model.v2, "gdn_norm_v2", (32, self.m), (32,),
                    [self.gdn_pre, z.contiguous(), wnorm, self.gdn_n])
        return self.dense(wo, self.gdn_n, "gdn_out", widened=True)

    def gdn_update(self, i, qkv, a, b, wconv, alog, bias, state_slot):
        v2, m = self.model.v2, self.m
        if self.swap_gdn:
            conv, conv_out = (self.conv_banks[s][i] for s in (state_slot, 1 - state_slot))
            recur, recur_out = (self.recur_banks[s][i] for s in (state_slot, 1 - state_slot))
        else:
            conv, conv_out = self.conv[i], self.conv_out
            recur, recur_out = self.recur[i], self.recur_out
        # The cubins expect tightly packed token rows.
        self.launch(v2, "gdn_conv_v2", (HC // 64,), (64,),
                    [qkv, wconv, conv, conv_out, self.gdn_u, m])
        self.launch(v2, "gdn_recur_v2", (8, 32), (128,),
                    [self.gdn_u, a, b, alog, bias, recur, recur_out, self.gdn_pre, m])
        if not self.swap_gdn:
            conv.copy_(conv_out)
            recur.copy_(recur_out)
            self.mark("torch_gdn_state_copies")
        self.record("gdn_conv_state", conv_out)
        self.record("gdn_recurrent_state", recur_out)

    def qsa(self, i, x, p, weights, mode, projection_trace):
        group, wo, qnorm, knorm = weights
        q2, k, v = self.dense_group(group, x, "qsa_q_k_v_index_qk", mode, projection_trace)[:3]
        kc, vc = self.kv[i]
        qsa, m = self.model.qsa, self.m
        splits = (p + m + QSA_TILE - 1) // QSA_TILE
        self.launch(qsa, "qsa_prep", (18, m), (32,),
                    [q2.contiguous(), k.contiguous(), v.contiguous(), qnorm, knorm,
                     p, self.q, self.gate, kc, vc])
        self.launch(qsa, "qsa_attn_split", (16, splits, m), (128,),
                    [self.q, kc, vc, p, self.qsa_stats, self.qsa_acc])
        self.launch(qsa, "qsa_merge", (16, m), (256,),
                    [self.qsa_stats, self.qsa_acc, self.gate, p, splits, self.qsa_out])
        return self.dense(wo, self.qsa_out, "qsa_out", widened=True)

    def moe(self, x, weights, mode, projection_trace):
        group, experts_gu, experts_dn, wdn, wgate = weights
        v2, m = self.model.v2, self.m
        if mode == "unfused":
            (_, router), (_, wgu) = group[0]
            logits = self.dense(router, x, "moe_router_proj")
        else:
            logits, gu = self.dense_group(group, x, "moe_router_shared_gate_up", mode, projection_trace)
        route = [self.route_ids, self.route_weights]
        union = self.route_union
        self.launch(v2, "moe_router_topk_v2", (1,), (256,), [logits.contiguous(), m, *route, *union])
        module = self.model.moe_c12 or v2
        gu_kernel = "moe_gate_up_c12_dyn_v2" if self.model.moe_c12 else "moe_gate_up_dyn_v2"
        dn_kernel = "moe_down_c12_dyn_v2" if self.model.moe_c12 else "moe_down_dyn_v2"
        self.launch(module, gu_kernel, (I // 4, TOPK * m), (256,),
                    [*experts_gu, x, *union, self.expert_act, m])
        # The audit uses M=1, where all TOPK compact-union slots are active.
        if self.audit is not None and m == 1:
            self.record("moe_gate_up", self.expert_act)
        self.launch(module, dn_kernel, (H // 8, TOPK * m), (128,),
                    [*experts_dn, self.expert_act, *union, *route, self.expert_parts, m])
        self.record("moe_down", self.expert_parts)
        self.launch(v2, "moe_combine_v2", (m * H // 256,), (256,), [self.expert_parts, self.routed, m])
        if mode == "unfused":
            gu = self.dense(wgu, x, "shared_gate_up")
        if self.model.glue:
            act = self.shared_act
            self.launch(self.model.glue, "glue_shared_activation", ((I + 127) // 128, m), (128,),
                        [gu, act, gu.stride(0), I])
        else:
            act = (F.silu(gu[:, :I].float()) * gu[:, I:].float()).to(BF)
            self.mark("torch_shared_activation")
        self.record("shared_activation", act)
        down = self.dense(wdn, act, "shared_down")
        gate = self.dense(wgate, x, "shared_gate", aux=True)
        if self.model.glue:
            result = self.blended
            self.launch(self.model.glue, "glue_shared_routed_blend", ((H + 127) // 128, m), (128,),
                        [self.routed, down, gate, result, H])
        else:
            scale = gate.float().sigmoid()
            result = self.routed.to(BF).float() + scale * down.float()
            self.mark("torch_shared_routed_blend")
        self.record("shared_routed_blend", result)
        return result

    def run(self, pos, mode="unfused", trace=None, projection_trace=None, *, state_slot=None):
        if pos < 0 or pos + self.m > min(self.capacity, DENSE_LIMIT):
            raise ValueError(f"dense QSA position out of range (position={pos}, M={self.m})")
        self.mark("start")
        self.tokens.copy_(self.token_host, non_blocking=True)
        self.ple_embed.copy_(self.ple_host.view(self.m, H), non_blocking=True)
        self.mark("input_h2d")
        x = self.model.embed.index_select(0, self.tokens).repeat(1, STREAMS)
        self.mark("torch_embedding")
        slot = self.state_slot if state_slot is None else state_slot
        pending = None
        hc_v2 = self.model.hc_v2
        for i, (hc_attn, attn, hc_mlp, moe) in enumerate(self.model.layers):
            if i == 1:
                if pending is not None:
                    x = tap(trace, "hc_combine", self.hc_combine(x, pending, slot=1, out=self.combined[1]))
                    pending = None
                x = tap(trace, "ple", self.ple(x))
            if pending is not None:
                a = self.hc_mix(x, hc_attn, pending=pending, combined=self.combined[1])
                x = tap(trace, "hc_combine", self.combined[1])
            else:
                a = self.hc_mix(x, hc_attn)
            tap(trace, "hc_norm", self.hc_norm)
            tap(trace, "hc_mix", a)
            if i in QSA_LAYERS:
                a = tap(trace, "qsa", self.qsa(i, a, pos, attn, mode, projection_trace))
            else:
                a = tap(trace, "gdn", self.gdn(i, a, attn, mode, projection_trace, slot))
            if hc_v2:
                m = self.hc_mix(x, hc_mlp, slot=1, pending=a, combined=self.combined[0])
                x = tap(trace, "hc_combine", self.combined[0])
            else:
                x = tap(trace, "hc_combine", self.hc_combine(x, a))
                m = self.hc_mix(x, hc_mlp)
            tap(trace, "hc_norm", self.hc_norm)
            tap(trace, "hc_mix", m)
            block = tap(trace, "moe", self.moe(m, moe, mode, projection_trace))
            if hc_v2:
                pending = block
            else:
                x = tap(trace, "hc_combine", self.hc_combine(x, block))
        final_combined = self.combined[1] if hc_v2 and trace is not None else None
        hidden = self.hc_mix(x, self.model.final, pending=pending, combined=final_combined, final=True)
        if final_combined is not None:
            tap(trace, "hc_combine", final_combined)
        tap(trace, "hc_norm", self.hc_norm)
        tap(trace, "hc_mix", hidden)
        logits = self.dense(self.model.head, hidden, "lm_head", raw=True)
        self.launch(self.model.legacy, "argmax_rows", (self.m,), (1024,), [logits, V, self.top])
        if self.swap_gdn and state_slot is None:
            self.state_slot = 1 - slot
        return hidden, logits


class KernelNodeParams(ct.Structure):
    # CUDA_KERNEL_NODE_PARAMS_v2 appends kern and ctx to the v1 layout.
    _fields_ = [("func", ct.c_void_p),
                ("grid_x", ct.c_uint), ("grid_y", ct.c_uint), ("grid_z", ct.c_uint),
                ("block_x", ct.c_uint), ("block_y", ct.c_uint), ("block_z", ct.c_uint),
                ("shared_bytes", ct.c_uint),
                ("args", ct.POINTER(ct.c_void_p)), ("extra", ct.POINTER(ct.c_void_p)),
                ("kern", ct.c_void_p), ("ctx", ct.c_void_p)]


class PositionReplay:
    """Capture a fixed-width step and patch the position in its QSA nodes."""

    def __init__(self, step, pos, mode, warmup, *, profile=False):
        self.step = step
        self.mode = mode
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            warmup()  # resolve driver functions and warm ATen before capture
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph(keep_graph=True)
        self.begin = torch.cuda.Event(enable_timing=True, external=True)
        self.end = torch.cuda.Event(enable_timing=True, external=True)
        step.events = [] if profile else None
        try:
            with torch.cuda.graph(self.graph, stream=stream):
                self.begin.record()
                self.hidden, self.logits = step.run(pos, mode, state_slot=0)
                self.end.record()
            self.events = step.events
        finally:
            step.events = None
        self.graph.instantiate()
        graph_handle = ct.c_void_p(self.graph.raw_cuda_graph())
        even = ct.c_void_p(self.graph.raw_cuda_graph_exec())
        self.execs = (even,)
        self.pos = ct.c_int(pos)
        self.splits = ct.c_int((pos + step.m + QSA_TILE - 1) // QSA_TILE)
        self.patched_positions = [pos]
        self.set_params = getattr(_cuda, "cuGraphExecKernelNodeSetParams_v2",
                                  _cuda.cuGraphExecKernelNodeSetParams)
        self.qsa_nodes, gdn_nodes = self.find_nodes(graph_handle)
        if step.swap_gdn:
            # The torch graph owns the capture pool. Both execs reference it.
            # Patch the swapped pointers once, then alternate execs on replay.
            odd = ct.c_void_p()
            _ck(_cuda.cuGraphInstantiateWithFlags(ct.byref(odd), graph_handle, ct.c_ulonglong(0)),
                "instantiate swapped GDN graph")
            self._destroy_odd = weakref.finalize(self, _cuda.cuGraphExecDestroy, odd)
            self.execs = (even, odd)
            self.patched_positions.append(pos)
            self.swap_gdn_nodes(odd, gdn_nodes)

    def find_nodes(self, graph):
        count = ct.c_size_t()
        _ck(_cuda.cuGraphGetNodes(graph, None, ct.byref(count)), "count graph nodes")
        nodes = (ct.c_void_p * count.value)()
        _ck(_cuda.cuGraphGetNodes(graph, nodes, ct.byref(count)), "get graph nodes")
        model = self.step.model
        qsa_specs = {"qsa_prep": (10, 5), "qsa_attn_split": (6, 3), "qsa_merge": (6, 3)}
        gdn_specs = {"gdn_conv_v2": (6, 2), "gdn_recur_v2": (9, 5)} if self.step.swap_gdn else {}
        functions = {model.qsa.fn(name).value: name for name in qsa_specs}
        functions.update({model.v2.fn(name).value: name for name in gdn_specs})
        get_params = getattr(_cuda, "cuGraphKernelNodeGetParams_v2", _cuda.cuGraphKernelNodeGetParams)
        qsa_nodes, gdn_nodes = [], []
        found = Counter()
        for node in nodes:
            node = ct.c_void_p(node)
            kind = ct.c_int()
            _ck(_cuda.cuGraphNodeGetType(node, ct.byref(kind)), "get graph node type")
            if kind.value != 0:  # CU_GRAPH_NODE_TYPE_KERNEL
                continue
            params = KernelNodeParams()
            _ck(get_params(node, ct.byref(params)), "get kernel node params")
            if params.func not in functions:
                continue
            name = functions[params.func]
            if not params.args or params.extra:
                raise RuntimeError(f"unexpected graph parameter layout for {name}")
            found[name] += 1
            if name in gdn_specs:
                gdn_nodes.append((node, name, params, *gdn_specs[name]))
                continue
            argc, pos_arg = qsa_specs[name]
            # The other argument values belong to the retained source graph.
            # Copy the pointer list so we never write to driver-owned storage.
            args = (ct.c_void_p * argc)(*params.args[:argc])
            args[pos_arg] = ct.addressof(self.pos)
            if name == "qsa_merge":
                args[4] = ct.addressof(self.splits)
            params.args = args
            qsa_nodes.append((node, name, params, args))
        expected = dict.fromkeys(qsa_specs, len(self.step.kv)) | dict.fromkeys(gdn_specs, len(self.step.conv))
        if found != expected:
            raise RuntimeError(f"unexpected QSA/GDN graph node counts {dict(found)}")
        return qsa_nodes, gdn_nodes

    def swap_gdn_nodes(self, exec_handle, nodes):
        step = self.step
        swaps = {
            name: {a[i].data_ptr(): b[i].data_ptr() for i in a}
            for name, (a, b) in (("gdn_conv_v2", step.conv_banks), ("gdn_recur_v2", step.recur_banks))
        }
        for node, name, params, argc, input_arg in nodes:
            args = (ct.c_void_p * argc)(*params.args[:argc])
            input_ptr = ct.c_void_p.from_address(args[input_arg]).value
            output_ptr = ct.c_void_p.from_address(args[input_arg + 1]).value
            if swaps[name].pop(input_ptr, None) != output_ptr:
                raise RuntimeError(f"unexpected state pointers for {name}")
            previous, updated = ct.c_void_p(output_ptr), ct.c_void_p(input_ptr)
            args[input_arg], args[input_arg + 1] = ct.addressof(previous), ct.addressof(updated)
            params.args = args
            _ck(self.set_params(exec_handle, node, ct.byref(params)), f"swap {name} state banks")

    def set_position(self, pos):
        if pos < 0 or pos + self.step.m > min(self.step.capacity, DENSE_LIMIT):
            raise ValueError(f"dense QSA replay position out of range ({pos})")
        bank = self.step.state_slot
        if pos != self.patched_positions[bank]:
            self.pos.value = pos
            self.splits.value = (pos + self.step.m + QSA_TILE - 1) // QSA_TILE
            for node, name, params, _ in self.qsa_nodes:
                if name == "qsa_attn_split":
                    params.grid_y = self.splits.value
                _ck(self.set_params(self.execs[bank], node, ct.byref(params)), f"update {name}")
            self.patched_positions[bank] = pos

    def launch(self):
        bank = self.step.state_slot
        if bank:
            stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
            _ck(_cuda.cuGraphLaunch(self.execs[bank], stream), "launch swapped GDN graph")
        else:
            self.graph.replay()
        if self.step.swap_gdn:
            self.step.state_slot = 1 - bank

    def replay(self):
        self.launch()
        self.end.synchronize()  # pinned staging buffers can now be overwritten
        return self.begin.elapsed_time(self.end) * 1000

    def run_at(self, pos):
        self.set_position(pos)
        return self.replay()

    def breakdown(self):
        totals = Counter()
        for (_, start), (name, end) in zip(self.events, self.events[1:]):
            totals[name] += start.elapsed_time(end) * 1000
        return totals


class Replay(PositionReplay):
    """Warm the target step and restore the prefill cache before capturing."""

    def __init__(self, step, ref, first, profile=False, mode="unfused"):
        step.load(ref)
        step.stage([first] * step.m, ref.hist)

        def warmup():
            step.run(ref.p, mode)
            step.load(ref)

        super().__init__(step, ref.p, mode, warmup, profile=profile)


def same_bits(a, b):
    dtype = {BF: torch.int16, F32: torch.int32}.get(a.dtype, a.dtype)
    return torch.equal(a.contiguous().view(dtype), b.contiguous().view(dtype))


def audit_hashes(records):
    byte_views = [value.view(torch.uint8).flatten() for _, value in records]
    payload = memoryview(torch.cat(byte_views).cpu().numpy())
    offset = 0
    result = {}
    counts = Counter()
    for (name, _), view in zip(records, byte_views):
        end = offset + view.numel()
        counts[name] += 1
        result[f"{name}.{counts[name]}"] = hashlib.sha256(payload[offset:end]).hexdigest()
        offset = end
    return result


def hidden_diff(actual, expected):
    def ordered(x):
        bits = x.view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    ulp = (ordered(actual) - ordered(expected)).abs()
    delta = (actual.float() - expected.float()).abs()
    return {"max_ulp": int(ulp.max()), "mean_ulp": float(ulp.float().mean()),
            "bitwise_equal_count": int((actual.view(torch.int16) == expected.view(torch.int16)).sum()),
            "elements": actual.numel(), "max_abs": float(delta.max())}


def layer_hidden_diffs(actual, expected):
    if [(name, value.shape) for name, value in actual] != [(name, value.shape) for name, value in expected]:
        raise RuntimeError("engine and fi_ref step-0 trace operations differ")
    sizes = [value.numel() for _, value in actual]
    actual_cpu = torch.cat([value for _, value in actual]).cpu().split(sizes)
    expected_cpu = torch.cat([value for _, value in expected]).cpu().split(sizes)
    diffs = iter(hidden_diff(a, b) for a, b in zip(actual_cpu, expected_cpu))
    layers = []
    first = None
    for i in range(L + 1):
        if i == L:
            ops = ["final_hc_norm", "final_hc_mix"]
        else:
            ops = ["attn_hc_norm", "attn_hc_mix", "qsa" if i in QSA_LAYERS else "gdn",
                   "attn_hc_combine", "mlp_hc_norm", "mlp_hc_mix", "moe", "mlp_hc_combine"]
            if i == 1:
                ops.insert(0, "ple")
        stats = dict(zip(ops, diffs))
        op = next((name for name, diff in stats.items() if diff["max_ulp"] > 2), None)
        layer = "final" if i == L else i
        if first is None and op is not None:
            first = {"layer": layer, "op": op, **stats[op]}
        layers.append({"layer": layer, "first_op_over_2_ulp": op, **stats[ops[-1]]})
    return {"first_op_over_2_ulp": first, "layers": layers}


def check_step0(step, ref, first, mode):
    step.load(ref)
    step.stage([first], ref.hist)
    trace = []
    fused = [] if mode == "fused" else None
    step.audit = []
    try:
        hidden, logits = step.run(ref.p, mode, trace, fused)
        audit = audit_hashes([*step.audit, *trace, ("greedy_id", step.top)])
    finally:
        step.audit = None
    for name in ("gemv_arrivals", "hc_arrivals"):
        arrivals = getattr(step, name, None)
        if arrivals is not None and bool(arrivals.any()):
            raise AssertionError(f"{name} did not reset after step 0")
    fusion_check = {}
    if fused is not None:
        outputs = [hidden.clone(), logits.clone(), step.top.clone()]
        step.load(ref)
        matched = []
        other_hidden, other_logits = step.run(ref.p, "matched", projection_trace=matched)
        names = [name for name, _ in fused]
        if names != [name for name, _ in matched]:
            raise AssertionError("fused and unfused step-0 projection lists differ")
        fused_raw = torch.cat([out.flatten() for _, out in fused])
        matched_raw = torch.cat([out.flatten() for _, out in matched])
        if not same_bits(fused_raw, matched_raw):
            failed = [name for (name, a), (_, b) in zip(fused, matched) if not same_bits(a, b)]
            raise AssertionError(f"fused and split-matched unfused step-0 projections differ: {failed}")
        output_names = ("hidden", "logits", "token")
        for name, a, b in zip(output_names, outputs, (other_hidden, other_logits, step.top)):
            if not same_bits(a, b):
                raise AssertionError(f"fused and split-matched unfused step-0 {name} differ")
        step.load(ref)
        default_hidden, default_logits = step.run(ref.p)
        fusion_check = {
            "step0_bitwise_with_matched_k_split": True,
            "step0_bitwise_with_default_splits": {
                name: same_bits(a, b)
                for name, a, b in zip(output_names, outputs, (default_hidden, default_logits, step.top))
            },
        }
    torch.cuda.synchronize()
    return trace, fusion_check, audit


def prefill(ref, prompt):
    ref.reset()
    for token in prompt:
        logits = ref.step(token)
    return logits


def generate(replay, ref, first, n, inputs=None):
    step = replay.step
    step.load(ref)
    # Prime the graph without consuming a generation step or timing setup.
    step.stage([first], ref.hist)
    replay.run_at(ref.p)
    if step.model.glue:
        # Prime the second executable too. Restore both the cache and bank
        # selection below so generation still starts at the prefill state.
        replay.run_at(ref.p)
    step.load(ref)
    torch.cuda.synchronize()
    generated, hidden, gpu_us, wall_s = [first], [], [], []
    tokens = generated if inputs is None else inputs
    host = Counter()
    for j in range(n - 1):
        if tokens[j] in EOS:
            break
        begin = time.perf_counter()
        step.stage(tokens[j:j + 1], ref.hist[-2:] + tokens[max(0, j - 2):j])
        staged = time.perf_counter()
        replay.set_position(ref.p + j)
        patched = time.perf_counter()
        gpu_us.append(replay.replay())
        synced = time.perf_counter()
        generated.append(int(step.top.item()))
        end = time.perf_counter()
        wall_s.append(end - begin)
        host.update({"ple_lookup_and_staging": staged - begin, "qsa_graph_update": patched - staged,
                     "replay_and_wait": synced - patched, "argmax_d2h": end - synced})
        if j < EARLY:
            hidden.append(replay.hidden[0].cpu())
    return generated, hidden, gpu_us, wall_s, host


def validate_batch(replay, batch, ref, tokens):
    """Compare the four causal rows and every committed cache, starting at the prefill."""
    step = replay.step
    step.load(ref)
    batch.load(ref)
    batch.stage(tokens, ref.hist)
    h4, logits4 = batch.run(ref.p, replay.mode)
    torch.cuda.synchronize()
    hidden, logits, ids = [], [], []
    for j, token in enumerate(tokens):
        step.stage([token], (ref.hist[-2:] + tokens[:j])[-2:])
        replay.run_at(ref.p + j)
        hidden.append(replay.hidden[0].clone())
        logits.append(replay.logits[0].clone())
        ids.append(step.top.clone())
    end = ref.p + len(tokens)
    failures = []

    def compare(label, a, b):
        if not same_bits(a, b):
            failures.append(label)

    compare("hidden", h4, torch.stack(hidden))
    compare("logits_fp32", logits4, torch.stack(logits))
    compare("greedy_ids", batch.top, torch.cat(ids))
    compare("ple_conv", batch.ple_state, step.ple_state)
    batch_conv, batch_recur, conv, recur = batch.conv, batch.recur, step.conv, step.recur
    if step.model.glue:
        batch_conv, batch_recur = batch.conv_banks[batch.state_slot], batch.recur_banks[batch.state_slot]
        conv, recur = step.conv_banks[step.state_slot], step.recur_banks[step.state_slot]
    for i in step.conv:
        compare(f"gdn_conv.{i}", batch_conv[i], conv[i])
        compare(f"gdn_recurrent.{i}", batch_recur[i], recur[i])
    for i in step.kv:
        for cache, a, b in zip(("keys", "values"), batch.kv[i], step.kv[i]):
            compare(f"qsa_{cache}.{i}", a[:end], b[:end])
    return {"bitwise": not failures, "inputs": tokens, "mismatches": failures}


def profile_step(step, ref, tokens, mode):
    profile = Replay(step, ref, tokens[0], profile=True, mode=mode)
    totals = Counter()
    step_times = []
    for j, token in enumerate(tokens):
        step.stage([token], (ref.hist[-2:] + tokens[:j])[-2:])
        step_times.append(profile.run_at(ref.p + j))
        totals.update(profile.breakdown())
    calls = Counter(name for name, _ in profile.events[1:])
    return {
        "steps": len(tokens),
        "positions": [ref.p + j for j in range(len(tokens))],
        "event_timed_step_us_mean": statistics.mean(step_times),
        "ops": {name: {"us_per_step": total / len(tokens), "calls_per_step": calls[name]}
                for name, total in totals.items()},
    }


def divergence_margin(logits, step, ref_token, engine_token):
    values = logits.float()
    top2 = values.topk(2).values
    return {"step": step, "ref_top1": ref_token, "engine_token": engine_token,
            "top1_minus_top2": float(top2[0] - top2[1]),
            "top1_minus_engine_token": float(top2[0] - values[engine_token])}


def check_reference(ref, prompt, generated, hidden, first, n, prefill_logits, step0_trace):
    expected = [first]
    diffs = []
    margin = None if first == generated[0] else divergence_margin(prefill_logits, 0, first, generated[0])
    ref_trace = None
    for j in range(n - 1):
        if expected[-1] in EOS:
            break
        same_prefix = expected == generated[:j + 1]
        if j == 0 and same_prefix:
            logits, ref_trace = ref.traced_step(expected[-1])
        else:
            logits = ref.step(expected[-1])
        if j < len(hidden) and same_prefix:
            diffs.append(hidden_diff(hidden[j], ref.hidden.cpu()))
        token = int(logits.argmax().item())
        if margin is None and same_prefix and j + 1 < len(generated) and token != generated[j + 1]:
            margin = divergence_margin(logits, j + 1, token, generated[j + 1])
        expected.append(token)

    # Keep the first-step ULP comparisons on identical input histories even
    # when the two greedy continuations already diverged.
    if ref_trace is None or len(diffs) < len(hidden):
        prefill(ref, prompt)
        for j, token in enumerate(generated[:max(1, len(hidden))]):
            if j == 0 and ref_trace is None:
                _, ref_trace = ref.traced_step(token)
            else:
                ref.step(token)
            if len(diffs) <= j < len(hidden):
                diffs.append(hidden_diff(hidden[j], ref.hidden.cpu()))
    return (expected, [{"position": len(prompt) + j, **d} for j, d in enumerate(diffs)],
            margin, layer_hidden_diffs(step0_trace, ref_trace))


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_prompts(model_dir, vllm_run):
    path = next((p for p in (ROOT / "bench/prompts_smoke.jsonl", ROOT / "prompts_smoke.jsonl")
                 if p.is_file()), None)
    if path is None:
        raise FileNotFoundError("prompts_smoke.jsonl is missing from bench/ and the VM root")
    # Prefer the server's exact chat-templated IDs when a smoke trace is present.
    trace = vllm_run
    if trace is None:
        trace = next((p for p in (ROOT / "runs/nospec.jsonl",
                                  ROOT / "out/run4_g4/runs/nospec.jsonl") if p.is_file()), None)
    traces = {r["id"]: r for r in read_jsonl(trace) if not r.get("error")} if trace else {}
    tokenizer = None
    prompts = []
    for row in read_jsonl(path):
        run = traces.get(row["id"], {})
        tokens = row.get("prompt_token_ids") or run.get("prompt_token_ids")
        if not tokens:
            if tokenizer is None:
                from transformers import AutoTokenizer
                tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
            tokens = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                                   add_generation_prompt=True, tokenize=True,
                                                   return_dict=False, **row.get("chat_template_kwargs", {}))
        if not tokens:
            raise ValueError(f"empty prompt for {row['id']}")
        baseline = run if vllm_run is not None and run.get("prompt_token_ids") == tokens else {}
        prompts.append((row["id"], tokens, baseline))
    if not prompts:
        raise ValueError(f"no smoke prompts in {path}")
    return prompts, trace


def matched_prefix(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def timings(gpu_us, wall_s):
    steps = len(gpu_us)
    if not steps:
        return {"steps": 0, "step_us_mean": None, "step_us_median": None,
                "graph_tok_s": None, "decode_tok_s_including_host": None}
    return {"steps": steps, "step_us_mean": statistics.mean(gpu_us),
            "step_us_median": statistics.median(gpu_us), "graph_tok_s": steps * 1e6 / sum(gpu_us),
            "decode_tok_s_including_host": steps / sum(wall_s)}


def write_report(path, report):
    # Keep the previous completed checkpoint intact if the process dies mid-write.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            tmp.write(json.dumps(report, indent=2) + "\n")
            tmp.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def optional_cubin(v2_path, name, enabled):
    if not enabled:
        return None
    path = Path(v2_path)
    suffix = path.stem.rsplit("_", 1)[-1]
    if suffix not in ("sm80", "sm120a"):
        raise ValueError(f"cannot resolve {name} beside {path}: expected a _sm80 or _sm120a suffix")
    cubin = path.with_name(f"{name}_{suffix}.cubin")
    if not cubin.is_file():
        raise FileNotFoundError(cubin)
    return str(cubin)


def previous_engine(args):
    """Collect the matching legacy report in a separate process to bound GPU residency."""
    with tempfile.TemporaryDirectory(prefix="fastinfer-baseline-") as directory:
        path = args.engine_baseline or Path(directory) / "previous.json"
        if args.engine_baseline is None:
            command = [sys.executable, "-u", __file__, str(args.model_dir), args.fi_kernels_cubin,
                       args.v2_cubin, args.qsa_cubin, "--n", str(args.n), "--ref-moe", args.ref_moe,
                       "--out", str(path)]
            if args.vllm_run is not None:
                command += ["--vllm-run", str(args.vllm_run)]
            if args.fuse:
                command.append("--fuse")
            if args.c12 is not None:
                command.append("--c12")
            print("Running the previous engine for token and operation parity", flush=True)
            rc = subprocess.run(command).returncode
            if rc not in (0, 1) or not path.is_file():
                raise RuntimeError(f"previous engine failed to produce a report (exit {rc})")
        report = json.loads(path.read_text())
        expected = {"fuse": args.fuse, "dense_c12": args.c12 is not None, "ref_moe": args.ref_moe,
                    "n": args.n, "hc_v2": False, "moe_c12": False, "glue": False}
        if report.get("partial") or any(report.get(key) != value for key, value in expected.items()):
            raise ValueError(f"previous-engine report has incomplete or incompatible settings: {path}")
        return report


def compare_engines(case, previous):
    old_tokens = previous["token_ids"]
    old_audit, audit = previous["step0_op_hashes"], case["step0_op_hashes"]
    mismatches = [op for op in sorted(old_audit.keys() | audit.keys()) if old_audit.get(op) != audit.get(op)]
    return {
        "token_ids": old_tokens,
        "tokens_identical": case["token_ids"] == old_tokens,
        "match_prefix": matched_prefix(case["token_ids"], old_tokens),
        "step0_ops_bitwise": not mismatches,
        "step0_op_mismatches": mismatches,
    }


@torch.inference_mode()
def benchmark(args):
    prompts, trace = load_prompts(args.model_dir, args.vllm_run)
    capacity = max(len(prompt) + max(args.n - 1, EARLY) for _, prompt, _ in prompts)
    if capacity > DENSE_LIMIT:
        raise ValueError(f"requested context {capacity} exceeds the {DENSE_LIMIT}-token dense QSA limit")
    cubins = {
        name: optional_cubin(args.v2_cubin, stem, getattr(args, name))
        for name, stem in (("hc_v2", "fi_hc_v2"), ("moe_c12", "moe_c12_v2"), ("glue", "fi_glue"))
    }
    optimized = args.hc_v2 or args.moe_c12 or args.glue
    previous = previous_engine(args) if optimized else None
    previous_cases = {case["id"]: case for case in previous["cases"]} if previous else {}
    if previous and any(ident not in previous_cases or previous_cases[ident]["prompt_token_ids"] != prompt
                        for ident, prompt, _ in prompts):
        raise ValueError("previous-engine report uses different prompt token IDs")
    gpu_name = torch.cuda.get_device_name()
    print(f"Loading Qwen4 weights on {gpu_name}", flush=True)
    ref = Reference(args.model_dir, args.ref_moe, host_experts=args.moe_c12)
    model = Model(ref, Module(args.fi_kernels_cubin), Module(args.v2_cubin),
                  Module(args.qsa_cubin), args.c12 is not None, args.fuse,
                  **{name: Module(path) for name, path in cubins.items() if path is not None})
    mode = "fused" if args.fuse else "unfused"
    step, batch = Step(model, 1, capacity), Step(model, EARLY, capacity)
    replay = baseline_replay = None
    reports, all_gpu, all_wall = [], [], []
    unfused_gpu, unfused_wall = [], []
    host_totals = Counter()
    breakdown = None
    for ident, prompt, baseline in prompts:
        print(f"{ident}: prefill {len(prompt)} tokens with fi_ref", flush=True)
        logits = prefill(ref, prompt)
        torch_first = int(logits.argmax().item())
        model.legacy.launch("argmax_rows", (1,), (1024,), [logits.float(), V, step.top])
        first = int(step.top.item())
        step0_trace, fusion_check, op_audit = check_step0(step, ref, first, mode)
        if replay is None:
            replay = Replay(step, ref, first, mode=mode)
            if args.fuse:
                baseline_replay = Replay(step, ref, first)
        generated, hidden, gpu_us, wall_s, host = generate(replay, ref, first, args.n)
        if baseline_replay is not None:
            _, _, baseline_gpu, baseline_wall, _ = generate(
                baseline_replay, ref, first, args.n, inputs=generated)
            unfused_gpu.extend(baseline_gpu)
            unfused_wall.extend(baseline_wall)
        verify_tokens = (generated[:EARLY] + [fi_ref.EOS] * EARLY)[:EARLY]
        batch_check = validate_batch(replay, batch, ref, verify_tokens)
        if breakdown is None:
            breakdown = {"prompt": ident, **profile_step(step, ref, verify_tokens, mode)}
        expected, diffs, margin, layer_diffs = check_reference(
            ref, prompt, generated, hidden, torch_first, args.n, logits, step0_trace)
        report = {"id": ident, "prompt_token_ids": prompt, "token_ids": generated,
                  "ref_token_ids": expected, "identical": generated == expected,
                  "match_prefix": matched_prefix(generated, expected),
                  "margin_at_divergence": margin, "hidden_ulp": diffs,
                  "step0_hidden_ulp": {"position": len(prompt), **layer_diffs},
                  "step0_op_hashes": op_audit,
                  "m1_vs_m4": batch_check, **timings(gpu_us, wall_s)}
        if previous:
            report["previous_engine"] = compare_engines(report, previous_cases[ident])
        if baseline_replay is not None:
            report["fusion"] = {**fusion_check,
                                "fused": timings(gpu_us, wall_s),
                                "unfused": timings(baseline_gpu, baseline_wall)}
        if baseline:
            ids = baseline.get("token_ids") or []
            speed = baseline.get("decode_tps")
            report["vllm"] = {"recorded_decode_tok_s": speed,
                              "recorded_output_tokens": len(ids),
                              "match_prefix": matched_prefix(generated, ids),
                              "host_inclusive_speed_ratio": report["decode_tok_s_including_host"] / speed
                              if speed and report["decode_tok_s_including_host"] is not None else None}
        reports.append(report)
        if args.out:
            write_report(args.out, {"partial": True, "cases": reports})
        all_gpu.extend(gpu_us)
        all_wall.extend(wall_s)
        host_totals.update(host)
        status = [f"fi_ref prefix {report['match_prefix']}/{len(expected)}",
                  f"M=4 bitwise={batch_check['bitwise']}"]
        if previous:
            engine_parity = report["previous_engine"]
            status += [f"previous tokens identical={engine_parity['tokens_identical']}",
                       f"step-0 ops bitwise={engine_parity['step0_ops_bitwise']}"]
        status += [f"graph tok/s={report['graph_tok_s'] or 0:.1f}",
                   f"including host={report['decode_tok_s_including_host'] or 0:.1f}"]
        print(ident, ", ".join(status), flush=True)
    moe_rounding = ("fi_ref rounds each weighted expert contribution to BF16 before the sum."
                    if args.ref_moe == "kernel" else
                    "moe_down_dyn_v2 rounds each weighted expert contribution to BF16 before the sum; "
                    "fi_ref keeps contributions in FP32 until after the sum.")
    result = {
        "gpu": gpu_name, "torch_version": torch.__version__, "dense_c12": model.compressed,
        "prompt_trace": str(trace) if trace else None,
        "vllm_run": str(args.vllm_run) if args.vllm_run else None,
        "ref_moe": args.ref_moe, "fuse": args.fuse, "n": args.n,
        "hc_v2": args.hc_v2, "moe_c12": args.moe_c12, "glue": args.glue,
        "torch_decode_ops": TORCH_OPS if not args.glue else
        ("token gather and HC stream replication", "PLE lookup, gate, norms, convolution and residual",
         "input copies and packed projection row materialization"),
        "numerical_differences": (moe_rounding, *NUMERICS),
        "summary": timings(all_gpu, all_wall),
        "host_step_breakdown_us": {name: total * 1e6 / len(all_gpu) for name, total in host_totals.items()},
        "breakdown": breakdown,
        "cases": reports,
        "passed": all(r["identical"] and r["m1_vs_m4"]["bitwise"] for r in reports),
    }
    if previous:
        tokens_identical = all(case["previous_engine"]["tokens_identical"] for case in reports)
        ops_bitwise = all(case["previous_engine"]["step0_ops_bitwise"] for case in reports)
        result["previous_engine"] = {
            "summary": previous["summary"], "breakdown": previous["breakdown"],
            "m1_vs_m4_bitwise": all(case["m1_vs_m4"]["bitwise"] for case in previous["cases"]),
            "tokens_identical": tokens_identical, "step0_ops_bitwise": ops_bitwise,
        }
        result["passed"] = (result["previous_engine"]["m1_vs_m4_bitwise"] and tokens_identical
                            and ops_bitwise and all(case["m1_vs_m4"]["bitwise"] for case in reports))
    if args.fuse:
        result["fusion_timing"] = {"fused": result["summary"], "unfused": timings(unfused_gpu, unfused_wall)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("fi_kernels_cubin")
    parser.add_argument("v2_cubin")
    parser.add_argument("qsa_cubin")
    parser.add_argument("--c12", nargs="?", const=True, type=Path, metavar="LEGACY_MOE_CUBIN",
                        help="enable dense c12 from V2_CUBIN (the legacy MoE cubin argument is ignored)")
    parser.add_argument("--fuse", action="store_true",
                        help="fuse same-input dense projections and time both decode modes")
    parser.add_argument("--hc-v2", action="store_true", help="use the fused HC v2 kernels")
    parser.add_argument("--moe-c12", action="store_true", help="use lossless c12 for routed expert weights")
    parser.add_argument("--glue", action="store_true", help="fuse projection epilogues and shared MoE ops, and swap GDN state banks")
    parser.add_argument("--engine-baseline", type=Path,
                        help="reuse a matching previous-engine report from this script")
    parser.add_argument("--ref-moe", choices=("original", "kernel"), default="original",
                        help="select fi_ref's original or per-expert BF16 MoE rounding")
    parser.add_argument("--n", type=int, default=64, help="maximum generated tokens per prompt")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--vllm-run", type=Path, help="optional fastbench JSONL from a separate same-GPU vLLM run")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be at least 1")
    result = benchmark(args)
    if args.out:
        write_report(args.out, result)
    else:
        print(json.dumps(result, indent=2))
    print(json.dumps(result.get("fusion_timing", result["summary"])), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
