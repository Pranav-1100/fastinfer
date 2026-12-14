"""CPU reference and optional GPU checks for the pinned top-8 small-M path."""

import os
from pathlib import Path
import tempfile
import unittest

import torch

from patch_vllm_moe_route import (
    ASSIGNMENT, CALL, COUNT_LOAD, EXPERTS, MARKER, RELATIVE, install,
)
from tune_moe import E, SMALL, TOPK, build_table, route_mode


def stock_scores(logits, scoring):
    """Model vLLM topkGating's FP32 lane-local sums and butterfly order.

    BF16 sm_120 E=256 loads eight consecutive experts per lane in a warp.
    The sigmoid CUDA approximation is device-specific. The tests use exact
    sigmoid inputs when comparing against CUDA and arbitrary ones within torch.
    """
    scores = logits.float()
    if scoring == "softmax":
        scores = (scores - scores.amax(dim=-1, keepdim=True)).exp()
        packed = scores.reshape(-1, 32, 8)
        sums = torch.zeros_like(packed[:, :, 0])
        for i in range(8):
            sums = sums + packed[:, :, i]
        lanes = torch.arange(32, device=logits.device)
        for offset in (16, 8, 4, 2, 1):
            sums = sums + sums[:, lanes ^ offset]
        # The stock kernel multiplies by one reciprocal. Dividing each score
        # by the sum is numerically different even in FP32.
        scores = (packed * (1.0 / sums).unsqueeze(-1)).reshape_as(scores)
    else:
        scores = 1.0 / (1.0 + (-scores).exp())
    return scores.masked_fill(~torch.isfinite(scores), 0.0)


def reference_route(logits, scoring="softmax", renormalize=True, bias=None, scale=1.0, pad=None):
    scores = stock_scores(logits, scoring)
    choices = scores if bias is None else scores + bias
    # Sorted stable ties resolve to the lower expert ID (torch.topk does not
    # promise this). Bias affects the ordering only, not the returned weight.
    ids = torch.argsort(choices, dim=-1, descending=True, stable=True)[:, :TOPK]
    weights = scores.gather(1, ids)
    selected = torch.zeros_like(weights[:, :1])
    if renormalize:
        for col in weights.split(1, dim=1):
            selected = selected + col
    denominator = torch.where(selected > 0, selected, 1.0)
    weights = weights * (torch.full_like(denominator, scale) / denominator)
    if pad is not None:
        ids = ids.masked_fill(pad[:, None], -1)
    return weights, ids.to(torch.int32)


def scalar_select(scores, bias, renormalize, scale):
    """Independent selection and scalar weight arithmetic for the CPU tests."""
    ids, weights = [], []
    for row in scores:
        values = row if bias is None else row + bias
        winners = sorted(range(E), key=lambda idx: (-float(values[idx]), idx))[:TOPK]
        selected = row[winners]
        denominator = torch.tensor(0.0)
        if renormalize:
            for val in selected:
                denominator = denominator + val
        if denominator <= 0:
            denominator = torch.tensor(1.0)
        ids.append(winners)
        weights.append(selected * (torch.tensor(scale) / denominator))
    return torch.stack(weights), torch.tensor(ids, dtype=torch.int32)


def exact_cases(device):
    # Dyadic cases make libdevice exp and reciprocal differences irrelevant.
    logits = torch.full((8, E), -1000.0, dtype=torch.bfloat16, device=device)
    logits[0, :] = 0.0
    logits[1, [2, 7, 23, 31, 32, 127, 200, 255]] = 0.0
    logits[2, 32:48] = 0.0
    logits[3, 128] = 0.0
    logits[4, :] = torch.nan
    logits[5, :] = -torch.inf
    logits[6, 252:] = 0.0
    logits[7, :32] = 0.0
    return logits


class RoutingTests(unittest.TestCase):
    def assert_bits(self, actual, expected):
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))

    def test_ties_zero_scores_and_padding(self):
        logits = exact_cases("cpu")
        pad = torch.tensor([False, False, False, False, False, False, True, False])
        weights, ids = reference_route(logits, pad=pad)
        winners = [
            list(range(8)), [2, 7, 23, 31, 32, 127, 200, 255], list(range(32, 40)),
            [128, 0, 1, 2, 3, 4, 5, 6], list(range(8)), list(range(8)),
            [-1] * 8, list(range(8)),
        ]
        expected = torch.tensor([
            [0.125] * 8, [0.125] * 8, [0.125] * 8, [1.0] + [0.0] * 7,
            [0.0] * 8, [0.0] * 8, [0.25] * 4 + [0.0] * 4, [0.125] * 8,
        ])
        self.assertTrue(torch.equal(ids, torch.tensor(winners, dtype=torch.int32)))
        self.assert_bits(weights, expected)

    def test_fp32_scoring_weight_order_and_bias(self):
        generator = torch.Generator().manual_seed(21)
        logits = torch.randn(8, E, generator=generator).to(torch.bfloat16)
        bias = torch.zeros(E)
        bias[32:40] = 0.5
        for m in SMALL:
            for scoring in ("softmax", "sigmoid"):
                for renorm, correction, scale in ((False, None, 1.0), (True, bias, 1.3)):
                    with self.subTest(m=m, scoring=scoring, renorm=renorm):
                        derived = reference_route(logits[:m], scoring, renorm, correction, scale)
                        expected = scalar_select(stock_scores(logits[:m], scoring), correction, renorm, scale)
                        self.assert_bits(derived[0], expected[0])
                        self.assertTrue(torch.equal(derived[1], expected[1]))

    def test_tuned_keys_preserve_nearest_stock_neighbors(self):
        base = [None] + [{"tile": m // 11} for m in range(1, 100)]
        tune = {m: {"tile": 400 + m} for m in (*SMALL, 16, 32)}
        for replacement in (tune, tune | {m: tune[8] for m in SMALL}):
            table = build_table(base, replacement)
            for m in range(1, len(base)):
                found = table[min(table, key=lambda key: abs(key - m))]
                self.assertEqual(found, replacement.get(m, base[m]), f"M={m}")

    def test_installer_anchors_and_idempotence(self):
        # The pinned full-file round trip is also checked locally. Exercise
        # the install and failure behavior without requiring a vLLM wheel.
        fused = (
            "import torch\n\ndef gemm():\n" + COUNT_LOAD + "        pass\n"
            "\ndef invoke_fused_moe_triton_kernel(\n    num_tokens_post_padded: torch.Tensor,\n):\n    pass\n"
            "\ndef _prepare_expert_assignment(*,\n    weights_host_resident: bool = False,\n"
            ") -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:\n"
            '    """Prepare expert assignments."""\n' + ASSIGNMENT +
            "                1,\n            ),\n        )\n"
        )
        experts = "class Experts:\n    def apply(self):\n" + CALL + "            )\n        )\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, source in ((RELATIVE, fused), (EXPERTS, experts)):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
            install(root)
            install(root)
            self.assertIn(MARKER, (root / RELATIVE).read_text())
            self.assertIn("fi_route_bf16=", (root / EXPERTS).read_text())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA-only stock router and Triton assignment checks")
    def test_cuda_stock_weights_and_implicit_assignment(self):
        from vllm.model_executor.layers.fused_moe.fused_moe import _prepare_expert_assignment
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import fused_topk

        if torch.cuda.get_device_capability() != (12, 0):
            self.skipTest("implicit assignment requires sm_120")
        logits = exact_cases("cuda")
        for m in SMALL:
            for scoring in ("softmax", "sigmoid"):
                for renorm in (False, True):
                    with self.subTest(m=m, scoring=scoring, renorm=renorm):
                        row_logits = logits[:m]
                        hidden = row_logits  # fused_topk uses only the row count and device
                        args = hidden, row_logits, TOPK, renorm, torch.int32, scoring
                        with route_mode(False):
                            w0, ids0, _ = fused_topk(*args)
                        with route_mode(True):
                            w1, ids1, _ = fused_topk(*args)
                        expected_w, expected_ids = reference_route(row_logits, scoring, renorm)
                        self.assert_bits(w0, w1)
                        self.assert_bits(w1, expected_w)
                        self.assertTrue(torch.equal(ids0, ids1))
                        self.assertTrue(torch.equal(ids1, expected_ids))
            config = {"BLOCK_SIZE_M": 16}
            for enabled in (False, True):
                with route_mode(enabled):
                    sorted_ids, expert_ids, count = _prepare_expert_assignment(
                        ids0, config, m, TOPK, E, None, fi_route_bf16=True,
                    )
                self.assertIsNone(sorted_ids)
                self.assertTrue(torch.equal(expert_ids, ids0.flatten()))
                if enabled:
                    self.assertIsNone(count)
                else:
                    self.assertEqual(count.item(), m * TOPK * 16)
        ids = logits[:1].expand(9, -1).contiguous()
        ids = fused_topk(ids, ids, TOPK, True)[1]
        with route_mode(True):
            sorted_ids, _, count = _prepare_expert_assignment(
                ids, config, 9, TOPK, E, None, fi_route_bf16=True,
            )
        self.assertIsNotNone(sorted_ids)
        self.assertIsNotNone(count)


if __name__ == "__main__":
    unittest.main()
