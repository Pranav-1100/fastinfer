#!/usr/bin/env python3
"""CPU checks plus optional G4 validation on a patched vLLM install.

Run locally: python vm/test_sm120_plans.py
Run on G4: python test_sm120_plans.py --cuda [--sweep] [--tune-out plans.json]
"""

import argparse
import ast
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import os
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

import expert_stats
import patch_vllm_bi as bi_patch
import patch_vllm_bi_nopad as nopad_patch
import patch_vllm_expert_dump as dump_patch
import patch_vllm_sm120_plans as plans_patch

REF = Path(__file__).resolve().parents[1] / "ref_repos" / "vllm"
CONFIG_SOURCE = "model_executor/kernels/linear/cute_dsl/skinny_gemm.py"
SM120 = "QWEN4_EXP_SM120_GEMM_PLANS"
BY_CAPABILITY = "QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY"
LARGE = ((9856, 2048), (12288, 2048))
NEW = ((10240, 2048), (1, 2048), (256, 8192))
WIDTHS = range(1, 9)
# TP1 Qwen4-35B-A3B linears per target step (qwen4_tensors.json): GDN qkvz x30,
# QSA qkv+indexer x10, GDN/QSA out x40, GDN b/a x30 (side stream), router x40,
# shared gate_up x40 and shared gate x40 (side stream), lm_head, PLE kv, HC final down.
TP1_CALLS = {
    (12288, 2048): 30, (9856, 2048): 10, (2048, 4096): 40, (64, 2048): 30,
    (256, 2048): 40, (1024, 2048): 40, (1, 2048): 40, (248320, 2048): 1,
    (10240, 2048): 1, (256, 8192): 1,
}


def pinned(relative):
    return subprocess.check_output(
        ["git", "-C", str(REF), "show", f"HEAD:vllm/{relative}"], text=True
    )


def exec_nodes(nodes, namespace):
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "<patch test>", "exec"), namespace)


def table_namespace(source, flag, **environ):
    from dataclasses import dataclass

    scope = {"dataclass": dataclass, "replace": replace, "os": SimpleNamespace(
        environ={"FI_SM120_PLANS": flag, **environ}
    )}
    config = next(
        node for node in ast.parse(pinned(CONFIG_SOURCE)).body
        if isinstance(node, ast.ClassDef) and node.name == "SkinnyGemmConfig"
    )
    exec_nodes([config], scope)
    tables = [
        node for node in ast.parse(source).body
        if (
            isinstance(node, ast.AnnAssign) and node.target.id.startswith("QWEN4_EXP_")
            or isinstance(node, ast.FunctionDef) and node.name == "_fi_complete_sm120_plans"
            or isinstance(node, ast.If) and "FI_SM120_PLANS" in ast.unparse(node.test)
            or isinstance(node, ast.Assign)
            and [ast.unparse(target) for target in node.targets] == ["_FI_SM120_STOCK_KEYS"]
        )
    ]
    exec_nodes(tables, scope)
    return scope


class PlansTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = pinned(plans_patch.RELATIVE)
        cls.patched = plans_patch.patch_source(cls.source)

    def test_disabled_idempotent_and_anchor(self):
        self.assertEqual(plans_patch.patch_source(self.patched), self.patched)
        with self.assertRaises(ValueError):
            plans_patch.patch_source(self.source.replace(plans_patch.TABLE_END, ""))
        stock = table_namespace(self.source, "")
        off = table_namespace(self.patched, "0")
        # The Config class is freshly defined for each namespace.
        self.assertEqual(repr(stock[BY_CAPABILITY]), repr(off[BY_CAPABILITY]))

    def test_coverage_and_constraints(self):
        off = table_namespace(self.patched, "0")
        on = table_namespace(self.patched, "1")
        plans = on[SM120]
        self.assertEqual(set(plans).difference(off[SM120]), set(NEW))
        self.assertIs(on[BY_CAPABILITY][(12, 0)], plans)
        for capability, table in off[BY_CAPABILITY].items():
            if capability != (12, 0):
                self.assertEqual(repr(table), repr(on[BY_CAPABILITY][capability]))
        for shape, plan in off[SM120].items():
            for m, config in plan.items():
                self.assertEqual(repr(plans[shape][m]), repr(config))
        for (n, k), plan in plans.items():
            with self.subTest(shape=(n, k)):
                self.assertTrue(set(WIDTHS) <= plan.keys())
                for m, config in plan.items():
                    tile_k = config.block_size * config.vector_width
                    self.assertEqual((config.num_rows, config.static_k), (m, k))
                    self.assertEqual(config.block_size % 32, 0)
                    self.assertEqual(n % config.outputs_per_block, 0)
                    self.assertEqual(k % tile_k, 0)
                    self.assertGreaterEqual(k // tile_k, 2)
        for shape in LARGE:
            self.assertEqual(set(plans[shape]), set(WIDTHS))
        stock = on["_FI_SM120_STOCK_KEYS"]
        self.assertEqual(stock, {shape: frozenset(plan) for shape, plan in off[SM120].items()})
        self.assertIsNone(off.get("_FI_SM120_STOCK_KEYS"))

    def test_real_dispatch_pins_bi_to_8_and_preserves_fallback(self):
        src = bi_patch.Patch(plans_patch.RELATIVE, self.source)
        bi_patch.patch_skinny(src)
        src.source += bi_patch.MARKER + "\n"
        cat_free = nopad_patch.patch_skinny(src.source)
        self.assertEqual(nopad_patch.patch_skinny(cat_free), cat_free)
        updated = plans_patch.patch_source(cat_free)
        self.assertEqual(nopad_patch.patch_skinny(updated), updated)
        scope = table_namespace(updated, "1")
        dispatch = next(
            node for node in ast.parse(updated).body
            if isinstance(node, ast.FunctionDef) and node.name == "_qwen4_exp_low_latency_gemm"
        )

        class Kernel:
            def is_available(self):
                return True

            def __call__(self, x, weight, config):
                return np.full((x.shape[0], 1), config.num_rows)

        scope.update(
            torch=SimpleNamespace(Tensor=object, nn=SimpleNamespace(
                functional=SimpleNamespace(linear=lambda x, w: "regular")
            )),
            envs=SimpleNamespace(VLLM_BATCH_INVARIANT=False),
            current_platform=SimpleNamespace(get_device_capability=lambda: (12, 0)),
            fi_bi_linear_enabled=lambda x, w: True,
            _fi_bi_pad_rows=lambda x: pack_calls.append(x.shape[0]) or np.empty((8, x.shape[1])),
            _fi_bi_can_skip_pack=lambda x: x.shape[0] == 8,
            _runtime_ok=lambda x, w, config: x.shape[0] == config.num_rows,
            shape_dynamic_skinny_gemm=Kernel(),
            _fi_bi_linear=lambda *args: "fixed cuBLAS",
        )
        pack_calls = []
        exec_nodes([dispatch], scope)
        gemm = scope[dispatch.name]
        for n, k in (*LARGE, *NEW):
            weight = SimpleNamespace(shape=(n, k))
            for m in WIDTHS:
                x = np.empty((m, k))
                np.testing.assert_array_equal(gemm(x, weight), np.full((m, 1), 8))
        self.assertEqual(pack_calls, list(range(1, 8)) * len(LARGE + NEW))
        self.assertEqual(gemm(np.empty((4, 2048)), SimpleNamespace(shape=(3, 2048))),
                         "fixed cuBLAS")

        scope["fi_bi_linear_enabled"] = lambda x, w: False
        for n, k in scope[SM120]:
            weight = SimpleNamespace(shape=(n, k))
            for m in WIDTHS:
                x = np.empty((m, k))
                np.testing.assert_array_equal(gemm(x, weight), np.full((m, 1), m))


class PadTests(unittest.TestCase):
    def test_pad_install_and_fail_closed(self):
        src = bi_patch.Patch(nopad_patch.RELATIVE, pinned(nopad_patch.RELATIVE))
        with self.assertRaises(ValueError):
            nopad_patch.patch_source(src.source)
        bi_patch.patch_dense(src)
        src.source += bi_patch.MARKER + "\n"
        installed = nopad_patch.patch_source(src.source)
        self.assertEqual(nopad_patch.patch_source(installed), installed)
        with self.assertRaises(ValueError):
            nopad_patch.patch_source(src.source.replace("return torch.cat", "return cat"))
        compile(installed, "<installed pad>", "exec")

    def test_pack_kernel_mask_and_raw_bits(self):
        # Emulate the pinned Triton kernel's integer loads and stores with bounds
        # checks, using its actual Python body and real strided view offsets.
        class Pointer:
            def __init__(self, buf, offset=0):
                self.buf = buf
                self.offset = offset

            def to(self, dtype):
                return self

            def __add__(self, offsets):
                return Pointer(self.buf, self.offset + offsets)

        def load(pointer, mask, other):
            values = np.full(mask.shape, other, dtype=pointer.buf.dtype)
            values[mask] = pointer.buf[pointer.offset[mask]]
            return values

        def store(pointer, values, mask):
            pointer.buf[pointer.offset[mask]] = values[mask]

        block = 256
        tl = SimpleNamespace(
            program_id=lambda axis: pid, pointer_type=lambda dtype: dtype,
            uint16=np.uint16, constexpr=int, arange=np.arange, load=load, store=store,
        )
        kernel = next(
            node.body[1] for node in ast.parse(nopad_patch.NEW_PAD).body
            if isinstance(node, ast.If)
        )
        kernel.decorator_list = []
        scope = {"_fi_bi_tl": tl}
        exec_nodes([kernel], scope)
        data = np.arange(2**16, dtype=np.uint16)
        for k, view in ((8192, data.reshape(8, 8192)),
                        (35, data.reshape(8, 8192)[:, 1:71:2])):
            strides = [stride // data.itemsize for stride in view.strides]
            offset = (view.ctypes.data - data.ctypes.data) // data.itemsize
            for m in WIDTHS:
                packed = np.full((8, k), 0xAAAA, dtype=np.uint16)
                for pid in range((packed.size + block - 1) // block):
                    scope[kernel.name](
                        Pointer(data, offset), Pointer(packed.ravel()), m, k, *strides, block
                    )
                np.testing.assert_array_equal(packed[:m], view[:m])
                np.testing.assert_array_equal(packed[m:], 0)


class DumpTests(unittest.TestCase):
    def test_worker_patch_anchors(self):
        src = pinned(dump_patch.RELATIVE)
        installed = dump_patch.patch_source(src)
        self.assertEqual(dump_patch.patch_source(installed), installed)
        compile(installed, "<installed recorder>", "exec")
        with self.assertRaises(ValueError):
            dump_patch.patch_source(src.replace("self.kv_connector.finish_forward()", ""))

    def test_dump_roundtrip_and_union(self):
        scope = {"np": np, "struct": struct}
        exec(dump_patch.DUMP, scope)
        encode = scope["_fi_expert_dump_round"]
        row1 = np.array([[[255, 1], [11, 12]]])
        row2 = np.array([[[1, 2], [11, 12]]])
        row3 = np.array([[[3, 4], [13, 14]]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experts.bin"
            for experts in (256, 257):
                first = row1.copy()
                first[0, 0, 0] = experts - 1
                rows = np.concatenate([first, row2, row3])
                header = dump_patch.HEADER.pack(dump_patch.MAGIC, 2, 2, experts, 4)
                blob = header + encode(first, experts) + encode(rows, experts)
                path.write_bytes(blob)
                pairs = list(expert_stats.read_rounds(path))
                np.testing.assert_array_equal(pairs[0][0], first)
                np.testing.assert_array_equal(pairs[1][0], rows)
                np.testing.assert_array_equal(pairs[1][1], [5, 4])
                summary = {(entry[0], entry[1]): entry[2:]
                           for entry in expert_stats.summarize([path])}
                self.assertEqual(summary[0, 3][:6], (1, 5, 5, 5, 5, 5))
                np.testing.assert_array_equal(summary[0, 3][-1], [2, 1, 2])
                np.testing.assert_array_equal(summary[1, 3][-1], [2, 0, 2])
                path.write_bytes(blob[:-1])
                with self.assertRaisesRegex(ValueError, "truncated"):
                    list(expert_stats.read_rounds(path))
                path.write_bytes(blob[:-2] + b"\x01\x00")
                with self.assertRaisesRegex(ValueError, "stored union"):
                    list(expert_stats.summarize([path]))
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            encode(-row1, 256)

    def test_dump_writer_keeps_order_across_slot_reuse(self):
        class Slot:
            def __init__(self, contents):
                self.contents = contents

            def __getitem__(self, rows):
                return Slot(self.contents[rows])

            def copy_(self, source, non_blocking):
                self.contents[:] = source

            def numpy(self):
                return self.contents

        scope = {"np": np, "struct": struct}
        exec(dump_patch.DUMP, scope)
        dump = scope["_FiExpertDump"].__new__(scope["_FiExpertDump"])
        dump.max_rows, dump.num_experts, dump.next_slot = 4, 256, 0
        dump.pending = deque()
        dump.capture = SimpleNamespace(device_buffer=np.empty((4, 1, 2), dtype=np.int32))
        dump.slots = [Slot(np.empty_like(dump.capture.device_buffer)) for _ in range(3)]
        dump.events = [SimpleNamespace(record=lambda: None, synchronize=lambda: None)
                       for _ in dump.slots]
        dump.file = io.BytesIO()
        dump.writer = ThreadPoolExecutor(max_workers=1)
        dump.file.write(dump_patch.HEADER.pack(dump_patch.MAGIC, 1, 2, 256, 4))
        expected = []
        try:
            for i in range(21):
                rows = i % 4 + 1
                source = dump.capture.device_buffer[:rows]
                source[:] = np.arange(rows * 2).reshape(rows, 1, 2) + i
                expected.append(source.copy())
                dump.submit(rows)
            dump.writer.shutdown(wait=True)
            payload = dump.file.getvalue()
        finally:
            dump.close()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experts.bin"
            path.write_bytes(payload)
            actual = list(expert_stats.read_rounds(path))
            self.assertEqual(len(actual), len(expected))
            for (ids, union), wanted in zip(actual, expected):
                np.testing.assert_array_equal(ids, wanted)
                np.testing.assert_array_equal(union, [wanted.size])


class OverrideTests(unittest.TestCase):
    def test_tuned_file_sets_drops_and_rejects(self):
        patched = plans_patch.patch_source(pinned(plans_patch.RELATIVE))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plans.json"

            def load(entries):
                path.write_text(json.dumps({"plans": entries}))
                return table_namespace(patched, "1", FI_SM120_PLANS_FILE=str(path))[SM120]

            plans = load([[12288, 2048, 8, [32, 1, 2, 4]], [1, 2048, 3, None]])
            config = plans[12288, 2048][8]
            self.assertEqual(
                (config.num_rows, config.block_size, config.outputs_per_block,
                 config.k_unroll, config.vector_width, config.static_k),
                (8, 32, 1, 2, 4, 2048),
            )
            self.assertNotIn(3, plans[1, 2048])
            self.assertIn(2, plans[1, 2048])
            plans = load([[256, 8192, m, None] for m in range(1, 9)])
            self.assertNotIn((256, 8192), plans)
            for bad in ([48, 1, 1, 4], [256, 1, 1, 8], [32, 5, 1, 4], [32, 1, 1, 3]):
                with self.assertRaises(ValueError, msg=bad):
                    load([[12288, 2048, 8, bad]])
            with self.assertRaises(ValueError):
                load([[12288, 2048, 17, [32, 1, 2, 4]]])


class CanSkipTests(unittest.TestCase):
    def test_skip_only_packed_eight_rows(self):
        def tensor(m, k, stride):
            return SimpleNamespace(shape=(m, k), stride=lambda: stride)

        for enabled in (True, False):
            scope = {"torch": SimpleNamespace(Tensor=object), "FI_BI_NOPAD": enabled}
            exec(nopad_patch.CAN_SKIP, scope)
            skip = scope["_fi_bi_can_skip_pack"]
            self.assertEqual(skip(tensor(8, 2048, (2048, 1))), enabled)
            for x in (tensor(7, 2048, (2048, 1)), tensor(8, 2048, (4096, 1)),
                      tensor(8, 2048, (2048, 2)), tensor(1, 2048, (2048, 1))):
                self.assertFalse(skip(x))


class SweepTuneTests(unittest.TestCase):
    """sweep_and_tune with fake kernels and timings: retention rule and JSON round trip."""

    SHAPES = {(64, 2048): 30, (256, 2048): 40, (1, 2048): 40, (256, 8192): 1}
    tune = None  # replaced by mutation tests

    def run_tune(self, wrong_tile=None):
        import torch

        scope = table_namespace(plans_patch.patch_source(pinned(plans_patch.RELATIVE)), "1")
        plans = {shape: scope[SM120][shape] for shape in self.SHAPES}
        last = {}

        def linear(x, weight):
            last.update(kind="cublas", shape=tuple(weight.shape))
            return torch.nn.functional.linear(x, weight)

        def gemm(x, weight, config):
            if config.num_rows != x.shape[0]:
                raise ValueError("config num_rows must match M")
            last.update(kind="tile", shape=tuple(weight.shape), tile=(
                config.block_size, config.outputs_per_block, config.k_unroll,
                config.vector_width))
            out = torch.nn.functional.linear(x.float(), weight.float()).to(x.dtype)
            return out * 0 if last["tile"] == wrong_tile else out

        def dispatch(x, weight):
            config = plans.get(tuple(weight.shape), {}).get(x.shape[0])
            return linear(x, weight) if config is None else gemm(x, weight, config)

        def measure(operation):
            operation()
            if last["kind"] == "cublas":
                return 10.0, 10.0
            if last["shape"] == (1, 2048):
                return 15.0, 15.0  # every tile loses: dropped
            if last["shape"] == (256, 8192):
                return 5.0, 20.0  # hot wins, L2-flushed loses: dropped
            return {(64, 2, 2, 4): (8.0, 9.0), (32, 1, 2, 4): (8.0, 9.5)}.get(
                last["tile"], (9.0, 9.8))

        skinny = SimpleNamespace(
            _FI_SM120_STOCK_KEYS=scope["_FI_SM120_STOCK_KEYS"],
            SkinnyGemmConfig=scope["SkinnyGemmConfig"],
            shape_dynamic_skinny_gemm=gemm, _qwen4_exp_low_latency_gemm=dispatch,
        )

        def bits_equal(left, right, label):
            if not torch.equal(left, right):
                raise AssertionError(label)

        tune = self.tune or sweep_and_tune
        saved, tune.__globals__["TP1_CALLS"] = tune.__globals__["TP1_CALLS"], self.SHAPES
        try:
            with tempfile.TemporaryDirectory() as tmp, \
                    contextlib.redirect_stdout(io.StringIO()) as log:
                out = Path(tmp) / "plans.json"
                entries = tune(plans, skinny, measure,
                               lambda *shape: torch.randn(*shape, dtype=torch.bfloat16),
                               bits_equal, linear, True, out)
                written = json.loads(out.read_text())["plans"]
                loaded = table_namespace(plans_patch.patch_source(pinned(plans_patch.RELATIVE)),
                                         "1", FI_SM120_PLANS_FILE=str(out))[SM120]
        finally:
            tune.__globals__["TP1_CALLS"] = saved
        return entries, written, loaded, log.getvalue()

    def test_keeps_only_double_wins_and_loads(self):
        entries, written, loaded, log = self.run_tune()
        self.assertEqual(entries, written)
        self.assertEqual(len(entries), len(self.SHAPES) * len(WIDTHS))
        for n, k, m, tile in entries:
            wanted = [64, 2, 2, 4] if n in (64, 256) and k == 2048 else None
            self.assertEqual(tile, wanted, (n, k, m))
        for shape in ((64, 2048), (256, 2048)):
            for m in WIDTHS:
                config = loaded[shape][m]
                self.assertEqual((config.num_rows, config.block_size, config.outputs_per_block,
                                  config.k_unroll, config.vector_width, config.static_k),
                                 (m, 64, 2, 2, 4, 2048))
        # All M=1..8 dropped: the shape leaves the table (F.linear / fixed-M cuBLAS).
        self.assertNotIn((1, 2048), loaded)
        self.assertNotIn((256, 8192), loaded)
        self.assertIn("BI(M=8 for all widths)", log)

    def test_wrong_tile_output_is_rejected(self):
        with self.assertRaisesRegex(AssertionError, "wrong for"):
            self.run_tune(wrong_tile=(64, 2, 2, 4))


def run_test(case, name, **attrs):
    test = case(name)
    for key, value in attrs.items():
        setattr(test, key, value)
    getattr(test, name)()


class MutationTests(unittest.TestCase):
    """Seeded bugs that the CPU checks above must catch."""

    def plans_mutant(self, old, new):
        source = pinned(plans_patch.RELATIVE)
        original = plans_patch.PLANS
        self.assertEqual(original.count(old), 1, old)
        plans_patch.PLANS = original.replace(old, new)
        try:
            return source, plans_patch.patch_source(source)
        finally:
            plans_patch.PLANS = original

    def assert_caught(self, case, name, **attrs):
        with self.assertRaises((AssertionError, KeyError, ValueError)):
            run_test(case, name, **attrs)

    def test_clean_versions_pass(self):
        source = pinned(plans_patch.RELATIVE)
        run_test(PlansTests, "test_coverage_and_constraints",
                 source=source, patched=plans_patch.patch_source(source))
        run_test(PlansTests, "test_real_dispatch_pins_bi_to_8_and_preserves_fallback",
                 source=source)
        run_test(PadTests, "test_pack_kernel_mask_and_raw_bits")

    def test_wrong_m_key(self):
        for old, new in (
            ("plan[m] = replace(plan[4], num_rows=m)", "plan[m] = plan[4]"),
            ("plan[m] = replace(plan[source_m], num_rows=m)", "plan[m] = plan[source_m]"),
            # Truncating range(5, 9) is an equivalent mutant: the fill loop derives the same tiles.
            ("plan[m] = replace(plan[4], num_rows=m)", "plan[m - 1] = replace(plan[4], num_rows=m)"),
            ("((1, 2), (6, 4), (8, 6), (5, 6), (7, 8))", "((1, 2), (6, 4), (8, 6), (5, 6))"),
        ):
            source, mutant = self.plans_mutant(old, new)
            self.assert_caught(PlansTests, "test_coverage_and_constraints",
                               source=source, patched=mutant)

    def test_wrong_tile(self):
        for old, new in (
            ("SkinnyGemmConfig(m, 128, 2, k_unroll=4, vector_width=4, static_k=8192)",
             "SkinnyGemmConfig(m, 96, 2, k_unroll=4, vector_width=4, static_k=8192)"),
            ("SkinnyGemmConfig(m, 128, 1, k_unroll=4, vector_width=4, static_k=2048)",
             "SkinnyGemmConfig(m, 128, 2, k_unroll=4, vector_width=4, static_k=2048)"),
            ("SkinnyGemmConfig(m, 128, 1, k_unroll=4, vector_width=4, static_k=2048)",
             "SkinnyGemmConfig(m, 256, 1, k_unroll=4, vector_width=8, static_k=2048)"),
            ("plans[(10240, 2048)] = dict(plans[(12288, 2048)])",
             "plans[(10240, 2048)] = dict(plans[(2048, 4096)])"),
        ):
            source, mutant = self.plans_mutant(old, new)
            self.assert_caught(PlansTests, "test_coverage_and_constraints",
                               source=source, patched=mutant)

    def test_bi_pin_follows_live_m(self):
        original = bi_patch.patch_skinny

        def mutant(p):
            original(p)
            p.source = p.source.replace("plan.get(8)", "plan.get(x.shape[0])", 1)

        bi_patch.patch_skinny = mutant
        try:
            self.assert_caught(PlansTests, "test_real_dispatch_pins_bi_to_8_and_preserves_fallback",
                               source=pinned(plans_patch.RELATIVE))
        finally:
            bi_patch.patch_skinny = original

    def test_pad_stale_rows(self):
        original = nopad_patch.NEW_PAD
        for old, new in (
            ("_fi_bi_tl.store(packed + offsets, values, row < 8)",
             "_fi_bi_tl.store(packed + offsets, values, row < M)"),
            ("x + row * stride_m + col * stride_k, row < M, other=0",
             "x + row * stride_m + col * stride_k, row < 8, other=0"),
            ("row < M, other=0", "row < M, other=1"),
            ("col = offsets % K", "col = offsets % (K + 1)"),
        ):
            self.assertEqual(original.count(old), 1, old)
            nopad_patch.NEW_PAD = original.replace(old, new)
            try:
                self.assert_caught(PadTests, "test_pack_kernel_mask_and_raw_bits")
            finally:
                nopad_patch.NEW_PAD = original

    def test_tune_keeps_hot_only_win(self):
        import inspect

        source = inspect.getsource(sweep_and_tune)
        old = "keep = timed[best][0] < base[0] and timed[best][1] < base[1]"
        self.assertEqual(source.count(old), 1)
        scope = dict(globals())
        exec(source.replace(old, old.replace(" and ", " or ")), scope)
        self.assert_caught(SweepTuneTests, "test_keeps_only_double_wins_and_loads",
                           tune=scope["sweep_and_tune"])

    def test_can_skip_any_width(self):
        original = nopad_patch.CAN_SKIP
        nopad_patch.CAN_SKIP = original.replace("x.shape[0] == 8", "x.shape[0] <= 8")
        try:
            self.assert_caught(CanSkipTests, "test_skip_only_packed_eight_rows")
        finally:
            nopad_patch.CAN_SKIP = original


def apply_all_twice(patch_dir, tree, python):
    """Run every patch_vllm_*.py in sorted order, twice, as smoke_vllm.py does."""
    names = sorted(n.name for n in patch_dir.glob("patch_vllm_*.py"))
    env = dict(os.environ, PYTHONPATH=str(tree))
    for attempt in (1, 2):
        for name in names:
            run = subprocess.run([python, str(patch_dir / name)], cwd=tree.parent, env=env,
                                 capture_output=True, text=True)
            if run.returncode:
                return f"pass {attempt} {name}: {(run.stdout + run.stderr)[-400:]}"
    return None


class ComposeTests(unittest.TestCase):
    """All patches compose and re-apply; reproduces the expert_dump idempotency break."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name) / "base"
        cls.base.mkdir()
        archive = subprocess.run(["git", "-C", str(REF), "archive", "HEAD", "vllm"],
                                 capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(cls.base)], input=archive, check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def compose(self, label, mutate=None):
        import shutil
        import sys

        root = Path(self.tmp.name) / label
        patches = root / "vm"
        shutil.copytree(Path(__file__).resolve().parent, patches,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("fi_gdn_fused.py", "fi_k30.py", "fi_k32.py", "fi_k31.py",
                     "fi_moe_align1cta.py"):
            shutil.copyfile(Path(__file__).resolve().parents[1] / "engine/kernels" / name,
                            patches / name)
        if mutate:
            mutate(patches)
        tree = root / "tree"
        shutil.copytree(self.base, tree)
        error = apply_all_twice(patches, tree, sys.executable)
        if error is None:
            for path in (tree / "vllm").rglob("*.py"):
                compile(path.read_bytes(), str(path), "exec")
        return error

    def test_all_patches_twice(self):
        self.assertIsNone(self.compose("clean"))

    def test_old_dump_import_anchor_breaks_width_second_pass(self):
        def old_anchor(patches):
            path = patches / "patch_vllm_expert_dump.py"
            text = path.read_text()
            new = ('        "from typing import Any, NamedTuple\\n",\n'
                   '        "import os as _fi_expert_os\\nimport struct\\nfrom typing import Any, NamedTuple\\n",\n')
            old = ('        "import functools\\n",\n'
                   '        "import functools\\nimport os as _fi_expert_os\\nimport struct\\n",\n')
            self.assertEqual(text.count(new), 1)
            path.write_text(text.replace(new, old))

        error = self.compose("old_dump_anchor", old_anchor)
        self.assertIsNotNone(error)
        self.assertIn("pass 2 patch_vllm_dflash_width.py", error)
        self.assertIn("host policy dependencies' matched 0 times", error)


def cuda_check(sweep, tune_out=None):
    os.environ.update(FI_BI_M8="1", FI_BI_NOPAD="1", FI_SM120_PLANS="1",
                      VLLM_BATCH_INVARIANT="0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from vllm.model_executor.layers import utils
    from vllm.models.qwen4_exp.nvidia import low_latency_gemm as skinny

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("--cuda requires the patched SM120 vLLM wheel")
    if not skinny.shape_dynamic_skinny_gemm.is_available():
        raise RuntimeError("CuTe skinny GEMM is unavailable")
    torch.manual_seed(808)
    torch.set_grad_enabled(False)
    warmup = torch.cuda.Stream()

    def bits_equal(left, right, label):
        if not torch.equal(left.view(torch.int16), right.view(torch.int16)):
            raise AssertionError(f"bit mismatch: {label}")

    def capture(operation):
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            operation()
        torch.cuda.current_stream().wait_stream(warmup)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = operation()
        return graph, output

    def compare_capture(operation, x, label):
        # Compile both variants before capture. Each graph replays on two
        # different inputs to check that it reads the current activation.
        def run_pair():
            utils.FI_BI_NOPAD = False
            padded = operation(x)
            utils.FI_BI_NOPAD = True
            return padded, operation(x)

        graph, (padded, packed) = capture(run_pair)
        graph.replay()
        bits_equal(padded, packed, label)
        x.copy_(x.flip(0))
        graph.replay()
        bits_equal(padded, packed, f"{label} replay")
        return packed.clone()

    dtype = {"device": "cuda", "dtype": torch.bfloat16}
    raw = torch.arange(2**16, device="cuda", dtype=torch.int32)
    raw = raw.to(torch.int16).view(torch.bfloat16).reshape(8, 8192)
    for x in (raw, raw[:, 1:71:2]):
        for m in WIDTHS:
            compare_capture(torch.ops.vllm.fi_bi_pad_rows, x[:m], f"pad K={x.shape[1]} M={m}")

    plans = skinny.QWEN4_EXP_SM120_GEMM_PLANS
    for n, k in (*sorted(plans), (13, 2048)):
        # The extra shape exercises the fixed cuBLAS fallback. A tuned
        # FI_SM120_PLANS_FILE may drop M=8 on purpose (cuBLAS won there).
        if (n, k) != (13, 2048) and 8 not in plans[n, k]:
            print(f"note: no BI M=8 plan for {(n, k)}; checking the fixed cuBLAS path")
        weight = torch.randn(n, k, **dtype)
        x_full = torch.randn(8, k * 2, **dtype)[:, ::2]
        def run(x):
            return skinny._qwen4_exp_low_latency_gemm(x, weight)

        full = run(x_full)
        for m in WIDTHS:
            x = x_full[:m].clone()
            result = compare_capture(run, x, f"BI {(m, n, k)}")
            bits_equal(result, full[:m].flip(0), f"BI cross-width {(m, n, k)}")
        for row in range(8):
            bits_equal(run(x_full[row:row + 1]), full[row:row + 1],
                       f"BI cross-position row={row} N={n} K={k}")
        print(f"bitwise PASS N={n} K={k}", flush=True)
        del x_full, full, result

    if not (sweep or tune_out):
        return
    utils.FI_BI_M8 = False
    flush = torch.empty(256 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    def measure(operation, reps=10):
        """Graph-replay medians in us: (hot per call over `reps` calls, one call after an L2 flush)."""
        hot_graph, hot_out = capture(lambda: [operation() for _ in range(reps)])
        cold_graph, cold_out = capture(operation)
        timings = []
        for graph, cold, scale in ((hot_graph, False, reps), (cold_graph, True, 1)):
            graph.replay()
            samples = []
            for _ in range(21):
                if cold:
                    flush.fill_(1)
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples.append(1000 * start.elapsed_time(end) / scale)
            timings.append(float(np.median(samples)))
        del hot_graph, hot_out, cold_graph, cold_out
        return tuple(timings)

    sweep_and_tune(plans, skinny, measure, lambda *shape: torch.randn(*shape, **dtype),
                   bits_equal, torch.nn.functional.linear, sweep, tune_out)


def sweep_and_tune(plans, skinny, measure, randn, bits_equal, linear, sweep, tune_out):
    """Time planned dispatch against cuBLAS and optionally pick tiles (CPU-testable)."""
    stock_keys = skinny._FI_SM120_STOCK_KEYS or {}
    planned, cublas = {}, {}
    if sweep:
        print("N,K,M,plan_hot_us,plan_l2flushed_us,cublas_hot_us,cublas_l2flushed_us,stock", flush=True)
        for (n, k), plan in sorted(plans.items()):
            weight = randn(n, k)
            x = randn(8, k)
            for m in WIDTHS:
                def run():
                    return skinny._qwen4_exp_low_latency_gemm(x[:m], weight)

                direct = (skinny.shape_dynamic_skinny_gemm(x[:m], weight, plan[m])
                          if m in plan else linear(x[:m], weight))
                bits_equal(run(), direct, f"non-BI planned dispatch {(m, n, k)}")
                planned[n, k, m] = measure(run) if m in plan else None
                cublas[n, k, m] = measure(lambda: linear(x[:m], weight))
                stock = "plan" if m in stock_keys.get((n, k), ()) else "cublas"
                p_hot, p_cold = planned[n, k, m] or (float("nan"),) * 2
                print(f"{n},{k},{m},{p_hot:.2f},{p_cold:.2f},"
                      f"{cublas[n, k, m][0]:.2f},{cublas[n, k, m][1]:.2f},{stock}", flush=True)

        # Per target step: sum over TP1 shapes of calls x L2-flushed us. Shared
        # expert (1024/1 rows) and GDN b/a (64) run on side streams.
        def per_step(choice, m):
            return sum(calls * choice(n, k, m)[1]
                       for (n, k), calls in TP1_CALLS.items() if (n, k, m) in cublas)

        def stock_choice(n, k, m):
            in_stock = m in stock_keys.get((n, k), ())
            return planned[n, k, m] if in_stock and planned[n, k, m] else cublas[n, k, m]

        def plan_choice(n, k, m):
            return planned[n, k, m] or cublas[n, k, m]

        print("M,stock_step_us,plans_step_us (L2-flushed, TP1 shapes x calls)", flush=True)
        for m in WIDTHS:
            print(f"{m},{per_step(stock_choice, m):.1f},{per_step(plan_choice, m):.1f}", flush=True)
        # FI_BI_M8 runs every M<=8 at M=8 (plus one pack per call, not timed here).
        print(f"BI(M=8 for all widths),{per_step(stock_choice, 8):.1f},"
              f"{per_step(plan_choice, 8):.1f}", flush=True)

    if not tune_out:
        return None
    # Candidate tiles: every tile the SM120 table uses at this K, plus a few
    # common ones; keep the fastest only where it beats cuBLAS hot AND flushed
    # (the upstream retention rule). Writes FI_SM120_PLANS_FILE entries for
    # M=1..8 of the TP1 shapes; null means F.linear at that M (and fixed-M
    # cuBLAS under FI_BI_M8 when M=8 is null).
    pools = {}
    for (n, k), plan in plans.items():
        pools.setdefault(k, set()).update(
            (c.block_size, c.outputs_per_block, c.k_unroll, c.vector_width)
            for c in plan.values()
        )
    common = {(32, 1, 2, 4), (64, 2, 2, 4), (128, 1, 4, 4), (128, 4, 2, 4)}
    entries = []
    print("TUNE N,K,M,best_tile,best_hot_us,best_l2flushed_us,cublas_hot_us,"
          "cublas_l2flushed_us,keep", flush=True)
    for (n, k) in TP1_CALLS:
        weight = randn(n, k)
        x = randn(8, k)
        tiles = sorted(
            tile for tile in pools.get(k, set()) | common
            if n % tile[1] == 0 and k % (tile[0] * tile[3]) == 0
            and k // (tile[0] * tile[3]) >= 2
        )
        for m in WIDTHS:
            reference = linear(x[:m], weight).float()
            base = cublas.get((n, k, m)) or measure(lambda: linear(x[:m], weight))
            timed = {}
            for block, outputs, unroll, vector in tiles:
                config = skinny.SkinnyGemmConfig(
                    m, block, outputs, k_unroll=unroll, vector_width=vector, static_k=k
                )

                def run():
                    return skinny.shape_dynamic_skinny_gemm(x[:m], weight, config)

                error = (run().float() - reference).abs().max().item()
                if error > 1e-2 * reference.abs().max().item() + 1e-2:
                    raise AssertionError(f"tile {config} wrong for {(n, k)}: max err {error}")
                timed[block, outputs, unroll, vector] = measure(run)
            best = min(timed, key=lambda tile: (timed[tile][1], timed[tile][0]))
            keep = timed[best][0] < base[0] and timed[best][1] < base[1]
            entries.append([n, k, m, list(best) if keep else None])
            print(f"TUNE {n},{k},{m},{'/'.join(map(str, best))},{timed[best][0]:.2f},"
                  f"{timed[best][1]:.2f},{base[0]:.2f},{base[1]:.2f},{int(keep)}", flush=True)
    Path(tune_out).write_text(json.dumps({"plans": entries}, indent=1) + "\n")
    print(f"wrote {len(entries)} entries to {tune_out}; set FI_SM120_PLANS_FILE "
          "to it in EVERY plans arm, including its BI reference", flush=True)
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="run raw-bit and GEMM graph checks on G4")
    parser.add_argument("--sweep", action="store_true",
                        help="include G4 hot and L2-flushed graph timing against cuBLAS")
    parser.add_argument("--tune-out", type=Path,
                        help="search tiles for the TP1 shapes and write an FI_SM120_PLANS_FILE JSON")
    args = parser.parse_args()
    if args.cuda or args.sweep or args.tune_out:
        cuda_check(args.sweep, args.tune_out)
    else:
        unittest.main(argv=[__file__], verbosity=2)
