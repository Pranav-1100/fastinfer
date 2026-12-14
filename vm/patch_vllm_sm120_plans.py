#!/usr/bin/env python3
"""Install opt-in Qwen4 SM120 skinny GEMM plans on the pinned vLLM wheel."""

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import stat
import tempfile

RELATIVE = "models/qwen4_exp/nvidia/low_latency_gemm.py"
MARKER = "# fastinfer: FI_SM120_PLANS (32f238dfd)"
IMPORT = "import functools\n"
TABLE_END = "\n\nQWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[\n"

# Retain every upstream entry. The source M selects a nearby SM120 tile with
# the same K. These are fixed starting points for the G4 graph sweep.
PLANS = '''
def _fi_complete_sm120_plans() -> dict[tuple[int, int], frozenset[int]]:
    plans = QWEN4_EXP_SM120_GEMM_PLANS
    stock = {shape: frozenset(plan) for shape, plan in plans.items()}

    # The larger dense projections have no M>4 entries at all. Start with
    # their tuned M=4 tiles, including for the fixed BI width. C=1 verify is
    # at most 8 rows; M=9..16 stays on F.linear (unswept, extra warmup compiles).
    for shape in ((9856, 2048), (12288, 2048)):
        plan = plans[shape]
        for m in range(5, 9):
            plan[m] = replace(plan[4], num_rows=m)

    # PLE KV projection, scalar shared-expert gate, and HC down projection.
    plans[(10240, 2048)] = dict(plans[(12288, 2048)])
    plans[(1, 2048)] = {
        m: SkinnyGemmConfig(m, 128, 1, k_unroll=4, vector_width=4, static_k=2048)
        for m in range(1, 9)
    }
    plans[(256, 8192)] = {
        m: SkinnyGemmConfig(m, 128, 2, k_unroll=4, vector_width=4, static_k=8192)
        for m in range(1, 9)
    }

    for plan in plans.values():
        for m, source_m in ((1, 2), (6, 4), (8, 6), (5, 6), (7, 8)):
            if m not in plan:
                plan[m] = replace(plan[source_m], num_rows=m)

    # Optional G4-tuned overrides written by test_sm120_plans.py --tune-out:
    # {"plans": [[N, K, M, [block, outputs, k_unroll, vector] or null], ...]}.
    # null drops the entry (F.linear). Loaded once at import, so every M keeps
    # one fixed config and FI_BI_M8 still pins all M<=8 to plan[8].
    path = os.environ.get("FI_SM120_PLANS_FILE")
    if path:
        import json

        with open(path) as file:
            entries = json.load(file)["plans"]
        for n, k, m, tile in entries:
            shape = (int(n), int(k))
            m = int(m)
            if not 1 <= m <= 16:
                raise ValueError(f"FI_SM120_PLANS_FILE: bad M {m} for {shape}")
            if tile is None:
                plans.get(shape, {}).pop(m, None)
                continue
            block, outputs, unroll, vector = (int(value) for value in tile)
            if not (
                block > 0 and block % 32 == 0 and outputs >= 1 and unroll >= 1
                and vector in (2, 4, 8) and shape[0] % outputs == 0
                and shape[1] % (block * vector) == 0
                and shape[1] // (block * vector) >= 2
            ):
                raise ValueError(f"FI_SM120_PLANS_FILE: invalid tile {tile} for {shape}")
            plans.setdefault(shape, {})[m] = SkinnyGemmConfig(
                m, block, outputs, k_unroll=unroll, vector_width=vector,
                static_k=shape[1],
            )
        for shape in [shape for shape, plan in plans.items() if not plan]:
            del plans[shape]
    # Server-log proof for the run gate (child of vLLM's configured logger).
    import logging

    logging.getLogger("vllm.fastinfer.sm120_plans").info(
        "FI_SM120_PLANS active: %d shapes, %d M entries, overrides=%s",
        len(plans), sum(map(len, plans.values())), path or "none",
    )
    return stock


# Upstream (stock) M keys per shape; None when FI_SM120_PLANS is off.
_FI_SM120_STOCK_KEYS = None
if os.environ.get("FI_SM120_PLANS") == "1":
    _FI_SM120_STOCK_KEYS = _fi_complete_sm120_plans()
'''


def patch_source(source):
    edits = (
        (IMPORT, IMPORT + "import os\nfrom dataclasses import replace\n"),
        (TABLE_END, f"\n\n{MARKER}\n" + PLANS + TABLE_END),
    )
    marked = MARKER in source.splitlines()
    for old, new in edits:
        anchor = new if marked else old
        if source.count(anchor) != 1:
            raise ValueError(f"{RELATIVE}: expected one anchor for {old.strip()!r}")
    if marked:
        return source
    # Check the pinned table declaration before mutating the following mapping.
    table = "QWEN4_EXP_SM120_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {"
    if source.count(table) != 1:
        raise ValueError(f"{RELATIVE}: missing SM120 table declaration")
    for old, new in edits:
        source = source.replace(old, new, 1)
    return source


def install(root):
    path = root / RELATIVE
    source = path.read_text()
    updated = patch_source(source)
    if updated == source:
        print(f"Already patched {path}")
        return
    compile(updated, str(path), "exec")
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            os.fchmod(tmp.fileno(), stat.S_IMODE(path.stat().st_mode))
            tmp.write(updated)
            tmp.flush()
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)
    print(f"Installed FI_SM120_PLANS in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="vLLM package root")
    args = parser.parse_args()
    root = args.root
    if root is None:
        spec = importlib.util.find_spec("vllm")
        if spec is None or spec.origin is None:
            parser.error("vLLM package not found")
        root = Path(spec.origin).resolve().parent
    fd = os.open(root, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        install(root)
    finally:
        os.close(fd)


if __name__ == "__main__":
    main()
