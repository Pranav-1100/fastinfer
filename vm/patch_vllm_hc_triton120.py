#!/usr/bin/env python3
"""Install the opt-in SM120 large-M HC dispatch from vLLM 4d8cfab15c."""

from importlib.util import find_spec
from pathlib import Path

TARGET = "models/qwen4_exp/nvidia/hyperconnection.py"
BI = (
    "self._use_hc_up_gate_mix_triton = not batch_invariant and (\n",
    "self._use_hc_up_gate_mix_triton = (\n"
    "            up_unquantized\n            and not batch_invariant\n",
)
ANCHOR = "        if not lora and sm90:\n"
EDIT = """        # fastinfer: FI_HC_TRITON120 (vLLM 4d8cfab15c)
        if (
            not lora and sm120 and num_tokens > 32
            and self._use_hc_up_gate_mix_triton
            and _fi_hc_os.environ.get("FI_HC_TRITON120") == "1"
        ):
            global _fi_hc_audit_pending
            if _fi_hc_audit_pending:
                print("FI_HC_TRITON120 dispatched", flush=True)
                _fi_hc_audit_pending = False
            # Upstream disables this support flag in batch-invariant mode.
            return hc_up_gate_mix_triton(lowrank, xn, w_up)

"""
IMPORT = "import os as _fi_hc_os\n\n"
AUDIT = '_fi_hc_audit_pending = _fi_hc_os.environ.get("FI_PLAN") in ("run38", "run39")\n\n'


def patch(source):
    if sum(source.count(anchor) for anchor in BI) != 1 or source.count(ANCHOR) != 1:
        raise ValueError("SM120/BI dispatch anchor mismatch")
    edits = ((ANCHOR, EDIT + ANCHOR), ("import torch\n", IMPORT + AUDIT + "import torch\n"))
    if "# fastinfer: FI_HC_TRITON120" in source or IMPORT in source:
        # Later overlays (k32 etc.) insert their own imports before
        # "import torch", so check the installed import on its own.
        if source.count(EDIT + ANCHOR) != 1 or source.count(IMPORT + AUDIT) != 1:
            raise ValueError("patched SM120 dispatch anchor mismatch")
        return source
    for before, after in edits:
        if source.count(before) != 1:
            raise ValueError(f"SM120 HC anchor mismatch: {before!r}")
        source = source.replace(before, after, 1)
    compile(source, TARGET, "exec")
    return source


def main():
    spec = find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("vLLM package not found")
    path = Path(next(iter(spec.submodule_search_locations))) / TARGET
    original = path.read_text()
    result = patch(original)
    if result == original:
        print(f"Already patched: {path}")
    else:
        path.write_text(result)
        print(f"Patched {path}: opt-in SM120 Triton HC for M > 32 outside BI and LoRA")


if __name__ == "__main__":
    try:
        main()
    except (OSError, SyntaxError, ValueError) as error:
        raise SystemExit(f"FI_HC_TRITON120 patch failed: {error}")
