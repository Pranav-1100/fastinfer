#!/usr/bin/env python3
"""Install FI_EXPERT_DUMP=<path> for target routing on single-GPU C=1 runs.

FIEXPRT1 stores a little-endian header (magic, layer count, top-k, expert
count, maximum round width). Each record contains its width, IDs in
[row, layer, top-k slot] order, and one uint16 union size per layer.
IDs use uint8 for up to 256 experts and little-endian uint16 otherwise.
"""

import argparse
import fcntl
import importlib.util
import os
from pathlib import Path
import stat
import struct
import tempfile

RELATIVE = "v1/worker/gpu/model_runner.py"
MARKER = "# fastinfer: FI_EXPERT_DUMP (32f238dfd)"
MAGIC = b"FIEXPRT1"
HEADER = struct.Struct("<8sHHIH")
WIDTH = struct.Struct("<H")

DUMP = f'''
{MARKER}
def _fi_expert_dump_round(ids, num_experts):
    # Run on the writer thread, after the round's D2H event.
    if ids.min() < 0 or ids.max() >= num_experts:
        raise ValueError("FI_EXPERT_DUMP: missing or out-of-range expert IDs")
    rows, layers, top_k = ids.shape
    sorted_ids = np.sort(ids.transpose(1, 0, 2).reshape(layers, rows * top_k))
    union = 1 + np.count_nonzero(sorted_ids[:, 1:] != sorted_ids[:, :-1], axis=1)
    id_dtype = "u1" if num_experts <= 256 else "<u2"
    return (
        struct.pack({WIDTH.format!r}, rows)
        + ids.astype(id_dtype).tobytes()
        + union.astype("<u2").tobytes()
    )


class _FiExpertDump:
    def __init__(self, runner, path):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
            RoutedExpertsCapturer,
            bind_routed_experts_capturer,
        )

        config = runner.vllm_config
        parallel = config.parallel_config
        if (
            not current_platform.is_cuda()
            or parallel.world_size_across_dp != 1
            or parallel.use_ubatching
            or parallel.enable_eplb
            or runner.max_num_reqs != 1
            or config.aux_output_config.enable_return_routed_experts
        ):
            raise ValueError(
                "FI_EXPERT_DUMP requires CUDA, --max-num-seqs 1, one rank, and "
                "no EPLB, ubatching or --enable-return-routed-experts"
            )

        self.capture = RoutedExpertsCapturer(runner.max_num_tokens, config)
        num_layers, top_k = self.capture.shape_per_token
        self.num_experts = config.model_config.get_num_experts()
        self.max_rows = runner.num_speculative_steps + 1
        if not (1 <= self.num_experts <= 65536 and self.max_rows * top_k <= 65535):
            raise ValueError("FI_EXPERT_DUMP: unsupported expert or row count")
        self.capture.device_buffer.fill_(-1)
        bind_routed_experts_capturer(runner.model, self.capture)

        # A single ordered D2H per round, with bounded pinned storage. The copy
        # is enqueued on the forward stream before the capture buffer can be
        # overwritten. The writer waits on the event, outside the runner thread.
        self.slots = [
            torch.empty(
                (self.max_rows, num_layers, top_k), dtype=torch.int32, pin_memory=True
            )
            for _ in range(16)
        ]
        self.events = [torch.cuda.Event() for _ in self.slots]
        self.next_slot = 0
        self.pending = deque()
        self.file = open(path, "wb", buffering=0)
        try:
            self.file.write(struct.pack(
                {HEADER.format!r}, {MAGIC!r}, num_layers, top_k, self.num_experts, self.max_rows
            ))
            self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fi-experts")
        except BaseException:
            self.file.close()
            raise
        logger.info("FI_EXPERT_DUMP writing target routes to %s", path)

    def submit(self, rows):
        if not 1 <= rows <= self.max_rows:
            raise ValueError(f"FI_EXPERT_DUMP: unexpected decode width {{rows}}")
        if len(self.pending) == len(self.slots):
            self.pending.popleft().result()
        index = self.next_slot
        self.next_slot = (index + 1) % len(self.slots)
        slot = self.slots[index][:rows]
        slot.copy_(self.capture.device_buffer[:rows], non_blocking=True)
        event = self.events[index]
        event.record()
        self.pending.append(self.writer.submit(self.write, slot, event))

    def write(self, slot, event):
        event.synchronize()
        payload = _fi_expert_dump_round(slot.numpy(), self.num_experts)
        if self.file.write(payload) != len(payload):
            raise OSError("FI_EXPERT_DUMP: incomplete write")

    def close(self):
        self.writer.shutdown(wait=True)
        try:
            for pending in self.pending:
                pending.result()
        finally:
            self.file.close()


'''

EDITS = (
    (
        "from typing import Any, NamedTuple\n",
        "import os as _fi_expert_os\nimport struct\nfrom typing import Any, NamedTuple\n",
    ),
    (
        "from vllm.v1.worker.workspace import lock_workspace, use_workspace_lane\n",
        "from vllm.v1.worker.workspace import lock_workspace, use_workspace_lane\n"
        + DUMP.rstrip() + "\n",
    ),
    (
        "        self.aux_output_connector: AuxOutputWorkerConnector | None = None\n",
        "        self.aux_output_connector: AuxOutputWorkerConnector | None = None\n"
        "        self._fi_expert_dump: _FiExpertDump | None = None\n",
    ),
    (
        "        time_after_load = time.perf_counter()\n",
        '        if path := _fi_expert_os.environ.get("FI_EXPERT_DUMP"):\n'
        "            self._fi_expert_dump = _FiExpertDump(self, path)\n"
        "        time_after_load = time.perf_counter()\n",
    ),
    (
        "        self.kv_connector.finish_forward()\n",
        "        if (\n"
        "            self._fi_expert_dump is not None\n"
        "            and not dummy_run and not is_profile\n"
        "            and input_batch.num_reqs == 1 and not input_batch.has_prefill\n"
        "        ):\n"
        "            self._fi_expert_dump.submit(input_batch.num_tokens)\n\n"
        "        self.kv_connector.finish_forward()\n",
    ),
    (
        "        set_offloader(None)\n"
        "        self.cudagraph_manager = None\n",
        "        if self._fi_expert_dump is not None:\n"
        "            self._fi_expert_dump.close()\n"
        "            self._fi_expert_dump = None\n"
        "        set_offloader(None)\n"
        "        self.cudagraph_manager = None\n",
    ),
)


def patch_source(source):
    marked = MARKER in source.splitlines()
    for old, new in EDITS:
        anchor = new if marked else old
        if marked and "# fastinfer: run31 profile metadata" in source and old.strip() in (
            "time_after_load = time.perf_counter()", "self.kv_connector.finish_forward()",
        ):
            anchor = new.removesuffix(old)
        if source.count(anchor) != 1:
            raise ValueError(f"{RELATIVE}: expected one anchor for {old.strip()!r}")
    if marked:
        return source
    for old, new in EDITS:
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
    print(f"Installed FI_EXPERT_DUMP in {path}")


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
