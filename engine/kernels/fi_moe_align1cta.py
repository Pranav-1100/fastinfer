# SPDX-License-Identifier: Apache-2.0
"""Single-CTA histogram, padded prefix scan and stable scatter for E=256.

The launch structure follows SGLang 762f164. Stable ranks replace scatter
atomics so the result has a defined order even when experts repeat.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _max_index(a, b):
    return tl.maximum(a, b)


@triton.jit(do_not_specialize=["n", "sorted_capacity", "expert_capacity"])
def _align(
    routes,
    sorted_ids,
    expert_ids,
    post_pad,
    n,
    sorted_capacity,
    expert_capacity,
    BLOCK_SIZE: tl.constexpr,
):
    # Pack the original flattened index into the low nine bits to sort ties.
    lane = tl.arange(0, 512)
    route = tl.load(routes + lane, lane < n, other=-1).to(tl.int32)
    route = tl.where((route >= 0) & (route < 256), route, 256)
    # Mask bucket 256 (padding lanes and invalid IDs): out-of-range values are
    # not defined for tl.histogram (the NVIDIA lowering ballots only the low
    # log2(256) bits, so an unmasked 256 lands in expert 0's bin).
    count = tl.histogram(route, 256, mask=route < 256)
    blocks = tl.cdiv(count, BLOCK_SIZE)
    end = tl.cumsum(blocks)
    first = end - blocks
    total = tl.sum(blocks, 0)
    tl.store(post_pad, total * BLOCK_SIZE)

    for start in range(0, sorted_capacity, 512):
        dst = start + lane
        tl.store(sorted_ids + dst, n, dst < sorted_capacity)
    for start in range(total, expert_capacity, 512):
        dst = start + lane
        tl.store(expert_ids + dst, -1, dst < expert_capacity)
    expert = tl.arange(0, 256)
    for block in range(tl.max(blocks, 0)):
        tl.store(expert_ids + first + block, expert, block < blocks)

    packed = tl.sort(route * 512 + lane, descending=False)
    bucket = packed // 512
    previous = tl.gather(bucket, tl.maximum(lane - 1, 0), axis=0)
    starts = tl.where((lane == 0) | (previous != bucket), lane, 0)
    rank = lane - tl.associative_scan(starts, 0, _max_index)
    # Gather in two 256-element vectors to match the expert prefix scan layout.
    lo, hi = tl.split(tl.reshape(bucket, (256, 2)))
    offsets = tl.interleave(
        tl.gather(first, tl.minimum(lo, 255), axis=0),
        tl.gather(first, tl.minimum(hi, 255), axis=0),
    )
    tl.debug_barrier()
    tl.store(sorted_ids + offsets * BLOCK_SIZE + rank, packed % 512, bucket < 256)


def align(topk_ids, block_size, sorted_ids, expert_ids, post_pad):
    """Write stock-shaped buffers. Duplicate buckets use ascending route order."""
    n = topk_ids.numel()
    if (
        not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or not 1 <= n <= 512
        or not 1 <= block_size <= 64
    ):
        raise ValueError(
            "single-CTA alignment requires contiguous CUDA routes, 1–512 IDs"
        )
    with torch.cuda.device(topk_ids.device):
        _align[(1,)](
            topk_ids,
            sorted_ids,
            expert_ids,
            post_pad,
            n,
            sorted_ids.numel(),
            expert_ids.numel(),
            BLOCK_SIZE=block_size,
            num_warps=8,
        )
