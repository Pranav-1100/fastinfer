#!/usr/bin/env python3
"""Summarize layer-wise expert unions from one or more FI_EXPERT_DUMP files."""

import argparse
from collections import defaultdict
from itertools import count as round_numbers
from pathlib import Path

import numpy as np

from patch_vllm_expert_dump import HEADER, MAGIC, WIDTH


def read_rounds(path):
    with path.open("rb") as dump:
        header = dump.read(HEADER.size)
        if len(header) != HEADER.size:
            raise ValueError(f"{path}: truncated header")
        magic, layers, top_k, experts, max_rows = HEADER.unpack(header)
        if (
            magic != MAGIC or not (layers and top_k and max_rows)
            or not top_k <= experts <= 65536 or max_rows * top_k > 65535
        ):
            raise ValueError(f"{path}: invalid FIEXPRT1 header")
        id_dtype = np.dtype("u1" if experts <= 256 else "<u2")
        for round_index in round_numbers(1):
            width = dump.read(WIDTH.size)
            if not width:
                break
            if len(width) != WIDTH.size:
                raise ValueError(f"{path}: truncated width at round {round_index}")
            rows, = WIDTH.unpack(width)
            if not 1 <= rows <= max_rows:
                raise ValueError(f"{path}: invalid width {rows} at round {round_index}")
            id_bytes = rows * layers * top_k * id_dtype.itemsize
            payload = dump.read(id_bytes + layers * 2)
            if len(payload) != id_bytes + layers * 2:
                raise ValueError(f"{path}: truncated payload at round {round_index}")
            ids = np.frombuffer(payload, id_dtype, rows * layers * top_k)
            if ids.max() >= experts:
                raise ValueError(f"{path}: invalid expert ID at round {round_index}")
            union = np.frombuffer(payload, "<u2", layers, offset=id_bytes)
            yield ids.reshape(rows, layers, top_k), union


def summarize(paths):
    # Keep only the union sizes and running row contributions.
    unions = defaultdict(list)
    new_ids = {}
    layout = None
    for path in paths:
        for ids, union in read_rounds(path):
            rows, layers, top_k = ids.shape
            if layout is None:
                layout = (layers, top_k)
            elif layout != (layers, top_k):
                raise ValueError(f"{path}: layer count or top-k differs across dumps")
            for layer in range(layers):
                seen = set()
                gains = []
                for row in ids[:, layer, :]:
                    before = len(seen)
                    seen.update(row.tolist())
                    gains.append(len(seen) - before)
                if len(seen) != union[layer]:
                    raise ValueError(f"{path}: stored union disagrees with IDs for layer {layer}")
                key = layer, rows
                unions[key].append(len(seen))
                if key not in new_ids:
                    new_ids[key] = np.zeros(rows, dtype=np.int64)
                new_ids[key] += gains

    if not unions:
        raise ValueError("no decode rounds recorded")
    for (layer, rows), sizes in sorted(unions.items()):
        p50, p90 = np.percentile(sizes, (50, 90))
        count = len(sizes)
        yield (
            layer, rows, count, min(sizes), float(np.mean(sizes)), p50, p90,
            max(sizes), new_ids[layer, rows] / count,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dumps", nargs="+", type=Path)
    args = parser.parse_args()
    try:
        stats = list(summarize(args.dumps))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print("layer\trows\trounds\tmin\tmean\tp50\tp90\tmax\tmean_new_experts_per_row")
    for layer, rows, count, low, mean, p50, p90, high, gains in stats:
        new_per_row = ",".join(f"{gain:.2f}" for gain in gains)
        print(f"{layer}\t{rows}\t{count}\t{low}\t{mean:.2f}\t{p50:.2f}\t{p90:.2f}\t{high}\t{new_per_row}")


if __name__ == "__main__":
    main()
