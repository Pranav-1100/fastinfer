#!/usr/bin/env python3
"""Build a DFlash2 shortlist from held-out BF16 prompt and completion tokens.

Pin tokenizer control IDs first, then rank tokens from the held-out text.
Fill remaining slots in tokenizer merge order. Benchmark outputs are used
only to measure coverage after the shortlist has been built.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Sequence
import json
from pathlib import Path
import re

DEFAULT_K = 32768
DEFAULT_VOCAB_SIZE = 248320
REPO_ROOT = Path(__file__).resolve().parent.parent
# Qwen4-35B-A3B controls from tokenizer_config.json. EOS/pad are 248046/248044.
QWEN4_CONTROL_IDS = tuple(range(248044, 248077))

_RESERVED_TOKEN_RE = re.compile(
    r"^<\|(?:reserved_special_token_\d+|extra_id_\d+|unused\d+|placeholder\d*)\|>$",
    re.IGNORECASE,
)

# Frequently emitted Qwen4 chat/reasoning control tokens that lie near the top
# of the 248,320 vocabulary (e.g., <|im_start|>, <|im_end|>, <think>, </think>).
_PREFERRED_SPECIAL_STRINGS = (
    "<|im_end|>",
    "<|im_start|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
)


def parse_tokenizer_metadata(
    tokenizer_path: str | Path,
) -> tuple[int | None, list[int], set[int], list[int]]:
    """Read IDs, pinned controls, reserved IDs and merge order offline."""
    root = Path(tokenizer_path)
    if not root.exists():
        raise FileNotFoundError(f"Tokenizer path not found: {root}")

    base_dir = root.parent if root.is_file() else root
    tok_json = base_dir / "tokenizer.json"
    if root.is_file() and root.suffix == ".json" and root.name != "tokenizer_config.json":
        tok_json = root
    tok_model = base_dir / "tiktoken.model"
    if root.is_file() and root.suffix == ".model":
        tok_model = root
    cfg_json = base_dir / "tokenizer_config.json"

    vocab_size: int | None = None
    pinned: set[int] = set()
    reserved: set[int] = set()
    token_to_id: dict[str, int] = {}
    merge_order: list[int] = []

    def add_token(entry: dict, tid: int) -> None:
        nonlocal vocab_size
        vocab_size = max(vocab_size or 0, tid + 1)
        content = entry.get("content")
        if isinstance(content, str):
            token_to_id[content] = tid
            if _RESERVED_TOKEN_RE.match(content):
                reserved.add(tid)
        if tid >= 248000 or entry.get("special") or content in _PREFERRED_SPECIAL_STRINGS:
            pinned.add(tid)

    if tok_model.is_file() and (root == tok_model or not tok_json.is_file()):
        # Qwen4 tiktoken.model stores one base64 token and its merge rank per line.
        merge_order = sorted(
            int(line.split()[1]) for line in tok_model.read_text(encoding="ascii").splitlines()
        )
        vocab_size = max(merge_order) + 1
        if tok_model.name == "tiktoken.model" and vocab_size == QWEN4_CONTROL_IDS[0]:
            vocab_size = DEFAULT_VOCAB_SIZE
            pinned.update(QWEN4_CONTROL_IDS)
    elif tok_json.is_file():
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        model = data.get("model") or {}
        model_vocab = model.get("vocab")
        if isinstance(model_vocab, dict):
            token_to_id.update(model_vocab)
        if token_to_id:
            vocab_size = max(token_to_id.values()) + 1
        reserved.update(tid for token, tid in token_to_id.items() if _RESERVED_TOKEN_RE.match(token))
        merged = {}
        for merge in model.get("merges") or ():
            left, right = merge.split(" ") if isinstance(merge, str) else merge
            tid = token_to_id.get(left + right)
            if tid is not None:
                merged[tid] = None
        # Original alphabet first, then the tokenizer's ordered merge products.
        merge_order = sorted(set(token_to_id.values()) - merged.keys()) + list(merged)
        for entry in data.get("added_tokens") or ():
            add_token(entry, entry["id"])

    if cfg_json.is_file():
        cfg = json.loads(cfg_json.read_text(encoding="utf-8"))
        for tid, entry in (cfg.get("added_tokens_decoder") or {}).items():
            add_token(entry, int(tid))
        for key in ("eos_token", "bos_token", "pad_token"):
            token = cfg.get(key)
            if isinstance(token, dict):
                token = token.get("content")
            if token in token_to_id:
                pinned.add(token_to_id[token])

    for filename in ("config.json", "generation_config.json"):
        path = base_dir / filename
        if not path.is_file():
            continue
        cfg = json.loads(path.read_text(encoding="utf-8"))
        for config in (cfg, cfg.get("text_config") or {}):
            size = config.get("vocab_size")
            if isinstance(size, int) and size > 0:
                vocab_size = max(vocab_size or 0, size)
            for key in ("eos_token_id", "bos_token_id", "pad_token_id"):
                value = config.get(key)
                values = value if isinstance(value, list) else [value]
                pinned.update(tid for tid in values if isinstance(tid, int) and tid >= 0)

    pinned.update(token_to_id[token] for token in _PREFERRED_SPECIAL_STRINGS if token in token_to_id)
    reserved.difference_update(pinned)
    return vocab_size, sorted(pinned), reserved, merge_order


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc


def count_jsonl_frequencies(
    records: Iterable[dict], vocab_size: int,
) -> tuple[dict[int, float], Counter[int]]:
    """Rank held-out sampled tokens at weight 1, prompt tokens at weight 0.5."""
    scores: dict[int, float] = {}
    output_counts: Counter[int] = Counter()
    for rec in records:
        for tid in rec.get("token_ids") or ():
            if isinstance(tid, int) and 0 <= tid < vocab_size:
                scores[tid] = scores.get(tid, 0.0) + 1.0
                output_counts[tid] += 1
        for tid in rec.get("prompt_token_ids") or ():
            if isinstance(tid, int) and 0 <= tid < vocab_size:
                scores[tid] = scores.get(tid, 0.0) + 0.5
    return scores, output_counts


def load_id_list_file(path: str | Path, vocab_size: int) -> list[int]:
    """Read token IDs from a whitespace-separated text file (with '#' comments)
    or a JSON list / {"token_ids": [...]} file."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    stripped = text.lstrip()
    raw_ids: Iterable[object]
    if stripped.startswith(("[", "{")):
        obj = json.loads(text)
        if isinstance(obj, dict):
            raw_ids = obj.get("token_ids", ())
        elif isinstance(obj, list):
            raw_ids = obj
        else:
            raise ValueError(f"{file_path}: unsupported JSON root type")
    else:
        parsed: list[int] = []
        for line in text.splitlines():
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            for tok in line.split():
                parsed.append(int(tok))
        raw_ids = parsed

    out: list[int] = []
    seen: set[int] = set()
    for item in raw_ids:
        if not isinstance(item, int):
            raise ValueError(f"{file_path}: non-integer token ID {item!r}")
        if 0 <= item < vocab_size and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def build_shortlist(
    k: int,
    vocab_size: int,
    *,
    scores: dict[int, float] | None = None,
    pinned_ids: Sequence[int] = (),
    merge_ids: Sequence[int] = (),
    reserved_ids: set[int] | None = None,
) -> tuple[list[int], dict[str, int]]:
    """Build a deterministic K-token shortlist in priority order.

    Order of admission:
      1. pinned_ids (active special/control tokens from tokenizer)
      2. tokens with positive held-out frequency, descending by score
         (ties broken by ascending token ID)
      3. tokenizer merge order, excluding reserved IDs
      4. remaining IDs in ascending order, with reserved IDs last
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    if k <= 0 or k > vocab_size:
        raise ValueError(f"k must be in [1, {vocab_size}], got {k}")

    reserved = reserved_ids or set()
    chosen: list[int] = []
    seen: set[int] = set()
    stats = {"pinned": 0, "scored": 0, "merge_fill": 0, "lowest_id": 0, "reserved_fill": 0}

    def _add(tid: int, bucket: str) -> bool:
        if len(chosen) >= k:
            return False
        if 0 <= tid < vocab_size and tid not in seen:
            seen.add(tid)
            chosen.append(tid)
            stats[bucket] += 1
        return len(chosen) < k

    for tid in pinned_ids:
        _add(tid, "pinned")
    if any(tid not in seen for tid in pinned_ids):
        raise ValueError(f"k={k} and vocab_size={vocab_size} cannot fit all pinned control IDs")

    if scores and len(chosen) < k:
        ranked = sorted(
            ((score, tid) for tid, score in scores.items() if score > 0.0),
            key=lambda item: (-item[0], item[1]),
        )
        for _, tid in ranked:
            if not _add(tid, "scored"):
                break

    for tid in merge_ids:
        if tid in reserved:
            continue
        if not _add(tid, "merge_fill"):
            break

    if len(chosen) < k:
        for tid in range(vocab_size):
            if tid in seen or tid in reserved:
                continue
            if not _add(tid, "lowest_id"):
                break

    if len(chosen) < k:
        for tid in range(vocab_size):
            if tid in seen:
                continue
            if not _add(tid, "reserved_fill"):
                break

    assert len(chosen) == k
    return chosen, stats


def save_shortlist(
    out_path: str | Path,
    token_ids: Sequence[int],
    *,
    vocab_size: int,
    fmt: str = "txt",
    metadata: dict[str, object] | None = None,
) -> None:
    """Write shortlist to disk in txt (Basalt-compatible) or json format."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata or {})
    meta["vocab_size"] = vocab_size
    meta["k"] = len(token_ids)

    if fmt == "json":
        payload = {"metadata": meta, "token_ids": list(token_ids)}
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return

    lines = [
        f"# DFlash2 draft vocabulary shortlist (k={len(token_ids)}, vocab_size={vocab_size})",
        f"# metadata: {json.dumps(meta, sort_keys=True)}",
    ]
    for i in range(0, len(token_ids), 16):
        lines.append(" ".join(str(t) for t in token_ids[i : i + 16]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build an offline DFlash2 draft-vocabulary shortlist for FI_DFL_VOCAB."
    )
    parser.add_argument(
        "-k",
        "--size",
        type=int,
        default=DEFAULT_K,
        help=f"Number of base shortlist tokens (default: {DEFAULT_K}).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help=f"Target vocabulary size (default: from --tokenizer or {DEFAULT_VOCAB_SIZE}).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Local tokenizer directory, tokenizer.json, or Qwen4 tiktoken.model (read offline).",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        nargs="+",
        default=[REPO_ROOT / "vm/qual_ref_bf16.jsonl"],
        help="Training references to filter against the benchmark prompts.",
    )
    parser.add_argument(
        "--benchmark-prompts",
        type=Path,
        default=REPO_ROOT / "bench/prompts_smoke.jsonl",
    )
    parser.add_argument(
        "--benchmark-outputs",
        type=Path,
        default=REPO_ROOT / "bench/ref_nospec_g4.jsonl",
    )
    parser.add_argument(
        "--sort-ids",
        action="store_true",
        help="Sort saved IDs ascending instead of keeping priority order.",
    )
    parser.add_argument(
        "--format",
        choices=("txt", "json"),
        default="txt",
        help="Output format (default: txt, 16 IDs/line with '#' header comments).",
    )
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=Path("vm/draft_vocab_32768.txt"),
        help="Output path (default: vm/draft_vocab_32768.txt).",
    )
    args = parser.parse_args(argv)

    tok_vocab, pinned_ids, reserved_ids, merge_ids = (
        parse_tokenizer_metadata(args.tokenizer) if args.tokenizer else (None, [], set(), [])
    )
    vocab_size = args.vocab_size or tok_vocab or DEFAULT_VOCAB_SIZE
    if args.tokenizer is None and vocab_size == DEFAULT_VOCAB_SIZE:
        pinned_ids = QWEN4_CONTROL_IDS

    smoke = list(read_jsonl(args.benchmark_prompts))
    smoke_ids = {row["id"] for row in smoke}
    smoke_prompts = {row["prompt"] for row in smoke}
    benchmark = [row for row in read_jsonl(args.benchmark_outputs) if row["id"] in smoke_ids]
    if not smoke_ids or {row["id"] for row in benchmark if row.get("token_ids")} != smoke_ids:
        raise ValueError("Benchmark output tokens are required for every smoke prompt")
    smoke_prompt_tokens = {
        tuple(row["prompt_token_ids"]) for row in benchmark if row.get("prompt_token_ids")
    }
    held_out = []
    excluded = 0
    for path in args.jsonl:
        for row in read_jsonl(path):
            if (
                row.get("id") in smoke_ids
                or row.get("prompt") in smoke_prompts
                or tuple(row.get("prompt_token_ids") or ()) in smoke_prompt_tokens
            ):
                excluded += 1
                continue
            held_out.append(row)

    scores, held_out_counts = count_jsonl_frequencies(held_out, vocab_size)
    shortlist, stats = build_shortlist(
        args.size,
        vocab_size,
        scores=scores,
        pinned_ids=pinned_ids,
        merge_ids=merge_ids,
        reserved_ids=reserved_ids,
    )
    if args.sort_ids:
        shortlist.sort()

    shortlist_set = set(shortlist)
    benchmark_tokens = [tid for row in benchmark for tid in row["token_ids"]]
    covered = sum(tid in shortlist_set for tid in benchmark_tokens)
    coverage = covered / len(benchmark_tokens)
    metadata = {
        "sources": [path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT)
                    else str(path) for path in args.jsonl],
        "tokenizer": args.tokenizer.name if args.tokenizer else None,
        "sorted_ids": args.sort_ids,
        "counts": stats,
        "held_out_rows": len(held_out),
        "excluded_benchmark_rows": excluded,
        "held_out_output_tokens": held_out_counts.total(),
        "benchmark_output_tokens": len(benchmark_tokens),
        "benchmark_output_covered": covered,
        "benchmark_output_coverage": round(coverage, 6),
    }
    save_shortlist(
        args.out,
        shortlist,
        vocab_size=vocab_size,
        fmt=args.format,
        metadata=metadata,
    )
    print(
        f"Wrote {len(shortlist)}/{vocab_size} draft vocab IDs to {args.out} "
        f"from {len(held_out)} held-out rows (excluded {excluded} benchmark rows).\n"
        f"Out-of-sample benchmark output coverage: "
        f"{covered}/{len(benchmark_tokens)} ({coverage:.2%}); {stats}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
