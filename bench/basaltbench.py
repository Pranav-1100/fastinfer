#!/usr/bin/env python3
"""Run Basalt's pre-tokenized decode fixtures serially against vLLM."""
import argparse
import json
import math
from pathlib import Path
import statistics
import time
import urllib.error
import urllib.request

from fastbench import GREEDY, SPEC, scrape

SEEDS = (0, 1, 2)


def spec_delta(before, after):
    if not before or not after or any(key not in before or key not in after for key in SPEC):
        return None
    steps, proposed, accepted = (after[key] - before[key] for key in SPEC)
    if not (0 < steps <= proposed < math.inf and 0 <= accepted <= proposed):
        return None
    return dict(spec_steps=steps, draft_tokens=proposed, accepted_tokens=accepted,
                accepted_tokens_per_step=accepted / steps, accept_len=1 + accepted / steps)


def run_one(base, model, fixture, seed, pass_number):
    prompt_ids = fixture["prompt_token_ids"]
    payload = dict(GREEDY, model=model, prompt=prompt_ids, seed=seed, stream=True,
                   stream_options={"include_usage": True}, return_token_ids=True, add_special_tokens=False)
    payload.update({key: fixture[key] for key in ("max_tokens", "temperature", "top_p", "top_k")})
    request = urllib.request.Request(f"{base}/v1/completions", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
    before = scrape(base)
    ids, chunks, text = [], [], []
    prompt, usage, finish, stop = None, {}, None, None
    done, error = False, None
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=180) as response:
            for raw in response:
                received = time.perf_counter()
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error") or event.get("object") == "error":
                    raise ValueError(f"stream error: {json.dumps(event)[:300]}")
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    if len(event["choices"]) != 1 or choice["index"] != 0:
                        raise ValueError("expected one completion choice")
                    echoed = choice.get("prompt_token_ids")
                    if echoed is not None:
                        if echoed != prompt_ids:
                            raise ValueError("server returned different prompt token IDs")
                        prompt = echoed
                    tokens = choice.get("token_ids") or []
                    if tokens:
                        ids.extend(tokens)
                        chunks.append({"time_s": received - start, "tokens": len(tokens)})
                    text.append(choice.get("text") or "")
                    if choice.get("finish_reason") is not None:
                        finish, stop = choice["finish_reason"], choice.get("stop_reason")
        if not done or finish not in ("stop", "length"):
            raise ValueError("stream missing completion finish or [DONE]")
        if prompt is None or usage.get("prompt_tokens") != len(prompt_ids):
            raise ValueError("missing prompt token IDs or prompt usage mismatch")
        if (not ids or len(ids) != usage.get("completion_tokens") or len(ids) > fixture["max_tokens"]
                or (finish == "length" and len(ids) != fixture["max_tokens"])):
            raise ValueError("incomplete token stream or completion usage mismatch")
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}: {exc.read(300)!r}"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    e2e = time.perf_counter() - start
    time.sleep(0.3)  # Allow the last step's speculative counters to reach /metrics.
    spec = spec_delta(before, scrape(base))
    ttft = chunks[0]["time_s"] if chunks else None
    decode = chunks[-1]["time_s"] - ttft if chunks else None
    wall_decode = e2e - ttft if ttft is not None else None
    return dict(id=fixture["id"], seed=seed, pass_number=pass_number, error=error,
                prompt_token_ids=prompt, token_ids=ids, text="".join(text), chunks=chunks,
                finish_reason=finish, stop_reason=stop, completion_tokens=len(ids),
                ttft_s=ttft, e2e_s=e2e, decode_s=decode, e2e_minus_ttft_s=wall_decode,
                decode_tok_s=len(ids) / decode if decode and not error else None,
                e2e_minus_ttft_tok_s=len(ids) / wall_decode if wall_decode and not error else None,
                spec=spec)


def summarize(rows, fixture_count=3):
    second = [row for row in rows if row["pass_number"] == 2]
    primary = [row for row in second if row["seed"] == SEEDS[0]]
    metrics = ("completion_tokens", "ttft_s", "e2e_s", "decode_s", "e2e_minus_ttft_s",
               "decode_tok_s", "e2e_minus_ttft_tok_s", "spec", "finish_reason")
    fixtures = {row["id"]: {key: row[key] for key in metrics} for row in primary}
    seed_spread = {}
    for name in ("conv", "prose"):
        samples = {str(row["seed"]): row["decode_tok_s"] for row in second if row["id"] == name}
        values = list(samples.values())
        spread = dict(mean=None, stdev=None, minimum=None, maximum=None)
        if len(values) == len(SEEDS) and all(rate is not None for rate in values):
            spread = dict(mean=statistics.mean(values), stdev=statistics.stdev(values),
                          minimum=min(values), maximum=max(values))
        seed_spread[name] = dict(by_seed=samples, **spread)
    measured = len(primary) == fixture_count and all(row["decode_tok_s"] is not None for row in primary)
    tokens = sum(row["completion_tokens"] for row in primary)
    decode = sum(row["decode_s"] for row in primary) if measured else None
    wall_decode = sum(row["e2e_minus_ttft_s"] for row in primary) if measured else None
    mixed = dict(completion_tokens=tokens, decode_s=decode, e2e_minus_ttft_s=wall_decode,
                 decode_tok_s=tokens / decode if decode else None,
                 e2e_minus_ttft_tok_s=tokens / wall_decode if wall_decode else None)
    return dict(primary_seed=SEEDS[0], reported_pass=2, fixtures=fixtures, mixed=mixed, seed_spread=seed_spread,
                n_requests=len(rows), n_errors=sum(bool(row["error"]) for row in rows),
                valid=measured and all(not row["error"] and row["decode_tok_s"] is not None for row in second)
                and not any(row["error"] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--fixture", type=Path, default=Path(__file__).with_name("fixtures") / "basalt_bench.json")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--tag", default="basalt")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--seed-zero", action="store_true")
    selection.add_argument("--struct-only", action="store_true")
    selection.add_argument("--sampled-only", action="store_true")
    args = parser.parse_args()

    fixtures = json.loads(args.fixture.read_text())
    if [row["id"] for row in fixtures] != ["conv", "struct", "prose"]:
        parser.error("fixture must contain conv, struct, prose in that order")
    if args.struct_only:
        fixtures = [row for row in fixtures if row["id"] == "struct"]
    if args.sampled_only:
        fixtures = [row for row in fixtures if row["id"] in ("conv", "prose")]
    seeds = SEEDS[:1] if args.seed_zero or args.struct_only else SEEDS
    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    with (args.out / f"{args.tag}.basalt.jsonl").open("w") as stream:
        for seed in seeds:
            for pass_number in (1, 2):
                for fixture in fixtures:
                    if seed != SEEDS[0] and fixture["temperature"] == 0:
                        continue
                    row = run_one(args.url.rstrip("/"), args.model, fixture, seed, pass_number)
                    rows.append(row)
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    if row["error"]:
                        print(f"{row['id']} seed={seed} pass={pass_number} error={row['error']}", flush=True)
    result = summarize(rows, len(fixtures))
    output = json.dumps(result, sort_keys=True)
    (args.out / f"{args.tag}.basalt_summary.json").write_text(output + "\n")
    print(output, flush=True)
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
