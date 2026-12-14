"""Measure streaming chat throughput at fixed concurrency after warmup."""

from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import random
import statistics
import threading
import time
import urllib.request


# Keep the pinned sampling parameters in sync with fastbench.GREEDY.
GREEDY = {
    "temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
    "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0,
}


# Stage 3 H2H concurrency prompts, verbatim from Perence's stage-3 H2H suite (MIT licence), so both engines run the same prompts.
H2H_PROMPTS = (
    "Explain how B-trees keep database lookups fast even on large disks.",
    "Compare TCP congestion control algorithms CUBIC and BBR in practical deployments.",
    "Explain why virtual memory paging prevents external fragmentation.",
    "Describe how modern GPUs hide memory latency with warp scheduling.",
    "Explain the difference between optimistic and pessimistic concurrency control.",
    "How does Raft achieve consensus when network partitions occur?",
    "Describe how write-ahead logging ensures crash recovery in storage engines.",
    "Explain how CPU branch predictors work and why mispredictions hurt.",
)
SATURATION_SEEDS = (
    7632647173703958409, 7968175640111700217, 912910298659544128, 9060622443728853932,
    4939353812939007330, 3141592653589793238, 2718281828459045235, 1618033988749894848,
)
NINFER_SAMPLING = {"top_p": 0.95, "top_k": 20, "presence_penalty": 1.0}


def request_body(model, item, max_tokens, *, perence=False, temperature=0.0, mode="mixed"):
    messages = item["messages"] if "messages" in item else [{"role": "user", "content": item["prompt"]}]
    payload = {
        "model": model, "messages": messages,
        "max_tokens": item.get("max_tokens", max_tokens), "seed": item.get("seed", 0), "stream": True,
        "stream_options": {"include_usage": True}, "return_token_ids": True,
        **GREEDY, "ignore_eos": False,
        "chat_template_kwargs": {**(item.get("chat_template_kwargs") or {}), "reasoning_effort": "off"},
    }
    if perence:
        payload["top_k"] = 0
        payload.pop("return_token_ids")
    if mode == "h2h-conc":
        payload.pop("return_token_ids", None)
    if mode != "mixed":
        payload["top_k"] = 0
        payload["reasoning_effort"] = "none"
        payload["chat_template_kwargs"]["enable_thinking"] = False
    if mode == "wave" and temperature > 0:
        payload.update(NINFER_SAMPLING)
    payload["temperature"] = temperature
    return json.dumps(payload).encode()


def run_one(url, worker, prompt, deadline, hard_stop=float("inf"), *, perence=False, mode="mixed"):
    """hard_stop: stop reading this stream (row marked cut, not an error) once past it; tokens already streamed count."""
    prompt_id, body = prompt
    start = time.perf_counter()
    if start >= deadline:
        return None
    row = {"worker": worker, "id": prompt_id, "start": start, "ttft": None,
           "completion_tokens": None, "token_ids": [], "prompt_token_ids": None,
           "decode_tps": None, "error": None, "chunk_t": [], "chunk_n": [], "cut": False}
    first = last = None
    text_parts = []
    reasoning = False
    finish = None
    first_count = 1
    done = False
    try:
        request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            for raw in response:
                if time.perf_counter() > hard_stop:
                    row["cut"] = True
                    break
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("error") or event.get("object") == "error":
                    raise ValueError(f"stream error: {data[:300]}")
                if row["prompt_token_ids"] is None and event.get("prompt_token_ids"):
                    row["prompt_token_ids"] = event["prompt_token_ids"]
                if event.get("usage"):
                    count = event["usage"].get("completion_tokens")
                    if type(count) is not int or count < 0:
                        raise ValueError("invalid usage.completion_tokens")
                    row["completion_tokens"] = count
                    if perence:
                        row["decode_tps"] = event["usage"].get("decode_tps")
                choices = event.get("choices", [])
                if len(choices) > 1:
                    raise ValueError("more than one choice")
                for choice in choices:
                    ids = choice.get("token_ids") or []
                    delta = choice.get("delta") or {}
                    content = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or delta.get("reasoning")
                    if mode != "mixed":
                        reasoning |= bool(thought)
                        text_parts.append(content)
                    if ids or content or thought:
                        last = time.perf_counter()
                        row["chunk_t"].append(last)
                        row["chunk_n"].append((len(ids) or None) if perence or mode == "wave" else (len(ids) or 1))
                        if first is None:
                            first = last
                            first_count = len(ids) or 1
                        row["token_ids"].extend(ids)
                    finish = choice.get("finish_reason") or finish
        if not row["cut"]:
            if not done:
                raise ValueError("stream ended without [DONE]")
            if finish is None:
                raise ValueError("missing finish_reason")
            if row["completion_tokens"] is None:
                raise ValueError("missing usage.completion_tokens")
        if mode != "mixed":
            text = "".join(text_parts)
            if reasoning or "<think>" in text or "</think>" in text:
                raise ValueError("thinking leaked")
        if (not row["cut"] and mode == "mixed" and
                row["token_ids"] and len(row["token_ids"]) != row["completion_tokens"]):
            raise ValueError("token_ids != usage.completion_tokens")
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    row["end"] = time.perf_counter()
    if mode == "wave":
        row["text"] = "".join(text_parts)
        row["finish"] = finish
        row["jsonl"] = validate_jsonl(row["text"], finish)
    if first is not None:
        row["ttft"] = first - start
        count = row["completion_tokens"]
        if not perence and count is not None and last > first and count > first_count:
            row["decode_tps"] = (count - first_count) / (last - first)
    return row


def percentile(values, fraction):
    values = sorted(value for value in values if value is not None)
    if not values:
        return None
    rank = fraction * (len(values) - 1)
    low = int(rank)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (rank - low)


def summarize(rows, concurrency, duration, t0, *, perence=False):
    deadline = t0 + duration
    finished = [row for row in rows if t0 <= row["end"] <= deadline]
    done = [row for row in finished if row["error"] is None]
    in_flight = [row for row in rows if row["end"] > deadline]
    decode = [row["decode_tps"] for row in done]
    ttft = [row["ttft"] for row in done]
    return {
        "concurrency": concurrency, "duration": duration, "t0": t0,
        "n_done": len(done), "n_err": len(finished) - len(done),
        # tokens streamed inside [t0, deadline], from every request (finished or still in flight): no straddle bias
        "aggregate_output_tok_s": None if perence else sum(
            n for row in rows if row["error"] is None
            for t, n in zip(row["chunk_t"], row["chunk_n"]) if t0 <= t <= deadline
        ) / duration,
        "aggregate_finished_tok_s": sum(row["completion_tokens"] for row in done) / duration,
        "n_in_flight": len(in_flight),
        "in_flight_output_tokens": None if perence else sum(
            row["completion_tokens"] if row["completion_tokens"] is not None else len(row["token_ids"])
            for row in in_flight
        ),
        "median_decode_tps": percentile(decode, 0.5), "p10_decode_tps": percentile(decode, 0.1),
        "median_ttft_s": percentile(ttft, 0.5), "p90_ttft_s": percentile(ttft, 0.9),
        "per_request_decode_tok_s_median": percentile(decode, 0.5), "per_request_decode_tok_s_p10": percentile(decode, 0.1),
        "ttft_median": percentile(ttft, 0.5), "ttft_p90": percentile(ttft, 0.9),
    }


def validate_jsonl(text, finish):
    """An unterminated, partial last record is expected at the token cap."""
    lines = text.splitlines()
    valid = invalid = 0
    truncated = False
    for i, line in enumerate(lines):
        try:
            record = json.loads(line, parse_constant=reject_json_constant)
            if not isinstance(record, dict):
                raise ValueError("expected an object")
        except json.JSONDecodeError as error:
            if (i == len(lines) - 1 and finish == "length" and not text.endswith(("\n", "\r"))
                    and line.lstrip().startswith("{") and not line.rstrip().endswith("}")
                    and (error.pos >= len(line.rstrip()) or error.msg.startswith("Unterminated string")
                         or any(value.startswith(line[error.pos:]) for value in ("true", "false", "null")))):
                truncated = True
            else:
                invalid += 1
        except ValueError:
            invalid += 1
        else:
            valid += 1
    return {"valid_lines": valid, "invalid_lines": invalid, "truncated_tail": truncated}


def reject_json_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def wave_seeds(count):
    seeds = list(SATURATION_SEEDS[:count])
    generator = random.Random(SATURATION_SEEDS[0])
    while len(seeds) < count:
        seed = generator.getrandbits(63)
        if seed not in seeds:
            seeds.append(seed)
    return seeds


def steady_wave(rows, start, concurrency):
    """Use full one-second client-observed intervals inside the shared decode span."""
    steady = {"intervals": 0, "seconds": 0, "committed_decode_tokens": 0, "decode_tokens_per_second": None}
    if len(rows) != concurrency or any(row["error"] or len(row["chunk_t"]) < 2 for row in rows):
        return steady, "incomplete streams or insufficient decode chunks"
    if any(None in row["chunk_n"] or sum(row["chunk_n"]) != row["completion_tokens"] for row in rows):
        return steady, "token counts per SSE chunk unavailable or incomplete"

    # Exclude every first chunk (prefill output) and any window overlapping the earliest final chunk.
    lower = max(row["chunk_t"][0] for row in rows)
    upper = min(row["chunk_t"][-1] for row in rows)
    per_window = {}
    for row in rows:
        observed = {}
        for time_s, tokens in zip(row["chunk_t"][1:], row["chunk_n"][1:]):
            if tokens is not None:
                index = int(time_s - start)
                observed[index] = observed.get(index, 0) + tokens
        for index, tokens in observed.items():
            if start + index >= lower and start + index + 1 <= upper:
                nrows, total = per_window.get(index, (0, 0))
                per_window[index] = (nrows + 1, total + tokens)
    eligible = [tokens for nrows, tokens in per_window.values() if nrows == concurrency]
    if eligible:
        steady.update(intervals=len(eligible), seconds=len(eligible), committed_decode_tokens=sum(eligible),
                      decode_tokens_per_second=statistics.mean(eligible))
    return steady, None if eligible else "no full second had observed decode from every request"


def fixed_batches(args, ladder):
    wave = args.mode == "wave"
    url = args.url.rstrip("/") + "/v1/chat/completions"
    messages = json.loads(Path(args.fixture).read_text(encoding="utf-8")) if wave else None
    if wave and (not isinstance(messages, list) or not messages or any(
        not isinstance(m, dict) or not isinstance(m.get("role"), str) or not isinstance(m.get("content"), str)
        for m in messages
    )):
        raise ValueError("fixture must be a nonempty array of chat messages")

    results = {}
    errors = 0
    with (Path(args.out) / f"{args.tag}.conc.jsonl").open("w", encoding="utf-8") as output:
        for concurrency in ladder:
            batches = []
            seeds = wave_seeds(concurrency) if wave else None
            for rep in range(1 if wave else 3):
                if wave:
                    items = [{"id": f"wave-{i}", "messages": messages, "seed": seed}
                             for i, seed in enumerate(seeds)]
                else:
                    items = [{"id": f"lad-c{concurrency}-r{rep}-i{i}", "seed": 2000 + rep * 100 + i,
                              "prompt": f"[lad-c{concurrency}-r{rep}-i{i}] {H2H_PROMPTS[i % len(H2H_PROMPTS)]}"}
                             for i in range(concurrency)]
                bodies = [(item["id"], request_body(args.model, item, args.max_tokens if wave else 128,
                          perence=args.perence, temperature=args.temperature, mode=args.mode)) for item in items]

                # Stage 3 includes submission overhead. For fixed waves synchronize request release.
                start = time.perf_counter()

                def start_wave():
                    nonlocal start
                    start = time.perf_counter()

                ready = threading.Barrier(concurrency, action=start_wave) if wave else None

                def request(index, body):
                    if ready is not None:
                        ready.wait()
                    return run_one(url, index, body, float("inf"), perence=args.perence, mode=args.mode)

                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    rows = list(pool.map(request, range(concurrency), bodies))
                wall = time.perf_counter() - start
                good = [row for row in rows if not row["error"]]
                tokens = sum(row["completion_tokens"] for row in good)
                batch = {"wall_s": wall, "completion_tokens": tokens, "aggregate_tok_s": tokens / wall,
                         "n_err": len(rows) - len(good)}
                errors += batch["n_err"]
                if wave:
                    batch["steady"], batch["steady_unavailable_reason"] = steady_wave(rows, start, concurrency)
                    batch["whole_wave_tok_s"] = batch["aggregate_tok_s"]
                    batch["jsonl"] = {key: sum(row["jsonl"][key] for row in rows)
                                      for key in ("valid_lines", "invalid_lines", "truncated_tail")}
                    batch["jsonl_valid_requests"] = sum(
                        row["jsonl"]["valid_lines"] > 0 and row["jsonl"]["invalid_lines"] == 0 for row in good)
                batches.append(batch)
                for row, item in zip(rows, items):
                    output.write(json.dumps(dict(row, concurrency=concurrency, repeat=rep, seed=item["seed"])) + "\n")
            results[str(concurrency)] = batches[0] if wave else {
                "median_aggregate_tok_s": statistics.median(b["aggregate_tok_s"] for b in batches if not b["n_err"])
                if any(not b["n_err"] for b in batches) else None,
                "batches": batches,
            }
    summary = {"mode": args.mode, "temperature": args.temperature, "points": results, "n_err": errors}
    if wave:
        summary["steady_timing_source"] = "SSE token IDs in shared decode windows (client clock)"
        summary["sampling"] = {"temperature": args.temperature, **(NINFER_SAMPLING if args.temperature > 0 else {})}
    (Path(args.out) / f"{args.tag}.conc_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("SUMMARY " + json.dumps(summary))
    return 2 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="server base URL")
    parser.add_argument("--model", default="qwen4")
    parser.add_argument("--mode", choices=("mixed", "h2h-conc", "wave"), default="mixed")
    parser.add_argument("--prompts")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--tag")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--conc", help="comma-separated concurrency points for h2h-conc and wave")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--duration", type=float, default=120)
    parser.add_argument("--max-tokens", type=int, help="fallback for prompts without max_tokens")
    parser.add_argument("--warmup", type=int, default=1, help="requests per worker before measurement")
    parser.add_argument("--warmup-tokens", type=int, default=16, help="max_tokens of warmup requests (keeps warmup short at high C)")
    parser.add_argument("--grace", type=float, default=10.0, help="seconds after the window before open streams are cut")
    parser.add_argument("--metrics-url", default=None, help="vLLM /metrics URL, sampled every 3 s inside the window only")
    parser.add_argument("--perence", action="store_true", help="use Perence's final SSE usage for completed requests")
    args = parser.parse_args()
    if args.temperature is None:
        args.temperature = 0.2 if args.mode == "h2h-conc" else 0.0
    if not 0 <= args.temperature < float("inf"):
        parser.error("temperature must be finite and nonnegative")
    args.tag = args.tag or args.mode
    if args.max_tokens is None:
        args.max_tokens = 8192 if args.mode == "wave" else 256
    if args.max_tokens < 1:
        parser.error("max-tokens must be positive")
    if args.mode != "mixed":
        if not args.conc or (args.mode == "wave" and not args.fixture):
            parser.error("--conc is required for fixed batches, and --fixture is required for wave")
        try:
            ladder = [int(value) for value in args.conc.split(",")]
            if not all(c > 0 for c in ladder) or len(ladder) != len(set(ladder)):
                raise ValueError("--conc must list distinct positive integers")
            Path(args.out).mkdir(parents=True, exist_ok=True)
            return fixed_batches(args, ladder)
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if args.prompts is None or args.concurrency is None:
        parser.error("--prompts and --concurrency are required for mixed mode")
    if args.concurrency < 1 or not 0 < args.duration < float("inf") or args.max_tokens < 1 or args.warmup < 0:
        parser.error("concurrency, duration, and max-tokens must be positive, and warmup must be nonnegative")

    try:
        with open(args.prompts, encoding="utf-8") as source:
            items = [json.loads(line) for line in source if line.strip()]
        prompts = [(item["id"], request_body(args.model, item, args.max_tokens, perence=args.perence,
                                             temperature=args.temperature)) for item in items]
        warm = [(item["id"], request_body(args.model, dict(item, max_tokens=args.warmup_tokens), args.warmup_tokens,
                                         perence=args.perence, temperature=args.temperature))
                for item in items]
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(f"invalid prompts file: {error}")
    if not prompts:
        parser.error("prompts file has no requests")

    url = args.url.rstrip("/") + "/v1/chat/completions"
    t0 = None
    worker_rows = [[] for _ in range(args.concurrency)]

    def start_window():
        nonlocal t0
        t0 = time.perf_counter()

    ready = threading.Barrier(args.concurrency, action=start_window)

    def worker(worker_id):
        for offset in range(args.warmup):
            run_one(url, worker_id, warm[(worker_id + offset) % len(warm)], float("inf"), perence=args.perence)
        ready.wait()
        deadline = t0 + args.duration
        index = worker_id % len(prompts)
        while True:
            row = run_one(url, worker_id, prompts[index], deadline, deadline + args.grace, perence=args.perence)
            if row is None:
                break
            worker_rows[worker_id].append(row)
            if row["error"]:
                time.sleep(0.5)  # do not hammer a failing server
            index = (index + 1) % len(prompts)

    try:
        with open(f"{args.out}/{args.tag}.conc.jsonl", "w", encoding="utf-8") as output:
            samples = []
            def sampler():
                while t0 is None:
                    time.sleep(0.2)
                while time.perf_counter() < t0 + args.duration:
                    try:
                        txt = urllib.request.urlopen(args.metrics_url, timeout=5).read().decode()
                        tot = {"running": 0.0, "waiting": 0.0, "preempt": 0.0, "gen": 0.0}
                        for ln in txt.splitlines():
                            for key, name in (("running", "vllm:num_requests_running"), ("waiting", "vllm:num_requests_waiting"),
                                              ("preempt", "vllm:num_preemptions_total"), ("gen", "vllm:generation_tokens_total")):
                                if ln.startswith(name + "{") or ln.startswith(name + " "):
                                    tot[key] += float(ln.split()[-1])
                        samples.append((time.perf_counter(), tot))
                    except Exception:  # noqa: BLE001
                        pass
                    time.sleep(3)
            if args.metrics_url:
                threading.Thread(target=sampler, daemon=True).start()
            threads = [threading.Thread(target=worker, args=(i,)) for i in range(args.concurrency)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            rows = sorted((row for batch in worker_rows for row in batch), key=lambda row: row["start"])
            for row in rows:
                output.write(json.dumps(row) + "\n")
        summary = summarize(rows, args.concurrency, args.duration, t0, perence=args.perence)
        if args.perence:
            summary["decode_tps_source"] = "usage.decode_tps (Perence server)"
        if samples:
            run = sorted(x["running"] for _, x in samples)
            summary["metrics"] = {
                "n_samples": len(samples), "running_median": run[len(run) // 2], "running_min": run[0], "running_max": run[-1],
                "waiting_max": max(x["waiting"] for _, x in samples),
                "preemptions_in_window": samples[-1][1]["preempt"] - samples[0][1]["preempt"],
                "server_gen_tok_s": ((samples[-1][1]["gen"] - samples[0][1]["gen"]) / (samples[-1][0] - samples[0][0])
                                     if len(samples) > 1 and samples[-1][0] > samples[0][0] else None),
            }
        summary["n_cut"] = sum(1 for row in rows if row.get("cut"))
        with open(f"{args.out}/{args.tag}.conc_summary.json", "w", encoding="utf-8") as output:
            json.dump(summary, output, indent=2)
            output.write("\n")
    except OSError as error:
        parser.error(str(error))
    print("SUMMARY " + json.dumps(summary))
    rate_key = "aggregate_finished_tok_s" if args.perence else "aggregate_output_tok_s"
    return 2 if summary[rate_key] <= 0 or 10 * summary["n_err"] > summary["n_done"] + summary["n_err"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
