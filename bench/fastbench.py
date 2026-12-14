"""fastbench v2: engine-agnostic C=1 benchmark + exactness checks against an OpenAI-compatible server.

  python fastbench.py --url http://127.0.0.1:8000 --prompts prompts_smoke.jsonl --tag nospec --out runs/
  python fastbench.py --compare runs/nospec.jsonl runs/mtp3.jsonl     # strict greedy parity; exit 1 on any mismatch

Robustness: per-request errors become error rows (run continues, exit 1 at end);
SSE error objects / missing [DONE] / missing finish are errors; sampling params are pinned in every request (overriding
the checkpoint's generation_config penalties); decode rate uses token-chunk timestamps; acceptance is aggregated from
counter totals; strict parity requires identical ID sets and token-id traces; true medians; stricter validators;
thinking leakage is detected.
"""
import argparse, ast, json, os, re, statistics, sys, time, urllib.error, urllib.request

SPEC = ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens")
QWEN_EOS = (248046, 248044)
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "presence_penalty": 0.0,
          "frequency_penalty": 0.0, "repetition_penalty": 1.0}


# Stage 3 H2H single-stream prompts, also used in the PRO 6000 shootout.
H2H_PROMPTS = (
    "Explain in detail how B-tree page splits preserve balanced lookup latency on NVMe SSDs.",
    "Explain how TCP BBR estimates bottleneck bandwidth and round-trip propagation time.",
    "Describe how modern GPUs hide LPDDR5X memory latency using warp scheduling and register files.",
)


def scrape(base):
    """Return dict of spec counters, or None if /metrics is unreachable (never a silent zero baseline)."""
    try:
        txt = urllib.request.urlopen(base + "/metrics", timeout=10).read().decode()
    except Exception:
        return None
    out = {}
    for line in txt.splitlines():
        if line.startswith("#") or "_per_pos" in line:
            continue
        for c in SPEC:
            if line.startswith(c + "_total"):
                try:
                    out[c] = out.get(c, 0.0) + float(line.rsplit(" ", 1)[1])
                except ValueError:
                    pass
    return out


def strip_fence(s):
    m = re.search(r"```(?:json|python)?\s*\n(.*?)```", s, flags=re.S)
    return m.group(1) if m else s


def validate(item, text):
    kind = item.get("kind"); gold = item.get("gold"); body = text.strip()
    if kind == "json":
        try:
            obj = json.loads(strip_fence(body).strip())
        except Exception as e:
            return False, f"not pure json ({e.__class__.__name__})"
        if not isinstance(obj, dict):
            return False, "not an object"
        for k, typ in (gold or {}).items():
            if k not in obj:
                return False, f"missing {k}"
            if typ and type(obj[k]).__name__ not in typ.split("|"):
                return False, f"{k} has type {type(obj[k]).__name__}, want {typ}"
        return True, "ok"
    if kind == "code":
        src = strip_fence(body)
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            return False, f"syntax error line {e.lineno}"
        names = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        need = item.get("must_define", [])
        miss = [n for n in need if n not in names]
        return (not miss), ("parses, defines " + ",".join(need) if not miss else f"missing def {miss}")
    if kind == "math":
        m = re.findall(r"Answer:\s*\$?(-?[\d,]*\.?\d+)", body)
        if not m:
            return False, "no 'Answer: <number>'"
        got = m[-1].replace(",", "")
        return abs(float(got) - float(gold)) < 1e-6, f"got {got} gold {gold}"
    return None, "no validator (prose/chat)"


def run_one(base, model, item, max_tokens, seed, logprobs=False, *, perence=False, temperature=0.0,
            h2h=False, usage_timing=False):
    payload = {"model": model, "messages": [{"role": "user", "content": item["prompt"]}],
               "max_tokens": item.get("max_tokens", max_tokens), "seed": seed, "stream": True,
               "stream_options": {"include_usage": True}, "return_token_ids": True, **GREEDY}
    payload["temperature"] = temperature
    if h2h:
        payload["reasoning_effort"] = "none"
    if item.get("chat_template_kwargs"):
        payload["chat_template_kwargs"] = item["chat_template_kwargs"]
    if logprobs:
        payload.update({"logprobs": True, "top_logprobs": 2})
    if h2h or perence or usage_timing:
        payload["top_k"] = 0
        payload.pop("return_token_ids")
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    use_usage = perence or h2h or usage_timing
    row = {"id": item["id"], "kind": item.get("kind"), "error": None}
    m0 = None if use_usage else scrape(base)
    t0 = time.perf_counter(); t_first = t_last = first_content = None; first_n = 0
    ids, text, reasoning, lps = [], [], [], []
    finish = stop_reason = usage = None; done = False; prompt_ids = None
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True; break
                ev = json.loads(data)
                if ev.get("error") or ev.get("object") == "error":
                    row["error"] = f"stream error: {json.dumps(ev)[:300]}"; break
                if ev.get("prompt_token_ids") and prompt_ids is None:
                    prompt_ids = ev["prompt_token_ids"]
                if ev.get("usage"):
                    usage = ev["usage"]
                chs = ev.get("choices", [])
                if len(chs) > 1:
                    row["error"] = "more than one choice"; break
                for ch in chs:
                    d = ch.get("delta", {})
                    tid = ch.get("token_ids") or []
                    now = time.perf_counter()
                    visible = d.get("content") or d.get("reasoning_content") or d.get("reasoning")
                    if visible and first_content is None:
                        first_content = now
                    if tid or (use_usage and visible):
                        if t_first is None:
                            t_first = now; first_n = len(tid) or int(usage_timing)
                        t_last = now; ids.extend(tid)
                    text.append(d.get("content") or "")
                    reasoning.append(d.get("reasoning_content") or d.get("reasoning") or "")
                    if logprobs and ch.get("logprobs"):
                        lps.extend(ch["logprobs"].get("content") or [])
                    if ch.get("finish_reason"):
                        finish = ch["finish_reason"]; stop_reason = ch.get("stop_reason")
    except urllib.error.HTTPError as e:
        row["error"] = f"HTTP {e.code}: {e.read()[:300]!r}"
    except Exception as e:
        row["error"] = f"{e.__class__.__name__}: {e}"
    t1 = time.perf_counter()
    m1 = None
    if not use_usage:
        time.sleep(0.3)  # let the engine publish the last step's spec stats before scraping
        m1 = scrape(base)
    count = (usage or {}).get("completion_tokens")
    if row["error"] is None:
        if not done:
            row["error"] = "stream ended without [DONE]"
        elif finish is None:
            row["error"] = "no finish_reason"
        elif use_usage and (type(count) is not int or count < 0):
            row["error"] = "missing or invalid usage.completion_tokens"
        elif not use_usage and not ids:
            row["error"] = "no token_ids in stream (server did not honour return_token_ids)"
        elif h2h and first_content is None:
            row["error"] = "no content timestamp"
        elif not h2h and ids and count not in (None, len(ids)):
            row["error"] = f"token_ids count {len(ids)} != usage {usage.get('completion_tokens')}"
    full = "".join(text); reas = "".join(reasoning)
    valid, note = validate(item, full) if row["error"] is None else (False, "request error")
    spec = None
    if m0 is not None and m1 is not None:
        spec = {k.split(":")[1]: m1.get(k, 0.0) - m0.get(k, 0.0) for k in SPEC}
        if any(v < 0 for v in spec.values()):
            spec = None
    n = count if use_usage and type(count) is int and count >= 0 else len(ids)
    decode_tps = (n - first_n) / (t_last - t_first) if t_first and t_last and t_last > t_first and n > first_n else None
    if perence:
        # Perence can emit a whole speculative block in one SSE chunk.
        decode_tps = (usage or {}).get("decode_tps")
        row["perence_usage"] = usage
    if h2h and first_content is not None:
        t_first = first_content
        decode_wall = max(t1 - t_first, 1e-4)
        row["perence_formula_decode_tps"] = n / decode_wall
        row["ours_formula_decode_tps"] = max(0, n - 1) / decode_wall
        decode_tps = row["ours_formula_decode_tps"]
    row.update({
        "ttft_s": (t_first or t1) - t0, "e2e_s": t1 - t0, "out_tokens": n,
        "decode_tps": decode_tps,
        "finish": finish, "stop_reason": stop_reason,
        "natural_stop": finish == "stop", "valid": valid, "valid_note": note,
        "thinking_leak": bool(reas.strip()) or "<think>" in full or "</think>" in full,
        "prompt_len": len(prompt_ids) if prompt_ids else None, "prompt_token_ids": prompt_ids,
        "token_ids": ids, "text": full, "reasoning": reas, "spec": spec, "top_logprobs": lps or None,
    })
    return row


def summarize(rows, loop_wall):
    ok = [r for r in rows if not r["error"]]
    good = sum(r["out_tokens"] for r in ok if r["natural_stop"] and r["valid"] is not False)
    s = {"n": len(rows), "errors": len(rows) - len(ok), "loop_wall_s": loop_wall,
         "valid_finished_tps_loop": good / loop_wall if loop_wall else 0,
         "natural_stop_rate": sum(r["natural_stop"] for r in ok) / max(1, len(ok)),
         "thinking_leaks": sum(r["thinking_leak"] for r in ok), "per_kind": {}}
    def agg(rs):
        sp = [r["spec"] for r in rs if r["spec"]]
        dr = sum(x["spec_decode_num_drafts"] for x in sp); dt = sum(x["spec_decode_num_draft_tokens"] for x in sp)
        ac = sum(x["spec_decode_num_accepted_tokens"] for x in sp)
        tps = [r["decode_tps"] for r in rs if r["decode_tps"]]
        decode_wall = sum(r["e2e_s"] - r["ttft_s"] for r in rs)
        return {"n": len(rs), "median_decode_tps": statistics.median(tps) if tps else None,
                "tokens_over_decode_time_tps": sum(r["out_tokens"] for r in rs) / decode_wall if decode_wall else None,
                "median_ttft_ms": 1000 * statistics.median([r["ttft_s"] for r in rs]) if rs else None,
                "accept_len": 1 + ac / dr if dr else None, "accept_rate": ac / dt if dt else None,
                "valid": f"{sum(r['valid'] is True for r in rs)}/{sum(r['valid'] is not None for r in rs)}",
                "natural_stop": f"{sum(r['natural_stop'] for r in rs)}/{len(rs)}"}
    s["all"] = agg(ok)
    for k in sorted({r["kind"] for r in ok}):
        s["per_kind"][k] = agg([r for r in ok if r["kind"] == k])
    return s


def compare(a_path, b_path):
    A = [json.loads(l) for l in open(a_path)]; B = [json.loads(l) for l in open(b_path)]
    ia = [r["id"] for r in A]; ib = [r["id"] for r in B]
    if not ia or len(set(ia)) != len(ia) or len(set(ib)) != len(ib) or set(ia) != set(ib):
        print(f"PARITY INVALID: id sets differ or duplicate ids ({len(ia)} vs {len(ib)})"); return 1
    A = {r["id"]: r for r in A}; B = {r["id"]: r for r in B}
    same = 0; bad = 0
    for k in ia:
        a, b = A[k], B[k]
        if a["error"] or b["error"] or not a["token_ids"] or not b["token_ids"]:
            print(f"  {k}: INVALID (error or missing token ids)"); bad += 1; continue
        if a.get("prompt_len") != b.get("prompt_len"):
            print(f"  {k}: INVALID (prompt lengths differ {a.get('prompt_len')} vs {b.get('prompt_len')})"); bad += 1; continue
        x, y = a["token_ids"], b["token_ids"]
        n = min(len(x), len(y)); first = next((i for i in range(n) if x[i] != y[i]), None)
        if first is None and len(x) == len(y):
            same += 1
        else:
            pos = first if first is not None else n
            note = ""
            if a.get("top_logprobs") and pos < len(a["top_logprobs"]):
                t = a["top_logprobs"][pos].get("top_logprobs") or []
                if len(t) >= 2:
                    note = f" (ref margin top1-top2 = {t[0]['logprob'] - t[1]['logprob']:.4f} nats)"
            print(f"  {k}: DIVERGES at token {pos} of {len(x)}/{len(y)}{note}")
    print(f"greedy parity: {same}/{len(ia)} identical, {bad} invalid")
    return 0 if same == len(ia) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000"); ap.add_argument("--model", default="qwen4")
    ap.add_argument("--suite", choices=("smoke", "h2h"), default="smoke")
    ap.add_argument("--prompts"); ap.add_argument("--tag"); ap.add_argument("--out", default="runs")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024); ap.add_argument("--seed", type=int)
    ap.add_argument("--warmup", type=int); ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--perence", action="store_true", help="use Perence's final SSE usage for token counts and decode speed")
    ap.add_argument("--usage-timing", action="store_true",
                    help="time smoke decode from visible SSE chunks and count tokens from final OpenAI usage")
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.perence and (a.logprobs or a.compare):
        ap.error("Perence does not expose token IDs or logprobs")
    if a.usage_timing and (a.suite != "smoke" or a.perence or a.compare):
        ap.error("--usage-timing applies to a standalone smoke run")
    if a.compare:
        sys.exit(compare(*a.compare))
    if not 0 <= a.temperature < float("inf"):
        ap.error("temperature must be finite and nonnegative")
    h2h = a.suite == "h2h"
    seed = a.seed if a.seed is not None else (42 if h2h else 0)
    tag = a.tag or a.suite
    if h2h:
        label = "t00" if a.temperature == 0 else "t" + format(a.temperature, "g").replace(".", "")
        items = [{"id": f"h2h{i + 1}", "kind": "prose", "max_tokens": 256,
                  "prompt": f"[ss-{label}-{i}] {prompt}",
                  "chat_template_kwargs": {"reasoning_effort": "off", "enable_thinking": False}}
                 for i, prompt in enumerate(H2H_PROMPTS)]
    else:
        if not a.prompts:
            ap.error("--prompts is required for smoke")
        with open(a.prompts) as source:
            items = [json.loads(l) for l in source if l.strip()]
        if not items:
            ap.error("prompts file has no requests")
    os.makedirs(a.out, exist_ok=True)
    if not (a.perence or h2h or a.usage_timing) and scrape(a.url) is None:
        print("WARNING: /metrics unreachable; acceptance will be missing", flush=True)
    warmup = a.warmup if a.warmup is not None else (1 if h2h else 3)
    for w in range(warmup):  # representative warmups (same template kwargs), not recorded
        it = dict(items[w % len(items)]); it["id"] = f"warmup{w}"; it["max_tokens"] = 128
        if h2h:
            it.update(prompt="Say hello.", max_tokens=16)
        r = run_one(a.url, a.model, it, 128, seed, perence=a.perence, h2h=h2h,
                    temperature=a.temperature, usage_timing=a.usage_timing)
        if r["error"]:
            print("WARMUP ERROR:", r["error"], flush=True)
    rows = []; path = os.path.join(a.out, f"{tag}.jsonl"); t0 = time.perf_counter()
    with open(path, "w") as f:
        for i, it in enumerate(items):
            r = run_one(a.url, a.model, it, a.max_tokens, seed + i if h2h else seed, a.logprobs,
                        perence=a.perence, temperature=a.temperature, h2h=h2h, usage_timing=a.usage_timing)
            rows.append(r); f.write(json.dumps(r) + "\n"); f.flush()
            print(f"{r['id']:10s} {r['kind'] or '-':6s} tps={r['decode_tps'] or 0:7.1f} ttft={1000*r['ttft_s']:6.0f}ms "
                  f"tok={r['out_tokens']:5d} stop={r['finish']} valid={r['valid']} think={r['thinking_leak']} "
                  f"err={r['error']}", flush=True)
    s = summarize(rows, time.perf_counter() - t0)
    if h2h:
        s.update(suite="h2h", temperature=a.temperature)
        for formula in ("perence", "ours"):
            values = [r[f"{formula}_formula_decode_tps"] for r in rows if not r["error"]]
            s["all"][f"median_{formula}_decode_tps"] = statistics.median(values) if values else None
        s["decode_tps_source"] = "usage.completion_tokens and client wall time minus content TTFT"
    elif a.perence:
        s["decode_tps_source"] = "usage.decode_tps (Perence server)"
    elif a.usage_timing:
        s["decode_tps_source"] = "usage.completion_tokens minus one, over first to last visible SSE chunk"
    json.dump(s, open(os.path.join(a.out, f"{tag}.summary.json"), "w"), indent=1)
    print(json.dumps(s, indent=1))
    if s["thinking_leaks"] or (not h2h and sum(r["finish"] == "length" for r in rows) > len(rows) // 2):
        print("ABORT-SIGNAL: thinking leaked or most requests hit the length cap", flush=True); sys.exit(3)
    sys.exit(1 if s["errors"] else 0)


if __name__ == "__main__":
    main()
