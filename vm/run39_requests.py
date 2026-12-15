"""Issue the six Basalt completions, bounded eager branch probes, or route captures."""
import argparse
import json
from pathlib import Path
import urllib.request

from run39_replay import WIDTHS, read, sampled_path, tree, validated_rounds


def complete(url, key, fixture, prompt, *, max_tokens, seed=0):
    payload = dict(model="qwen4", request_id=key, prompt=prompt, max_tokens=max_tokens, seed=seed,
                   temperature=fixture["temperature"], top_p=fixture["top_p"], top_k=fixture["top_k"],
                   add_special_tokens=False, return_token_ids=True, stream=False, min_p=0.0,
                   presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)
    req = urllib.request.Request(url + "/v1/completions", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=45) as response:
        result = json.load(response)
    choice, = result["choices"]
    if (choice["finish_reason"] not in ("length", "stop")
            or result["usage"]["prompt_tokens"] != len(prompt)
            or choice.get("prompt_token_ids") != prompt
            or len(choice.get("token_ids") or []) != result["usage"]["completion_tokens"]):
        raise ValueError(f"incomplete request {key}: {choice['finish_reason']}")
    return choice


def save(path, row):
    with path.open("a") as stream:
        stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def observe(args, fixtures):
    try:  # EOS IDs only: never let a tokenizer load failure cost the whole capture.
        from transformers import AutoTokenizer

        tokenizer_eos = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                                      trust_remote_code=True).eos_token_id
    except Exception as exc:  # noqa: BLE001
        print(f"RUN39 A tokenizer EOS unavailable, using generation_config only: {exc}", flush=True)
        tokenizer_eos = None
    generation = args.model / "generation_config.json"
    eos = (json.loads(generation.read_text()).get("eos_token_id") if generation.is_file() else None)
    stops = sorted(set(([eos] if isinstance(eos, int) else eos or []) + [tokenizer_eos]) - {None})
    if not stops:
        raise ValueError("EOS IDs missing")
    for mode in ("warm", "main"):
        for seed in range(3):
            for name in ("conv", "prose"):
                f = fixtures[name]
                if (f["temperature"], f["top_p"], f["top_k"]) != (0.6, 0.95, 20):
                    raise ValueError("unexpected Basalt sampling settings")
                prompt = f["prompt_token_ids"]
                key = f"{name}_{seed}"
                choice = complete(args.url, f"r39{mode}_{key}", f, prompt,
                                  max_tokens=f["max_tokens"], seed=seed)
                output = choice["token_ids"]
                if not output or len(output) > f["max_tokens"]:
                    raise ValueError(f"missing token IDs for {key}")
                if mode == "main":
                    save(args.out, dict(request=key, prompt=prompt, output=output,
                                        max_tokens=f["max_tokens"], finish=choice["finish_reason"], stop_ids=stops))
                    print(f"RUN39 A capture {key} tokens={len(output)}", flush=True)


def branches(args, fixtures):
    reqs = read(args.requests)
    sessions = {row["request"]: row for row in reqs}
    rows = list(validated_rounds(read(args.rounds), reqs))
    # Sample a bounded prefix of coverage cases, with four rounds per fixture.
    # Repeated widths/variants share one forward when they reach the same prefix.
    for name, f in fixtures.items():
        if name not in ("conv", "prose"):
            continue
        count = 0
        for row in rows:
            if row["request"].split("_")[0] != name:
                continue
            paths = set()
            for width in WIDTHS:
                for anchor in (False, True):
                    children = tree(row, width, retain_chain=anchor)
                    n, path = sampled_path(row, children)
                    if path and children[path] and n < row["remaining"] - 1:
                        paths.add(path)
            paths = sorted(paths)
            if not paths:
                continue
            path = paths[0]
            key = f"{name}_{count}"
            session = sessions[row["request"]]
            prefix = session["prompt"] + session["output"][:row["pos"] - len(session["prompt"]) + 1]
            complete(args.url, f"r39alt_{key}", f, prefix + list(path), max_tokens=1)
            observed = read(args.alt_raw)[-1]
            if observed["query"] != key or observed["pos"] != row["pos"] + len(path):
                raise ValueError("eager probe prefix mismatch")
            save(args.out, dict(request=row["request"], pos=row["pos"], path=path, target=observed["target"]))
            count += 1
            if count == 4:
                break
        print(f"RUN39 A eager branch forwards {name}={count}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("observe", "branches", "routes"))
    ap.add_argument("--url", required=True)
    ap.add_argument("--fixture", type=Path, required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rounds", type=Path)
    ap.add_argument("--requests", type=Path)
    ap.add_argument("--alt-raw", type=Path)
    args = ap.parse_args()
    fixtures = {f["id"]: f for f in read_fixture(args.fixture)}
    if args.mode == "observe":
        observe(args, fixtures)
    elif args.mode == "branches":
        branches(args, fixtures)
    else:
        for width in (2, 4, 6, 8):
            f = fixtures["conv"]
            complete(args.url, f"r39route_{width}", f, f["prompt_token_ids"], max_tokens=64)


def read_fixture(path):
    return json.loads(path.read_text())


if __name__ == "__main__":
    main()
