#!/usr/bin/env python3
"""Offline, NumPy-only conditional tree coverage for run39 JSONL."""
import argparse
from collections import defaultdict
import heapq
import json
from pathlib import Path

import numpy as np

WIDTHS = (4, 8, 16)
BASELINE = {"conv": 2.66, "prose": 2.25}


def read(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pmf(row):
    result = {int(token): float(np.exp(lp)) for token, lp in row["top"] if lp is not None}
    if "emitted" in row:
        token, lp = row["emitted"]
        result[token] = float(np.exp(lp))
    mass = sum(result.values())
    if not np.isclose(mass, 1.0, atol=2e-5, rtol=0):
        raise ValueError(f"target support incomplete (mass={mass})")
    return {token: p / mass for token, p in result.items()}


def prior(row, path):
    depth = len(path)
    if depth >= len(row["ids"]):
        return {}
    ids = row["ids"][depth]
    probs = row["probs"][depth]
    if depth:
        parent = row["ids"][depth - 1].index(path[-1])
        probs = probs[parent]
    return dict(zip(ids, probs))


def tree(row, width, *, retain_chain):
    """Best-first by product of conditional selector probabilities.

    The anchored variant reserves the verified spine first. The pure variant
    reports what an unconstrained best-first search would cover.
    """
    children = defaultdict(dict)
    chain = tuple(row["chain"][:width]) if retain_chain else ()
    frontier = []

    def enqueue(path, weight):
        for token, p in prior(row, path).items():
            if p > 0:
                heapq.heappush(frontier, (-weight * p, path + (token,)))

    enqueue((), 1.0)
    for depth in range(len(chain)):
        parent, child = chain[:depth], chain[:depth + 1]
        children[parent][child[-1]] = child
    count = len(chain)
    while frontier and count < width:
        neg_weight, path = heapq.heappop(frontier)
        parent = path[:-1]
        if path[-1] not in children[parent]:
            count += 1
            children[parent][path[-1]] = path
        enqueue(path, -neg_weight)
    return children


def sampled_path(row, children):
    """Couple to realized ratio accept/residual/bonus until that trace ends."""
    emitted = row["chain"][:row["accepted"]] + [row["bonus"]]
    limit = min(row["remaining"], row["committed"]) if row["terminal"] else row["remaining"]
    path = ()
    for i, token in enumerate(emitted, 1):
        nxt = children[path].get(token)
        if nxt is None or token in row["stop_ids"] or i >= limit or (row["terminal"] and i == len(emitted)):
            return min(i, limit), None
        path = nxt
    return len(emitted), path


def expected_draws(row, children, path, left, mass, alt=None):
    if left <= 0:
        return 0.0
    if left == 1 or not children[path]:
        return 1.0
    chain = tuple(row["chain"])
    if path == chain[:len(path)] and len(path) < len(row["target"]):
        probs = pmf(row["target"][len(path)])
    elif alt is not None and tuple(alt["path"]) == path:
        probs = pmf(alt["target"])
    else:
        probs = {token: p * mass for token, p in prior(row, path).items()}
    stops = row["stop_ids"]
    return 1.0 + sum(probs.get(token, 0.0) * expected_draws(row, children, child, left - 1, mass, alt)
                     for token, child in children[path].items() if token not in stops)


def replay(rows, alternatives=()):
    # Conditional target mass on selector support measured at every verified
    # chain prefix. The off-chain model sends the remaining mass outside the tree.
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["request"].split("_")[0]].append(row)
    measured = {(item["request"], item["pos"], tuple(item["path"])): item for item in alternatives}
    results = {}
    for fixture, group in sorted(grouped.items()):
        if fixture not in BASELINE:
            raise ValueError(f"unexpected fixture {fixture}")
        target_mass = [sum(p for token, p in pmf(row["target"][i]).items()
                           if token in row["ids"][i])
                       for row in group for i in range(min(len(row["target"]), len(row["ids"])))]
        mass = float(np.mean(target_mass)) if target_mass else 0.0
        chain = np.array([row["committed"] for row in group])
        verified = np.array([len(row["chain"]) > 0 for row in group])
        point = results[fixture] = dict(
            rounds=len(group), chain=float(chain.mean()), run35_chain=BASELINE[fixture],
            rounds_with_verified_drafts=int(verified.sum()),
            chain_verified_only=float(chain[verified].mean()) if verified.any() else None,
            selector_target_mass=mass, seeds=sorted({int(row["request"].split("_")[1]) for row in group}),
            proposal_q=sorted({row["ratio_q"] for row in group}), trees={},
        )
        for width in WIDTHS:
            for anchored in (False, True):
                lower, estimate, calibrated, hits, observed, rejection_hits = [], [], [], 0, 0, 0
                for row in group:
                    children = tree(row, width, retain_chain=anchored)
                    n, path = sampled_path(row, children)
                    if path is None:
                        lower.append(n)
                        estimate.append(n)
                        calibrated.append(n)
                        continue
                    hits += 1
                    rejection_hits += int(row["accepted"] < len(row["chain"]))
                    left = row["remaining"] - n
                    lower.append(n + min(left, 1))
                    alt = measured.get((row["request"], row["pos"], path))
                    observed += alt is not None
                    estimate.append(n + expected_draws(row, children, path, left, mass))
                    calibrated.append(n + expected_draws(row, children, path, left, mass, alt))
                assert np.all(np.asarray(estimate) + 1e-9 >= lower)
                point["trees"][f"{'anchored' if anchored else 'best_first'}_{width}"] = dict(
                    node_budget=width, lower_bound=float(np.mean(lower)),
                    lower_delta=float(np.mean(lower - chain)), model_estimate=float(np.mean(estimate)),
                    model_delta=float(np.mean(estimate - chain)),
                    model_with_eager_probes=float(np.mean(calibrated)) if observed else None,
                    covered_frontier=hits, covered_rejection_siblings=rejection_hits, probed_rounds=observed,
                )
    return results


def validated_rounds(raw, requests, skipped=None):
    sessions = {row["request"]: row for row in requests}
    seen = {}

    def closed(session):
        # The last returned token ends the completion: a length cap or a returned stop ID.
        return session["finish"] == "length" or session["output"][-1] in session["stop_ids"]

    finished = {key for key, session in sessions.items() if len(session["output"]) == 1 and closed(session)}
    for row in raw:
        request = row["request"]
        session = sessions[request]
        prompt, output = session["prompt"], session["output"]
        index = row["pos"] - len(prompt)
        # Async scheduling (the pinned default) dispatches the next verify step before the
        # engine sees an EOS or a length cap reached by the in-flight step. That step is
        # logged after the completion is fully accounted and its output is discarded. An
        # anchor on the last token is legitimate only for a withheld (unreturned) EOS.
        last = len(output) - 1
        if request in finished and (index > last or (index == last and closed(session))):
            if skipped is not None:
                skipped[request.split("_")[0]] = skipped.get(request.split("_")[0], 0) + 1
            continue
        chain = row["chain"]
        count = 1 + row["accepted"]
        emitted = chain[:count - 1] + [row["bonus"]]
        if index != seen.get(request, 0) or index >= len(output) or output[index] != row["anchor"]:
            raise ValueError(f"{request} draft history gap at {index}")
        tail = output[index + 1:index + 1 + count]
        # An EOS or max-token stop can truncate a verifier step at the API.
        if tail != emitted[:len(tail)] or (len(tail) < count and index + 1 + len(tail) != len(output)):
            raise ValueError(f"{request} sampled tokens disagree with completion")
        remaining = session["max_tokens"] - index - 1
        if remaining <= 0:
            raise ValueError(f"{request} verifier ran past the token cap")
        terminal = session["finish"] == "stop" and index + 1 + len(tail) == len(output)
        withheld_eos = terminal and len(tail) < count and emitted[len(tail)] in session["stop_ids"]
        committed = min(remaining, len(tail) + int(withheld_eos))
        if not committed:
            raise ValueError(f"{request} round emitted no countable token")
        seen[request] = index + len(tail)
        if seen[request] == last:
            finished.add(request)
        yield dict(row, remaining=remaining, committed=committed,
                   stop_ids=session["stop_ids"], terminal=terminal)
    for request, session in sessions.items():
        if seen.get(request, 0) != len(session["output"]) - 1:
            raise ValueError(f"{request} missing speculative rounds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rounds")
    parser.add_argument("requests")
    parser.add_argument("--alternatives")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    skipped = {}
    rows = list(validated_rounds(read(args.rounds), read(args.requests), skipped))
    results = replay(rows, read(args.alternatives) if args.alternatives else ())
    for fixture, point in results.items():
        point["post_finish_rounds_skipped"] = skipped.get(fixture, 0)
    output = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.out:
        temp = args.out.with_suffix(".tmp")
        temp.write_text(output)
        temp.replace(args.out)
    print(output, end="")


if __name__ == "__main__":
    main()
