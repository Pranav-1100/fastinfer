"""Worker-side run39 probes. Imported from the installed vLLM overlay."""
import json
import os
import re

import torch

ROUND_PATH = os.environ.get("FI_RUN39_ROUNDS")
ALT_PATH = os.environ.get("FI_RUN39_ALT")
ROUTE_PATH = os.environ.get("FI_RUN39_ROUTES")
PENDING = {}


def append(path, row):
    with open(path, "a") as stream:
        stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def request_key(req_id, mode):
    match = re.search(rf"r39{mode}_(\w+?)(?:-|$)", req_id)
    return match[1] if match else None


def proposal(speculator, batch, tokens, num_steps, num_sampled):
    req_id, = batch.req_ids
    if not request_key(req_id, "main") or not num_steps or not int(num_sampled[0]):
        return
    if not hasattr(speculator, "fi_run39_scores"):
        raise RuntimeError("run39 requires the DFlash2 parent-conditioned selector")
    ids = speculator.fi_run39_ids[0, :num_steps]
    scores = speculator.fi_run39_scores[0, :num_steps]
    # The reference recipe uses greedy proposals, hence one-hot q in the
    # verifier. The raw selector is converted to a ranking prior at T=0.6.
    rank_probs = (scores.float() / 0.6).softmax(dim=-1)
    if not bool(torch.isfinite(rank_probs).all()):
        raise ValueError("invalid DFlash2 selector scores")
    pos = int(speculator.sample_pos[0]) - 1
    proposed, candidates = tokens[0, :num_steps].tolist(), ids.tolist()
    probs = [rank_probs[0, 0].tolist(), *rank_probs[1:].tolist()]
    q_type = "selector_softmax" if speculator.draft_logits is not None else "one_hot"
    chosen_q = []
    parent = 0
    for depth, token in enumerate(proposed):
        index = candidates[depth].index(token)
        row = probs[depth] if depth == 0 else probs[depth][parent]
        chosen_q.append(row[index] if q_type == "selector_softmax" else 1.0)
        parent = index
    PENDING.clear()  # This probe is restricted to one active request.
    PENDING[req_id] = (pos, proposed, candidates, probs, q_type, chosen_q)


def target_rows(logits, emitted, chain):
    lp = torch.log_softmax(logits.float(), dim=-1)
    values, ids = lp.topk(20, dim=-1)
    rows = []
    for i, (ks, vs) in enumerate(zip(ids.tolist(), values.tolist())):
        row = {"top": [(k, v if v != float("-inf") else None) for k, v in zip(ks, vs)]}
        if i < len(emitted):
            value = float(lp[i, emitted[i]])
            if not value <= 0 or value == float("-inf"):
                raise ValueError("emitted token has invalid target probability")
            row["emitted"] = [emitted[i], value]
        if i < len(chain):
            value = float(lp[i, chain[i]])
            row["draft_logp"] = value if value != float("-inf") else None
        rows.append(row)
    return rows


def verify(logits, batch, pos, input_ids, sampled, count):
    req_id, = batch.req_ids
    key = request_key(req_id, "main")
    pending = PENDING.pop(req_id, None)
    if key is None:
        return
    if pending is None:
        if batch.has_prefill:
            return
        if logits.shape[0] != 1:
            raise RuntimeError("run39 verification missing its matching proposal")
        pending = (int(pos[0]), [], [], [], "no_proposal", [])
    position, proposed, ids, probs, q_type, chosen_q = pending
    if batch.has_prefill or int(pos[0]) != position:
        raise RuntimeError(f"run39 proposal position mismatch {position} vs {int(pos[0])}")
    inputs = input_ids.tolist()
    anchor, chain = inputs[0], inputs[1:]
    if proposed[:len(chain)] != chain or not 1 <= count <= len(chain) + 1:
        raise RuntimeError("run39 proposal/count disagrees with verifier")
    emitted = sampled.reshape(-1)[:count].tolist()
    if emitted[:-1] != chain[:count - 1]:
        raise RuntimeError("run39 accepted tokens disagree with proposal")
    append(ROUND_PATH, dict(request=key, pos=position, anchor=anchor, proposed=proposed,
                            chain=chain, ids=ids, probs=probs, ratio_q=q_type, proposed_q=chosen_q,
                            target=target_rows(logits, emitted, chain),
                            accepted=count - 1, bonus=emitted[-1]))


def ordinary(logits, batch, pos, input_ids, sampled):
    if batch.num_reqs != 1:
        return
    if ROUND_PATH:
        verify(logits, batch, pos, input_ids, sampled, 1)
    if ALT_PATH and (key := request_key(batch.req_ids[0], "alt")):
        append(ALT_PATH, dict(query=key, pos=int(pos[0]),
                              target=target_rows(logits, sampled.tolist(), [])[0]))


def record_routes(capturer, batch):
    req_id, = batch.req_ids
    key = request_key(req_id, "route")
    if key is None or batch.has_prefill:
        return
    width = int(key)
    if batch.num_tokens != width or batch.num_tokens_after_padding != width:
        return
    ids = capturer.device_buffer[:width].transpose(0, 1).cpu()
    if tuple(ids.shape) != (40, width, 8) or int(ids.min()) < 0 or int(ids.max()) >= 256:
        raise ValueError("invalid run39 routed IDs")
    append(ROUTE_PATH, dict(requests=1, rows=width,
                            padded_rows=batch.num_tokens_after_padding, ids=ids.tolist()))
