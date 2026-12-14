"""Unit tests for qualbench --mode tasks against a local mock OpenAI-compatible server.

Run: python3 -m unittest tests/test_qualbench_tasks.py -v   (from the fastinfer directory)
Covers answer parsing (correct, verbose, bare, fenced, truncated, malformed and
wrong outputs), status accounting (completed / not_run / request_error), the
time budget, concurrency, the paired McNemar comparison, and ref/cmp parity
with the pre-fix module (out/qualbench.pre_tasksfix.py).
"""
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# QUALBENCH_PATH lets a mutation check point the suite at a modified copy.
qb = load("qualbench_under_test", os.environ.get("QUALBENCH_PATH", ROOT / "bench" / "qualbench.py"))
ITEMS = qb.task_items(20261210)
BY_PROMPT = {item["prompt"]: (i, item) for i, item in enumerate(ITEMS)}


def value_text(item, answer=None):
    answer = item["answer"] if answer is None else answer
    return json.dumps(answer, separators=(",", ":")) if isinstance(answer, dict) else str(answer)


def wrong_answer(item):
    answer = item["answer"]
    if type(answer) is int:
        return answer + 1
    if item["kind"] == "calendar":
        return answer[:-2] + ("01" if answer[-2:] != "01" else "02")
    return {**answer, "route": {**answer["route"], "code": answer["route"]["code"] + 1}}


# behaviour -> (status, lenient correct, strict correct, length finish)
EXPECT = {
    "correct": ("completed", True, True, False),
    "verbose": ("completed", True, False, False),
    "bare": ("completed", True, False, False),
    "styled": ("completed", True, False, False),     # $1,234 / bold date / fenced JSON after ANSWER:
    "truncated": ("completed", False, False, True),
    "truncated_after_answer": ("completed", False, False, True),
    "malformed": ("completed", False, False, False),
    "wrong": ("completed", False, False, False),
    "wrong_then_fix": ("completed", True, True, False),  # earlier wrong value, final ANSWER line right
    "http500": ("request_error", None, None, None),
    "badjson": ("request_error", None, None, None),
    "reasoning": ("request_error", None, None, None),
}
MIX = list(EXPECT)


def respond(item, behaviour):
    """Return (http status, body bytes) for one behaviour."""
    v = value_text(item)
    finish, message = "stop", {"role": "assistant", "content": None}
    if behaviour == "correct":
        text = f"Compute step by step.\nANSWER: {v}"
    elif behaviour == "verbose":
        text = ("Let me work through this carefully.\n" + "Intermediate step.\n" * 6
                + f"**Final answer:** {v}\n\nI hope this helps!")
    elif behaviour == "bare":
        text = f"```json\n{json.dumps(item['answer'], indent=2)}\n```" if isinstance(item["answer"], dict) else v
    elif behaviour == "styled":
        if type(item["answer"]) is int:
            a = item["answer"]
            text = f"Working.\nANSWER: {'-' if a < 0 else ''}${abs(a):,}."
        elif item["kind"] == "calendar":
            text = f"Working.\n**ANSWER: {v}**"
        else:
            text = f"Working.\nANSWER:\n```json\n{json.dumps(item['answer'], indent=2)}\n```"
    elif behaviour == "truncated":
        finish, text = "length", "First, I list all the relevant quantities and then"
    elif behaviour == "truncated_after_answer":
        finish, text = "length", f"ANSWER: {v}\nAlso, to double check, the"
    elif behaviour == "malformed":
        text = "I cannot determine this from the information given."
    elif behaviour == "wrong":
        text = f"Working.\nANSWER: {value_text(item, wrong_answer(item))}"
    elif behaviour == "wrong_then_fix":
        text = f"First guess ANSWER: {value_text(item, wrong_answer(item))}\nCorrection.\nANSWER: {v}"
    elif behaviour == "http500":
        return 500, b'{"error": "boom"}'
    elif behaviour == "badjson":
        return 200, b"not json"
    elif behaviour == "reasoning":
        text = f"ANSWER: {v}"
        message["reasoning_content"] = "hidden chain of thought"
    else:
        raise AssertionError(behaviour)
    message["content"] = text
    body = {"object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
            "usage": {"prompt_tokens": 50, "completion_tokens": max(1, len(text) // 4)}}
    return 200, json.dumps(body).encode()


class MockServer:
    def __init__(self):
        self.behaviour = lambda index, item: "correct"
        self.delay = 0.0
        self.lock = threading.Lock()
        self.active = self.peak = self.requests = 0
        self.max_tokens_seen = set()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert self.path == "/v1/chat/completions", self.path
                assert payload["chat_template_kwargs"] == {"reasoning_effort": "off"}
                assert payload["temperature"] == 0.0 and payload["stream"] is False
                index, item = BY_PROMPT[payload["messages"][0]["content"]]
                with server.lock:
                    server.active += 1
                    server.requests += 1
                    server.peak = max(server.peak, server.active)
                    server.max_tokens_seen.add(payload["max_tokens"])
                try:
                    if server.delay:
                        time.sleep(server.delay)
                    status, body = respond(item, server.behaviour(index, item))
                finally:
                    with server.lock:
                        server.active -= 1
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def run_main(module, *args):
    out, err = io.StringIO(), io.StringIO()
    with patch("sys.argv", ["qualbench.py", *map(str, args)]), redirect_stdout(out), redirect_stderr(err):
        status = module.main()
    text = out.getvalue()
    return status, (json.loads(text) if text.strip() else None), err.getvalue()


def binomial_two_sided(a_only, b_only):
    """Brute-force exact two-sided McNemar p (sum of outcomes no more likely than observed)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    probs = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
    observed = probs[a_only]
    return min(1.0, sum(p for p in probs if p <= observed * (1 + 1e-12)))


class ParserTests(unittest.TestCase):
    def item(self, kind):
        return next(i for i in ITEMS if i["kind"] == kind)

    def test_every_behaviour_scores_as_expected(self):
        for item in ITEMS:
            for behaviour, (status, lenient, strict, length) in EXPECT.items():
                if status != "completed":
                    continue
                _, body = respond(item, behaviour)
                choice = json.loads(body)["choices"][0]
                complete = choice["finish_reason"] == "stop"
                text = choice["message"]["content"]
                with self.subTest(item=item["id"], behaviour=behaviour):
                    self.assertEqual(complete and qb.score_task(item, text), lenient)
                    self.assertEqual(complete and qb.score_task(item, text, strict=True), strict)

    def test_integer_edge_cases(self):
        item = {"kind": "arithmetic", "answer": -1234}
        for text, lenient, strict in [
            ("ANSWER: -1234", True, True), ("ANSWER: -1,234", True, False), ("ANSWER: −1234", True, False),
            ("ANSWER: -$1,234", True, False), ("answer: -1234 dollars", True, False),
            ("The loss is 1234.\nANSWER: 1234", False, False), ("ANSWER: -1234\nDone.", True, False),
            ("No marker, but the result is -1234.", True, False), ("ANSWER:", False, False), ("", False, False),
            # run17 rows wrote "134 878 s": spaced thousands are one number; decimals are not integers.
            ("ANSWER: -1 234", True, False), ("ANSWER: -1\u202f234 dollars", True, False),
            ("ANSWER: -1234.0", True, False), ("ANSWER: -1234.5", False, False),
            ("Total 2 000 - 3 234 = **-1 234**", True, False),
        ]:
            with self.subTest(text=text):
                self.assertEqual(qb.score_task(item, text), lenient)
                self.assertEqual(qb.score_task(item, text, strict=True), strict)
        lists_item = {"kind": "lists", "answer": 5}
        # A list echoed without a marker must not be merged into one number by comma handling.
        self.assertFalse(qb.score_task(lists_item, "[3,5, 123]"))
        self.assertTrue(qb.score_task(lists_item, "From [3, 9, 123] the count is 5"))
        # Space-separated values are not thousands groups.
        self.assertFalse(qb.score_task({"kind": "lists", "answer": 5123}, "[3 5 123]"))

    def test_date_and_json_edge_cases(self):
        cal = {"kind": "calendar", "answer": "2024-03-05"}
        self.assertTrue(qb.score_task(cal, "From 2024-02-20 ... ANSWER: 2024-3-5"))
        self.assertFalse(qb.score_task(cal, "ANSWER: 2024-3-5", strict=True))
        self.assertTrue(qb.score_task(cal, "ANSWER: 2024-03-05", strict=True))
        self.assertFalse(qb.score_task(cal, "ANSWER: 2024-03-06\n(2024-03-05 was a guess)"))
        ext = {"kind": "extraction", "answer": {"a": {"b": [1, 2]}, "c": None}}
        self.assertTrue(qb.score_task(ext, 'ANSWER: {"c":null,"a":{"b":[1,2]}}', strict=True))
        self.assertFalse(qb.score_task(ext, 'ANSWER: {"a":{"b":[2,1]},"c":null}'))
        self.assertFalse(qb.score_task(ext, 'ANSWER: {"a":{"b":[1,2]},"c":null,"c":null}'))
        self.assertFalse(qb.score_task({"kind": "extraction", "answer": {"x": True}}, 'ANSWER: {"x":1}'))
        self.assertTrue(qb.score_task(ext, 'Record {"a": 0} is a distractor.\n{"a":{"b":[1,2]},"c":null}'))

    def test_prompts_request_answer_line(self):
        for item in ITEMS:
            self.assertIn("ANSWER:", item["prompt"])
            self.assertNotIn("Return only", item["prompt"])
            self.assertEqual(item["max_tokens"], qb.TASK_MAX_TOKENS)

    def test_default_budget_scales(self):
        self.assertEqual(qb.default_task_budget(300, 1), 900)
        self.assertLess(qb.default_task_budget(300, 4), 400)
        self.assertLess(qb.default_task_budget(30, 1), qb.default_task_budget(300, 1))


class McNemarTests(unittest.TestCase):
    def test_exact_p_values(self):
        for a_only, b_only in [(0, 0), (0, 5), (6, 1), (10, 2), (3, 3), (0, 12), (25, 18)]:
            pairs = ([({"c": True}, {"c": False})] * a_only + [({"c": False}, {"c": True})] * b_only
                     + [({"c": True}, {"c": True})] * 7 + [({"c": False}, {"c": False})] * 4)
            result = qb.mcnemar_exact(pairs, "c")
            with self.subTest(a_only=a_only, b_only=b_only):
                self.assertEqual((result["a_only_correct"], result["b_only_correct"]), (a_only, b_only))
                self.assertEqual((result["both_correct"], result["both_incorrect"]), (7, 4))
                self.assertAlmostEqual(result["mcnemar_exact_two_sided_p"], binomial_two_sided(a_only, b_only))
        self.assertEqual(qb.mcnemar_exact([({"c": True}, {"c": False})] * 5, "c")["mcnemar_exact_two_sided_p"],
                         0.0625)


class RunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = MockServer()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.server.close()
        cls.tmp.cleanup()

    def setUp(self):
        self.server.behaviour = lambda index, item: "correct"
        self.server.delay = 0.0
        self.server.peak = self.server.requests = 0
        self.server.max_tokens_seen = set()

    def run_tasks(self, name, *extra):
        return run_main(qb, "--mode", "tasks", "--url", self.server.url, "--out", self.root / name, *extra)

    def test_mixed_outputs_are_counted_exactly(self):
        self.server.behaviour = lambda index, item: MIX[index % len(MIX)]
        status, summary, stderr = self.run_tasks("mixed")
        self.assertEqual(status, 1)  # request errors make the run incomplete
        self.assertEqual(self.server.requests, 300)  # one request per item, no retries
        self.assertEqual(self.server.max_tokens_seen, {qb.TASK_MAX_TOKENS})
        expected = {"completed": 0, "not_run": 0, "request_error": 0, "correct": 0, "strict": 0, "length": 0}
        for index, item in enumerate(ITEMS):
            row_status, lenient, strict, length = EXPECT[MIX[index % len(MIX)]]
            expected[row_status] += 1
            if row_status == "completed":
                expected["correct"] += lenient
                expected["strict"] += strict
                expected["length"] += length
        self.assertEqual(summary["n"], 300)
        self.assertEqual(summary["completed"], expected["completed"])
        self.assertEqual(summary["request_errors"], expected["request_error"])
        self.assertEqual(summary["not_run"], 0)
        self.assertEqual(summary["correct"], expected["correct"])
        self.assertEqual(summary["strict_correct"], expected["strict"])
        self.assertEqual(summary["length_finishes"], expected["length"])
        self.assertAlmostEqual(summary["accuracy_pct"], 100 * expected["correct"] / expected["completed"])
        self.assertEqual(sum(k["n"] for k in summary["per_kind"].values()), 300)
        self.assertIn("reasoning output", stderr)
        self.assertFalse(summary["truncation_ok"])
        self.assertIn("raise TASK_MAX_TOKENS", stderr)
        self.assertAlmostEqual(summary["accuracy_if_unrun_wrong_pct"], 100 * expected["correct"] / 300)
        saved = json.loads((self.root / "mixed" / "tasks.summary.json").read_text())
        self.assertEqual(sum(v is None for v in saved["item_results"].values()), expected["request_error"])
        self.assertEqual(set(saved["item_status"].values()), {"completed", "request_error"})
        rows = qb.read_jsonl(self.root / "mixed" / "tasks.jsonl")
        self.assertEqual([r["id"] for r in rows], [i["id"] for i in ITEMS])
        self.assertTrue(all(type(r.get("completion_tokens")) is int for r in rows if r["status"] == "completed"))

    def test_all_correct_run_and_concurrency(self):
        status, a, stderr = self.run_tasks("c1")
        self.assertEqual((status, stderr), (0, ""))
        self.assertEqual((a["completed"], a["correct"], a["strict_correct"]), (300, 300, 300))
        self.assertEqual(a["time_budget_seconds"], 900)
        self.assertTrue(a["truncation_ok"])
        self.assertEqual(a["completion_tokens"]["count"], 300)
        self.assertEqual(self.server.peak, 1)
        self.server.delay = 0.005
        status, b, _ = self.run_tasks("c4", "--concurrency", 4)
        self.assertEqual(status, 0)
        self.assertTrue(1 < self.server.peak <= 4)
        self.assertEqual(b["concurrency"], 4)
        self.assertEqual(b["dataset_sha256"], a["dataset_sha256"])
        rows = qb.read_jsonl(self.root / "c4" / "tasks.jsonl")
        self.assertEqual([r["id"] for r in rows], [i["id"] for i in ITEMS])
        status, cmp, _ = run_main(qb, "--compare", self.root / "c1" / "tasks.summary.json",
                                  self.root / "c4" / "tasks.summary.json")
        self.assertEqual(status, 0)
        self.assertEqual(cmp["lenient"]["mcnemar_exact_two_sided_p"], 1.0)
        self.assertEqual(cmp["warnings"], ["concurrency differs: 1 vs 4"])

    def test_budget_marks_unrun_items_not_errors(self):
        self.server.delay = 0.05
        status, summary, stderr = self.run_tasks("budget", "--budget-seconds", 1.0)
        self.assertEqual(status, 1)
        self.assertEqual(summary["n"], 300)
        self.assertEqual(summary["request_errors"], 0)
        self.assertGreater(summary["completed"], 5)
        self.assertGreater(summary["not_run"], 200)
        self.assertEqual(summary["completed"] + summary["not_run"], 300)
        self.assertEqual(summary["accuracy_pct"], 100.0)
        self.assertAlmostEqual(summary["accuracy_if_unrun_wrong_pct"], summary["coverage_pct"])
        self.assertAlmostEqual(summary["coverage_pct"], 100 * summary["completed"] / 300)
        self.assertIn("items not run", stderr)
        self.assertLess(summary["elapsed_seconds"], 2.0)

    def test_request_cut_by_budget_is_not_run(self):
        self.server.delay = 0.4
        status, summary, stderr = self.run_tasks("inflight", "--budget-seconds", 1.0)
        self.assertEqual(status, 1)
        self.assertEqual(summary["request_errors"], 0, stderr)
        self.assertEqual(summary["completed"], 2)
        self.assertEqual(summary["not_run"], 298)

    def test_paired_compare_uses_identical_completed_ids(self):
        status, _, _ = self.run_tasks("pa")
        self.assertEqual(status, 0)
        wrong = {i["id"] for i in ITEMS[:9]}
        failed = {i["id"] for i in ITEMS[9:14]}

        def behaviour(index, item):
            if item["id"] in failed:
                return "http500"
            if item["id"] in wrong:
                return "wrong"
            return "correct"
        self.server.behaviour = behaviour
        status, b, _ = self.run_tasks("pb")
        self.assertEqual((status, b["request_errors"], b["correct"]), (1, 5, 286))
        status, cmp, _ = run_main(qb, "--compare", self.root / "pa" / "tasks.summary.json",
                                  self.root / "pb" / "tasks.summary.json")
        self.assertEqual(status, 0)
        self.assertEqual((cmp["n"], cmp["paired_n"], cmp["unpaired"]), (300, 295, 5))
        self.assertEqual(cmp["b_excluded"], {"request_error": 5})
        self.assertEqual(cmp["a_excluded"], {})
        self.assertEqual((cmp["lenient"]["a_only_correct"], cmp["lenient"]["b_only_correct"]), (9, 0))
        self.assertAlmostEqual(cmp["lenient"]["mcnemar_exact_two_sided_p"], 2 / 2 ** 9)
        self.assertEqual(sum(k["paired_n"] for k in cmp["lenient_per_kind"].values()), 295)
        # Different datasets (or ID sets) are refused.
        bad = self.root / "bad.json"
        data = json.loads((self.root / "pb" / "tasks.summary.json").read_text())
        bad.write_text(json.dumps({**data, "dataset_sha256": "x"}))
        status, _, stderr = run_main(qb, "--compare", self.root / "pa" / "tasks.summary.json", bad)
        self.assertEqual(status, 1)
        self.assertIn("task datasets differ", stderr)
        dropped = dict(data["item_results"])
        dropped.pop(ITEMS[0]["id"])
        bad.write_text(json.dumps({**data, "item_results": dropped}))
        status, _, stderr = run_main(qb, "--compare", self.root / "pa" / "tasks.summary.json", bad)
        self.assertEqual(status, 1)


class RefCmpParityTests(unittest.TestCase):
    """ref and cmp output must match the pre-fix module exactly (except timing)."""

    def test_parity(self):
        old_path = ROOT / "out" / "qualbench.pre_tasksfix.py"
        if not old_path.exists():
            self.skipTest("pre-fix copy not present")
        old = load("qualbench_old", old_path)
        token_ids = list(range(21, 41))
        top = [{"token": f"token_id:{tid}", "logprob": -3.1} for tid in token_ids]

        def opener(request, timeout):
            payload = json.loads(request.data)
            if request.full_url.endswith("/chat/completions"):
                return io.BytesIO(json.dumps({"prompt_token_ids": [1, 2], "choices": [{
                    "finish_reason": "stop", "message": {"content": "21"}, "token_ids": [21],
                    "logprobs": {"content": [{**top[0], "top_logprobs": top}]}}]}).encode())
            ranked = {str(tid): {"rank": rank, "logprob": -3.1} for rank, tid in enumerate(token_ids, 1)}
            return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "prompt_token_ids": [1, 2, 21],
                                                       "prompt_logprobs": [None, {}, ranked]}]}).encode())

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = ROOT / "bench" / "prompts_smoke.jsonl"
            for mode in ("ref", "cmp"):
                extra = ("--ref", root / "ref-old" / "ref.jsonl") if mode == "cmp" else ()
                for module, tag in ((old, "old"), (qb, "new")):
                    with patch("urllib.request.urlopen", opener):
                        status, _, stderr = run_main(module, "--mode", mode, "--out", root / f"{mode}-{tag}",
                                                     "--prompts", prompts, *extra)
                    self.assertEqual((status, stderr), (0, ""))
                for ext in ("jsonl", "summary.json"):
                    before = (root / f"{mode}-old" / f"{mode}.{ext}").read_text()
                    after = (root / f"{mode}-new" / f"{mode}.{ext}").read_text()
                    if ext == "jsonl":
                        strip = lambda text: [{k: v for k, v in json.loads(line).items() if k != "seconds"}
                                              for line in text.splitlines()]
                    else:
                        strip = lambda text: {k: v for k, v in json.loads(text).items() if k != "elapsed_seconds"}
                    self.assertEqual(strip(before), strip(after))


if __name__ == "__main__":
    unittest.main()
