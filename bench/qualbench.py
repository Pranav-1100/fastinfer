"""Measure Qwen4-35B-A3B serving drift against a strict-BF16 reference.

Each mode writes OUT/<mode>.jsonl and OUT/<mode>.summary.json. Use the same
tokenizer, chat template, generation config and raw logprob mode on both
servers. Start from a warmed server. Ref and cmp requests are serial to avoid
batching effects. Their cap is 512 output tokens; the added prompts use shorter
caps. Tasks default to serial and support --concurrency. Use --compare with
two tasks.summary.json files to compare the same seeded items.

Tasks mode (fixed 2026-12-11): every
prompt asks for brief working and a final line "ANSWER: <value>". One request
per item with a 1536-token cap (no retry: a greedy retry only regenerates the
same prefix); the summary flags truncation above 3%. Items the time budget never reached are reported as not_run,
request failures as request_errors; accuracy uses completed items only and
--compare pairs identical item IDs completed in both runs. Greedy output can
differ slightly between concurrency levels (batch-dependent kernels), so
compare runs made at the same --concurrency.

vLLM API: UNVERIFIED on 0.35.0rc1.dev647+g32f238dfd. The relevant paths in
ref_repos/vllm at 32f238dfd are vllm/entrypoints/openai/completion/protocol.py
(CompletionRequest.to_sampling_params) and completion/serving.py
(OpenAIServingCompletion), under the same openai directory. The partial
checkout lacks those blobs. The published v0.34.0 source confirms the
non-streaming request field and choices[0].prompt_logprobs response:
https://docs.vllm.ai/en/v0.34.0/api/vllm/entrypoints/openai/completion/protocol/
https://docs.vllm.ai/en/v0.34.0/api/vllm/entrypoints/openai/completion/serving/
The chat protocol/serving paths at that version also support return_token_ids
and return_tokens_as_token_ids. The script checks response shapes and IDs.
The server must allow 20 logprobs and fit the rendered prompt plus the
continuation and one extra token in its context window.

Teacher scoring uses candidate prefill, while reference logprobs come from
greedy generation. Kernel/path differences can contribute to KL, and prefill
can miss drift specific to reading quantized KV during decode. Free-run
divergence measures the actual decode path. No quality threshold is imposed.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import date, timedelta
import hashlib
import http.client
import io
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request

# Match bench/fastbench.py, including the default seed.
GREEDY = {
    "temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
    "presence_penalty": 0.0, "frequency_penalty": 0.0, "repetition_penalty": 1.0,
}
TEMPLATE = {"reasoning_effort": "off"}
SEED = 0
TOP_K = 20
SCHEMA_VERSION = 1
API_STATUS = "UNVERIFIED on vLLM 0.35.0rc1.dev647+g32f238dfd"
KL_ESTIMATOR = (
    "Natural-log KL on the union of both top-20 token-ID sets plus OTHER. "
    "Use exp(logprob) wherever observed, including the candidate's forced-token "
    "score if the token is in the union. For each side assign every missing "
    "union token min(kth probability, residual mass/(missing count + 1)). "
    "Assign remaining mass to OTHER, then add 1e-12 to every bin and normalize. "
    "This is an imputed, coarsened KL estimate."
)
SCORING_PATH = (
    "Reference generation versus candidate teacher-forced prefill. "
    "Free-run compares decode paths and can expose decode-only FP8 KV effects."
)

EXTRA_PROMPTS = {
    "prose": (
        "Describe a train station just before sunrise in 80 words. Use sound and smell.",
        "Write a short fable about a crow that keeps a calendar.",
        "Write a museum label for a rusted key found beneath a cinema.",
        "Tell a story in five sentences that begins with a receipt and ends on a ferry.",
        "Write a warm, concise wedding toast for two people who met at a chess club.",
        "Write a short bilingual announcement in Spanish and English about a park cleanup.",
        "Describe the same kitchen from the perspective of a chef and a house cat.",
        "Write an eight-line poem about a power outage without using the word dark.",
    ),
    "chat": (
        "Help me politely decline a weekend invitation without giving a reason.",
        "Explain in plain language why a metal spoon feels colder than a wooden one.",
        "I have fifteen minutes to check a used bicycle before buying it. What should I check?",
        "Give me three ways to remember names when I meet a group of people.",
        "My roommate plays music late at night. Draft a two-sentence conversation opener.",
        "Explain the difference between a backup and a sync folder, with one example.",
        "Suggest a rainy afternoon plan for a family with a four-year-old and no car.",
        "Troubleshoot why a sourdough loaf might be dense. Ask at most one question.",
    ),
    "code": (
        "Write a Python function to group strings by anagram, preserving input order within groups.",
        "Write a SQLite query returning each customer and the date of their first paid invoice.",
        "Write JavaScript to debounce a function with a resettable timer. Return only code.",
        "Implement balanced bracket checking in Python for (), [] and {}. Return only code.",
        "Write a POSIX awk command to count occurrences of each first field in a TSV.",
        "Write a Rust function that sums the positive i64 values in a slice.",
        "Write a recursive SQL query for all descendants of node 7 in edges(parent, child).",
        "Write a Python generator yielding batches from an iterable, including the last short batch.",
    ),
    "math": (
        "A $240 bill goes up by 20%, then down by 25%. Show the final amount and one line of working.",
        "Find the least positive integer congruent to 3 modulo 7 and 4 modulo 9.",
        "Two fair six-sided dice are rolled. What is the chance their sum is at least 10?",
        "Mix 2 liters of 15% saline with 3 liters of 5% saline. Find the new concentration.",
        "A staircase has five steps. How many ways can you climb using strides of one or two?",
        "A tap fills a tank in 12 minutes and a drain empties it in 30. When will both fill it?",
        "Find the slope of the line perpendicular to the line through (-2, 1) and (4, 5).",
        "Find the smallest positive square divisible by both 18 and 24. Show two steps.",
    ),
    "json": (
        "Return JSON only with stop and delay_minutes from: Oak Street, delayed by 12 minutes.",
        'Return a JSON object with fields city, low_c and high_c for "Oslo: -8 to -2 C".',
        "Return a JSON array of three objects with a unique id and a boolean enabled field.",
        "Extract speaker, time_local and rooms (array): Mina at 14:05, rooms B2 and B4.",
        "Return nested JSON with user.name and user.active for a disabled account named Lian.",
        "Convert this stock list to a JSON object mapping SKU to quantity: R12=0, Z39=17, T4=2.",
        "Return JSON with title and tags from 'Blue Hour [music, ambient]'. Keep tag order.",
        "Represent a 204 HTTP response as JSON with status (integer) and body (null).",
    ),
}


class BenchError(ValueError):
    """An input, deadline, or API contract failure."""


class BudgetExhausted(BenchError):
    """The run's wall-time budget ran out."""


def check(condition, message):
    if not condition:
        raise BenchError(message)


def read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as infile:
        for line_no, line in enumerate(infile, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                    check(isinstance(row, dict), "expected a JSON object")
                except ValueError as exc:
                    raise BenchError(f"{path}:{line_no}: {exc}") from exc
                rows.append(row)
    check(rows, f"{path} has no rows")
    return rows


def quality_prompts(path):
    smoke = read_jsonl(path)
    extra = [
        {"id": f"extra-{kind}-{i:02d}", "kind": kind, "prompt": prompt,
         "max_tokens": 160 if kind == "code" else 128}
        for kind, prompts in EXTRA_PROMPTS.items()
        for i, prompt in enumerate(prompts, 1)
    ]
    items = []
    ids = set()
    for row in smoke + extra:
        item = {key: row.get(key) for key in ("id", "kind", "prompt", "max_tokens")}
        check(all(isinstance(item[key], str) and item[key].strip()
                  for key in ("id", "kind", "prompt")), "invalid prompt row")
        check(type(item["max_tokens"]) is int and 1 <= item["max_tokens"] <= 512,
              f"{item['id']}: max_tokens must be 1–512")
        check(item["id"] not in ids, f"duplicate prompt ID {item['id']}")
        ids.add(item["id"])
        items.append(item)
    return items


TASK_VARIANTS = 10
# One request per item. Run17 (old "return only" prompts) showed 68% of answers
# above 128 tokens and 29% above 256, and the 256-token code traces were about
# 40% done (full length ~650). 1536 covers that tail; only long answers pay for it.
TASK_MAX_TOKENS = 1536
TASK_TRUNCATION_TARGET_PCT = 3.0
# Default budget = TASK_BUDGET_BASE + TASK_SECONDS_PER_ITEM * n / C**0.75 seconds
# (900 s for 300 items at C=1). Callers must allow budget + ~30 s.
TASK_BUDGET_BASE = 60
TASK_SECONDS_PER_ITEM = 2.8
TASK_INT_FORMAT = ("\n\nKeep any working brief (a few short lines at most). End your reply with a final "
                   "line of the form ANSWER: <integer>, using only digits and an optional leading "
                   "minus sign (no units, commas or other text).")
TASK_FORMATS = {
    "arithmetic": TASK_INT_FORMAT, "conversion": TASK_INT_FORMAT, "lists": TASK_INT_FORMAT,
    "code": TASK_INT_FORMAT,
    "calendar": ("\n\nKeep any working brief (a few short lines at most). End your reply with a final "
                 "line of the form ANSWER: YYYY-MM-DD."),
    "extraction": ("\n\nKeep any working brief. End your reply with a final line of the form "
                   "ANSWER: <json>, where <json> is the requested JSON object written on that one line."),
}


def default_task_budget(n, concurrency):
    return round(TASK_BUDGET_BASE + TASK_SECONDS_PER_ITEM * n / concurrency ** 0.75, 1)


def arithmetic_tasks(rng):
    for _ in range(TASK_VARIANTS):
        a, b, c, d = (rng.randint(13, 89) for _ in range(4))
        batches = rng.randint(7, 15)
        clearance = rng.randint(2, a//3)
        percent = rng.choice((5, 10, 15, 20, 25, 30, 35))
        yield (
            f"A store orders {a} boxes of {b} pens and {c} boxes of {d} pens. "
            f"It keeps {a+c} pens and divides the rest among {batches} classrooms, "
            "giving each the same whole number. How many pens are left over?",
            (a*b + c*d - a - c) % batches,
        )
        yield (
            f"A shop buys {a} chairs for ${20*b} each. It sells all but {clearance} at "
            f"${20*(b+c)} each and sells the remaining chairs at {percent}% off that selling price. "
            f"It pays ${d*10} for shipping. What is its profit in dollars?",
            (a-clearance)*20*(b+c) + clearance*20*(b+c)*(100-percent)//100 - a*20*b - d*10,
        )
        yield (
            f"One machine makes {a} parts per hour for {batches} hours, but {b} of its parts fail "
            f"inspection. A second makes {c} per hour for {batches+2} hours, and {d} of its parts fail. "
            "How many parts pass inspection in total?",
            a*batches - b + c*(batches+2) - d,
        )
        yield (
            f"A warehouse ships {a} pallets of {b} jars and {c} pallets of {d} jars. "
            f"Of the jars shipped, {a+c+1} break. What is the minimum number of boxes of capacity {batches} jars "
            "are needed to pack all the intact jars?",
            (a*b + c*d - a - c - 1 + batches - 1) // batches,
        )
        yield (
            f"A tanker contains {a*200+b} liters. It drains at {c} liters per minute for "
            f"{batches} minutes, then refills at {d} liters per minute for {batches+3} minutes. "
            "What is the most whole liters it can give each of 7 tanks if each receives the same amount?",
            (a*200 + b - c*batches + d*(batches+3)) // 7,
        )


def calendar_tasks(rng):
    leap_cases = (1900, 1996, 1999, 2000, 2004, 2024, 2025, 2028, 2030, 2100)
    for year, business_year, rehearsal_year, weekday_year, trial_year in zip(
        rng.sample(leap_cases, TASK_VARIANTS),
        rng.sample(range(2001, 2100), TASK_VARIANTS),
        rng.sample(range(1990, 2100), TASK_VARIANTS),
        rng.sample(range(2000, 2100), TASK_VARIANTS),
        rng.sample(range(1990, 2100), TASK_VARIANTS),
    ):
        first = date(year, 2, rng.randint(20, 28))
        days = rng.randint(8, 21)
        yield (
            f"A shipment leaves on {first.isoformat()} and arrives {days} calendar days later. "
            f"Inspection takes another {days//2} calendar days. On what date does inspection end?",
            (first + timedelta(days=days + days//2)).isoformat(),
        )

        first = date(business_year, rng.randint(1, 12), rng.randint(20, 28))
        days = rng.randint(9, 19)
        end = first
        for _ in range(days):
            end += timedelta(days=1)
            while end.weekday() >= 5:
                end += timedelta(days=1)
        yield (
            f"What date is {days} business days after {first.isoformat()}? "
            "Count Monday through Friday, ignore holidays, and exclude the starting date.",
            end.isoformat(),
        )

        end = date(rehearsal_year, 1, rng.randint(1, 20))
        weeks, extra = rng.randint(3, 12), rng.randint(1, 6)
        yield (
            f"The final meeting is on {end.isoformat()}. The rehearsal is {weeks} weeks before "
            f"the meeting, and setup is {extra} calendar days before the rehearsal. When is setup?",
            (end - timedelta(weeks=weeks, days=extra)).isoformat(),
        )

        first = date(weekday_year, rng.randint(1, 12), rng.randint(1, 28))
        weekday = rng.randrange(7)
        day_name = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")[weekday]
        occurrence = rng.randint(2, 5)
        delta = (weekday - first.weekday() - 1) % 7 + 1
        yield (
            f"What is the date of the {occurrence}{('nd', 'rd', 'th', 'th')[occurrence-2]} "
            f"{day_name} strictly after {first.isoformat()}?",
            (first + timedelta(days=delta, weeks=occurrence-1)).isoformat(),
        )

        start = date(trial_year, rng.randint(1, 12), 1)
        months, days = rng.randint(4, 22), rng.randint(31, 96)
        year_delta, month = divmod(start.month - 1 + months, 12)
        yield (
            f"A trial starts on {start.isoformat()}. Advance {months} calendar months, keeping "
            f"the day of month, then subtract {days} calendar days. What date is that?",
            (date(start.year + year_delta, month + 1, 1) - timedelta(days=days)).isoformat(),
        )


def conversion_tasks(rng):
    for _ in range(TASK_VARIANTS):
        a, b, c, d = (rng.randint(13, 89) for _ in range(4))
        yield (
            f"A truck carries {a} crates weighing {b} kg and {c*125} g each. It unloads {d//8} "
            "crates. How many grams of cargo remain?",
            (a-d//8)*(1000*b + 125*c),
        )
        yield (
            f"A machine is scheduled for {a} hours and {b} minutes on day one, and {c} minutes and {d} "
            f"seconds on day two. It was idle for {a+b} seconds during those scheduled periods. "
            "How many seconds did it actually run?",
            a*3600 + (b+c)*60 + d - a - b,
        )
        yield (
            f"A relay uses {a} segments of {b} m and {c} cm each. The last {d//8} segments "
            f"are each shortened by {d} cm. What is the total length in centimeters?",
            a*(b*100+c) - (d//8)*d,
        )
        yield (
            f"A tank holds {a}.{b:02d} liters of solution. Add {c*125} mL, then fill {d} bottles "
            "with 75 mL each. How many milliliters are left in the tank?",
            a*1000 + b*10 + c*125 - d*75,
        )
        yield (
            f"A rectangle is {a} cm by {b} cm. A {c//3} mm by {d//3} mm rectangle is cut "
            "from it. What is the remaining area in square millimeters?",
            a*b*100 - (c//3)*(d//3),
        )


def list_tasks(rng):
    for _ in range(TASK_VARIANTS):
        for variant in range(5):
            distinct = rng.sample(range(-12, 19), 12)
            values = distinct + rng.choices(distinct, k=9)
            rng.shuffle(values)
            k = rng.randint(4, 8)
            divisor = rng.choice((2, 3, 4))
            if variant == 0:
                question = f"Sort descending, keeping duplicates. Sum the entries at positions {k} through {k+4} inclusive (1-based)."
                answer = sum(sorted(values, reverse=True)[k-1:k+4])
            elif variant == 1:
                question = f"How many distinct values appear exactly twice and are not divisible by {divisor}?"
                answer = sum(values.count(x) == 2 and x % divisor != 0 for x in set(values))
            elif variant == 2:
                question = f"How many adjacent pairs have a strictly increasing step and a sum divisible by {divisor}? Count overlapping pairs."
                answer = sum(x < y and (x+y) % divisor == 0 for x, y in zip(values, values[1:]))
            elif variant == 3:
                question = f"Remove duplicates and sort by ascending absolute value, with the smaller number first on ties. What is entry {k} (1-based)?"
                answer = sorted(set(values), key=lambda x: (abs(x), x))[k-1]
            else:
                question = (f"Split after entry {k} (1-based). "
                            "How many distinct values occur in both resulting lists?")
                answer = len(set(values[:k]) & set(values[k:]))
            yield f"List: {values}\n{question}", answer


def code_tasks(rng):
    for _ in range(TASK_VARIANTS):
        values = [rng.randint(-9, 14) for _ in range(9)]
        k = rng.randint(2, 5)
        snippets = (
            f"s = 0\nfor i, x in enumerate({values}):\n"
            f"    if (i + x) % {k} == 0:\n        s -= x\n    else:\n        s += i\nprint(s)",
            f"a = {values}\nb = a\na[1:{k+2}] = a[-2:]\n"
            f"b.pop({k-1})\nprint(sum(a[::2]) - sum(b[1::2]))",
            f"a = {values}\nd = {{}}\nfor x in a:\n"
            f"    r = x % {k}\n    d[r] = d.get(r, 0) - x\n"
            "print(sum(i * x for i, x in enumerate(d.values(), 1)))",
            f"a = {values}\nb = sorted(a, key=lambda x: (x % {k}, -x))\n"
            f"print(sum(b[1:{k+4}:2]) - b[-2])",
            f"a = {values}\ns = 0\nfor i in range(1, len(a)):\n"
            f"    a[i] += a[i - 1] % {k}\n    if a[i] > a[i - 1]:\n        s += a[i]\nprint(s)",
        )
        for snippet in snippets:
            # Snippets are fixed templates filled only with generated integers.
            output = io.StringIO()
            with redirect_stdout(output):
                exec(snippet, {})
            yield f"What integer does this Python 3 code print?\n```python\n{snippet}\n```", int(output.getvalue())


def extraction_tasks(rng):
    for i in range(5 * TASK_VARIANTS):
        site, other_site = rng.sample(("LG", "KM", "DX", "PS", "TC"), 2)
        batch, other_batch = rng.sample(range(10, 40), 2)
        old_revision, new_revision = sorted(rng.sample(range(1, 10), 2))
        records = []
        codes = rng.sample(range(100, 999), 8)
        keys = ((site, batch, old_revision), (site, batch, new_revision),
                (site, other_batch, new_revision + 1), (other_site, batch, new_revision + 1))
        for j, (location, shipment, revision) in enumerate(keys):
            route = {"code": codes[2*j], "stops": rng.sample(range(1, 40), 4)}
            backup = {"code": codes[2*j+1], "stops": rng.sample(range(1, 40), 4)}
            records.append({"site": location, "batch": shipment, "revision": revision,
                            "plan": {"main": route, "backup": backup},
                            "audit": {"hold": bool(rng.getrandbits(1)),
                                      "ticket": None if (i+j) % 3 == 0 else f"T{rng.randint(100, 999)}"}})
        newest = rng.choice((True, False))
        target = records[int(newest)]
        rng.shuffle(records)
        leg = rng.choice(("main", "backup"))
        first, second = rng.sample(range(4), 2)
        route = target["plan"][leg]
        prompt = (
            f"Among records with site {site} and batch {batch}, select the one with the "
            f"{'highest' if newest else 'lowest'} revision. From plan.{leg}, copy code and "
            f"stops {first+1} and {second+1} (1-based) in that order. "
            'The answer is a JSON object shaped {"route":{"code":integer,"stops":[integer,integer]},'
            '"audit":{"hold":boolean,"ticket":string or null}}, copying audit from the same record.\n'
            "Records: " + json.dumps(records, separators=(",", ":"))
        )
        yield prompt, {"route": {"code": route["code"], "stops": [route["stops"][first], route["stops"][second]]},
                       "audit": target["audit"]}


def task_items(seed):
    rng = random.Random(seed)
    items = []
    # The RNG draw order is unchanged from the run17 version, so item values match it.
    for kind, generate in (
        ("arithmetic", arithmetic_tasks), ("calendar", calendar_tasks),
        ("conversion", conversion_tasks), ("lists", list_tasks),
        ("code", code_tasks), ("extraction", extraction_tasks),
    ):
        for i, (prompt, answer) in enumerate(generate(rng), 1):
            items.append({"id": f"{kind}-{i:03d}", "kind": kind, "max_tokens": TASK_MAX_TOKENS,
                          "prompt": prompt + TASK_FORMATS[kind], "answer": answer})
    rng.shuffle(items)
    return items


def unique_keys(pairs):
    result = dict(pairs)
    check(len(pairs) == len(result), "duplicate JSON keys")
    return result


FENCE = re.compile(r"```[A-Za-z0-9_-]*[ \t]*\n?(.*?)\n?```", re.S)
ISO_DATE = re.compile(r"(?<![0-9])([0-9]{4})-([0-9]{1,2})-([0-9]{1,2})(?![0-9])")
INTEGER = re.compile(r"-?[0-9]+")
NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")
SPACED_THOUSANDS = re.compile(r"(?<![0-9.])(?<![0-9][ \u00a0\u2009\u202f])([0-9]{1,3})((?:[ \u00a0\u2009\u202f][0-9]{3})+)(?![0-9])")
# "ANSWER:", "Answer:", "**Final answer:**", "`ANSWER: 42`" and similar markers.
ANSWER_MARK = re.compile(r"(?i)\banswer\b[ \t*_`]*[:\uff1a][ \t]*")
STRICT_LINE = re.compile(r"ANSWER: (\S(?:.*\S)?)")


def task_body(text):
    """Strip one enclosing code fence."""
    body = text.strip()
    match = FENCE.fullmatch(body)
    return match[1].strip() if match else body


def normalize_number_text(text):
    text = re.sub(r"(?<=[0-9]),(?=[0-9]{3}(?![0-9]))", "", text)  # 1,234 -> 1234
    text = SPACED_THOUSANDS.sub(lambda m: m[1] + re.sub(r"[^0-9]", "", m[2]), text)  # 134 878 -> 134878
    return text.replace("\u2212", "-").replace("$", "").replace("*", "").replace("`", "")


def json_objects(text):
    """Every top-level JSON object decodable from text, left to right."""
    decoder = json.JSONDecoder(object_pairs_hook=unique_keys)
    found, i = [], text.find("{")
    while i >= 0:
        try:
            value, end = decoder.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(value, dict):
            found.append(value)
        i = text.find("{", end)
    return found


def parse_value(kind, answer, text, last):
    """Parse one answer of the item's type from text; last picks the final candidate."""
    if type(answer) is int:
        numbers = NUMBER.findall(normalize_number_text(text))
        if not numbers:
            return None
        number = numbers[-1 if last else 0]
        if "." not in number:
            return int(number)
        value = float(number)  # "2043.28" is not the integer 2043; "2043.0" is.
        return int(value) if value.is_integer() else value
    if kind == "calendar":
        dates = ISO_DATE.findall(text)
        if not dates:
            return None
        y, m, d = dates[-1 if last else 0]
        return f"{y}-{int(m):02d}-{int(d):02d}"
    objects = json_objects(text)
    return objects[-1 if last else 0] if objects else None


def parse_task_answer(item, text):
    """Return (parsed value or None, whether an ANSWER marker was found).

    Lenient: use the value after the last ANSWER marker (the rest of the reply
    if that line is empty); without a marker, the last value of the right type.
    """
    answer, kind = item["answer"], item["kind"]
    marks = list(ANSWER_MARK.finditer(text))
    if marks:
        tail = text[marks[-1].end():]
        line = tail.split("\n", 1)[0]
        value_text = line if line.strip(" \t*_`.") else tail
        fenced = FENCE.search(value_text)
        if fenced and type(answer) is not int and kind != "calendar":
            value_text = fenced[1]
        value = parse_value(kind, answer, value_text, last=False)
        if value is not None:
            return value, True
    return parse_value(kind, answer, task_body(text), last=True), bool(marks)


def same_answer(item, value):
    if value is None:
        return False
    if type(item["answer"]) is int or item["kind"] == "calendar":
        return value == item["answer"]
    # Canonical JSON ignores object key order and preserves value types.
    return json.dumps(value, sort_keys=True) == json.dumps(item["answer"], sort_keys=True)


def strict_value(item, text):
    """Strict: the last non-empty line is exactly 'ANSWER: <canonical value>'."""
    lines = [line for line in text.strip().splitlines() if line.strip()]
    match = STRICT_LINE.fullmatch(lines[-1].strip()) if lines else None
    if not match:
        return None
    value = match[1]
    if type(item["answer"]) is int:
        return int(value) if INTEGER.fullmatch(value) else None
    if item["kind"] == "calendar":
        return value if re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) else None
    try:
        parsed = json.loads(value, object_pairs_hook=unique_keys)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def score_task(item, text, strict=False):
    """Lenient: value after the last ANSWER marker, else the last typed value. Strict: exact final line."""
    try:
        if strict:
            return same_answer(item, strict_value(item, text))
        return same_answer(item, parse_task_answer(item, text)[0])
    except (ValueError, TypeError):
        return False


class Client:
    def __init__(self, args, deadline):
        self.base = args.url.rstrip("/")
        if not self.base.endswith("/v1"):
            self.base += "/v1"
        self.headers = {"Content-Type": "application/json"}
        if os.environ.get("OPENAI_API_KEY"):
            self.headers["Authorization"] = "Bearer " + os.environ["OPENAI_API_KEY"]
        self.model = args.model
        self.perence = args.perence
        self.teacher_distributions = getattr(args, "teacher_distributions", False)
        self.timeout = args.timeout
        self.deadline = deadline

    def remaining(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise BudgetExhausted("run time budget exhausted")
        return remaining

    def post(self, route, **payload):
        url = self.base + route
        payload.update(GREEDY, model=self.model, seed=SEED, stream=False)
        if self.perence:
            payload["top_k"] = 0  # Perence uses an unsigned field and treats zero as disabled.
        request = urllib.request.Request(url, json.dumps(payload).encode(), self.headers)
        try:
            with urllib.request.urlopen(request, timeout=min(self.timeout, self.remaining())) as res:
                body = bytearray()
                while chunk := res.read1(65536):
                    self.remaining()
                    body.extend(chunk)
                    check(len(body) <= 32 * 1024 * 1024, f"{route}: response exceeds 32 MiB")
                self.remaining()
        except urllib.error.HTTPError as exc:
            with exc:
                detail = exc.read1(2048).decode(errors="replace")
            raise BenchError(f"{route}: HTTP {exc.code}: {detail}") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise BenchError(f"{route}: {exc}") from exc
        try:
            response = json.loads(body)
        except ValueError as exc:
            raise BenchError(f"{route}: invalid JSON response") from exc
        check(isinstance(response, dict), f"{route}: expected a JSON object")
        check(not response.get("error") and response.get("object") != "error",
              f"{route}: server error: {str(response.get('error', response))[:400]}")
        choices = response.get("choices")
        check(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict),
              f"{route}: expected one choice")
        return response, choices[0]

    def chat(self, item, *, token_ids=False, logprobs=False, usage=None):
        options = {}
        if token_ids:
            options["return_token_ids"] = True
        if logprobs:
            options.update(logprobs=True, top_logprobs=TOP_K, return_tokens_as_token_ids=True)
        response, choice = self.post(
            "/chat/completions", messages=[{"role": "user", "content": item["prompt"]}],
            max_tokens=item["max_tokens"], chat_template_kwargs=TEMPLATE, **options,
        )
        if usage is not None and isinstance(response.get("usage"), dict):
            usage.update(response["usage"])
        finish = choice.get("finish_reason")
        check(finish in ("stop", "length"), f"unexpected chat finish_reason: {finish!r}")
        message = choice.get("message")
        check(isinstance(message, dict), "missing chat message")
        content = message.get("content")
        check(content is None or isinstance(content, str), "expected text chat content")
        text = content or ""
        reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
        check(isinstance(reasoning, str) and not reasoning.strip()
              and not re.search(r"</?think>", text), "reasoning output with reasoning_effort=off")
        row = {"text": text, "finish_reason": finish}
        if token_ids:
            prompt_ids = validate_ids(response.get("prompt_token_ids"), "chat prompt_token_ids")
            ids = validate_ids(choice.get("token_ids"), "chat token_ids", allow_empty=True)
            usage = response.get("usage") or {}
            check(usage.get("prompt_tokens", len(prompt_ids)) == len(prompt_ids)
                  and usage.get("completion_tokens", len(ids)) == len(ids), "chat token IDs disagree with usage")
            check(len(ids) <= item["max_tokens"], "chat exceeded max_tokens")
            row.update(prompt_token_ids=prompt_ids, token_ids=ids)
            if logprobs:
                row["logprobs"] = chat_logprobs(choice, ids)
        return row

    def teacher(self, prompt_ids, completion_ids):
        combined = prompt_ids + completion_ids
        _, choice = self.post(
            "/completions", prompt=combined, max_tokens=1, prompt_logprobs=TOP_K,
            return_token_ids=True, add_special_tokens=False,
        )
        check(choice.get("finish_reason") in ("stop", "length"), "teacher request did not finish")
        echoed_ids = validate_ids(choice.get("prompt_token_ids"), "teacher prompt_token_ids")
        check(echoed_ids == combined, "teacher prompt token IDs differ from the request")
        logprobs = choice.get("prompt_logprobs")
        check(isinstance(logprobs, list) and len(logprobs) == len(combined)
              and logprobs[0] is None,
              "expected prompt_logprobs aligned to prompt IDs, with a null first position")
        return logprobs[len(prompt_ids):]


def validate_ids(ids, label, *, allow_empty=False):
    check(isinstance(ids, list) and (allow_empty or ids)
          and all(type(tid) is int and tid >= 0 for tid in ids),
          f"invalid or missing {label}; requires vLLM return_token_ids")
    return ids


def validate_lp(value):
    check(type(value) in (int, float) and math.isfinite(value) and value <= 1e-6,
          f"invalid log probability: {value!r}")
    return value


def chat_token(entry):
    match = re.fullmatch(r"token_id:([0-9]+)", entry.get("token", ""))
    check(match is not None, "chat logprobs require vLLM return_tokens_as_token_ids")
    return int(match[1]), validate_lp(entry.get("logprob"))


def top_map(pairs):
    top = dict(pairs)
    check(len(pairs) == len(top) == TOP_K, f"expected {TOP_K} distinct top logprobs")
    check(math.fsum(math.exp(lp) for lp in top.values()) <= 1.0001,
          "top logprobs sum to more than one")
    return top


def chat_logprobs(choice, ids):
    entries = (choice.get("logprobs") or {}).get("content")
    check(isinstance(entries, list) and len(entries) == len(ids),
          "chat logprobs count differs from completion token count")
    result = []
    for tid, entry in zip(ids, entries):
        actual, lp = chat_token(entry)
        check(actual == tid, "chat logprobs token ID differs from completion token ID")
        top = top_map([chat_token(alt) for alt in entry["top_logprobs"]])
        validate_greedy_logprob(top, tid, lp)
        result.append({"sampled_logprob": lp, "top_logprobs": top})
    return result


def validate_greedy_logprob(top, tid, lp):
    # vLLM's chat renderer can put the sampled token before the actual top-k.
    check(tid in top and abs(top[tid] - lp) <= 1e-6 and max(top.values()) <= lp + 1e-6,
          "sampled token is not a top-1 token in reference logprobs; check server generation config")


def teacher_position(entries, forced):
    check(isinstance(entries, dict), "missing teacher logprobs for a completion position")
    ranked = []
    for key, entry in entries.items():
        tid = int(key)
        check(tid >= 0 and str(tid) == key, "invalid teacher logprob token ID")
        rank = entry.get("rank")
        check(type(rank) is int and rank >= 1, "missing/invalid teacher logprob rank")
        ranked.append((rank, tid, validate_lp(entry.get("logprob"))))
    forced_lp = next((lp for _, tid, lp in ranked if tid == forced), None)
    check(forced_lp is not None, "teacher response omitted the forced token")
    # An extra forced token can have a rank tied with a true top-k entry.
    if len(ranked) == TOP_K + 1:
        ranked = [row for row in ranked if row[1] != forced]
    ranked.sort()
    check([rank for rank, _, _ in ranked] == list(range(1, TOP_K + 1)),
          "teacher response lacks ranks 1 through 20")
    return ranked[0][1], top_map([(tid, lp) for _, tid, lp in ranked]), forced_lp


def kl_estimate(ref_top, cand_top, forced_id, forced_lp):
    union = sorted(ref_top.keys() | cand_top.keys())

    def probabilities(top, known):
        observed = {tid: math.exp(lp) for tid, lp in known.items()}
        residual = 1.0 - math.fsum(observed.values())
        check(residual >= -1e-4, "observed logprobs exceed unit mass")
        residual = max(0.0, residual)
        missing = len(union) - len(observed)
        fill = min(math.exp(min(top.values())), residual / (missing + 1))
        bins = [observed.get(tid, fill) + 1e-12 for tid in union]
        bins.append(max(0.0, residual - missing * fill) + 1e-12)
        total = math.fsum(bins)
        return [value / total for value in bins]

    cand_known = dict(cand_top)
    if forced_id in ref_top:
        cand_known[forced_id] = forced_lp
    ref = probabilities(ref_top, ref_top)
    cand = probabilities(cand_top, cand_known)
    return max(0.0, math.fsum(p * (math.log(p) - math.log(q)) for p, q in zip(ref, cand)))


def load_reference(path, items):
    rows = read_jsonl(path)
    by_id = {row["id"]: row for row in rows}
    check(len(by_id) == len(rows) and by_id.keys() == {item["id"] for item in items},
          "reference prompt coverage differs from current prompt set, or IDs are duplicated")
    usable = {}
    for item in items:
        row = by_id[item["id"]]
        if row.get("error"):
            print(f"{item['id']}: skipped, reference row failed: {row['error']}", file=sys.stderr)
            continue
        usable[item["id"]] = row
        check(row.get("schema_version") == SCHEMA_VERSION, f"{item['id']}: incompatible reference row")
        check(row.get("finish_reason") in ("stop", "length"), f"{item['id']}: invalid reference finish")
        check(all(row.get(key) == value for key, value in item.items())
              and row.get("greedy") == GREEDY and row.get("seed") == SEED
              and row.get("chat_template_kwargs") == TEMPLATE,
              f"{item['id']}: reference prompt or sampling settings changed")
        validate_ids(row.get("prompt_token_ids"), "reference prompt_token_ids")
        ids = validate_ids(row.get("token_ids"), "reference token_ids")
        entries = row.get("logprobs")
        check(len(ids) <= item["max_tokens"] and isinstance(entries, list) and len(entries) == len(ids),
              f"{item['id']}: reference token/logprobs count mismatch")
        for tid, entry in zip(ids, entries):
            pairs = [(int(key), validate_lp(lp)) for key, lp in entry["top_logprobs"].items()]
            check(all(token_id >= 0 for token_id, _ in pairs), "invalid reference logprob token ID")
            entry["top_logprobs"] = top_map(pairs)
            lp = validate_lp(entry.get("sampled_logprob"))
            validate_greedy_logprob(entry["top_logprobs"], tid, lp)
    check(usable, "no usable reference rows")
    return usable


def compare(client, item, ref, *, teacher_distributions=False):
    candidate = client.chat(item, token_ids=True)
    prompt_ids = ref["prompt_token_ids"]
    check(candidate["prompt_token_ids"] == prompt_ids, "candidate chat prompt IDs differ from reference")
    ref_ids, cand_ids = ref["token_ids"], candidate["token_ids"]
    divergence = next((i for i, (r, c) in enumerate(zip(ref_ids, cand_ids)) if r != c), None)
    if divergence is None and len(ref_ids) != len(cand_ids):
        divergence = min(len(ref_ids), len(cand_ids))

    teacher = client.teacher(prompt_ids, ref_ids)
    positions = []
    for i, (tid, entry, forced_entry) in enumerate(zip(ref_ids, ref["logprobs"], teacher)):
        try:
            top1, cand_top, cand_lp = teacher_position(forced_entry, tid)
            ref_lp = entry["sampled_logprob"]
            kl = kl_estimate(entry["top_logprobs"], cand_top, tid, cand_lp)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise BenchError(f"teacher position {i}: {exc}") from exc
        positions.append({
            "position": i, "ref_token_id": tid, "candidate_top1_token_id": top1,
            "top1_agreement": top1 == tid, "kl_nats": kl,
            "ref_logprob": ref_lp, "candidate_ref_token_logprob": cand_lp,
            "logprob_delta": cand_lp - ref_lp,
        })
        if teacher_distributions:
            positions[-1]["candidate_top_logprobs"] = cand_top
    return {
        "first_divergence": divergence, "ref_tokens": len(ref_ids), "candidate_tokens": len(cand_ids),
        "candidate_token_ids": cand_ids, "candidate_finish_reason": candidate["finish_reason"],
        "ref_finish_reason": ref["finish_reason"], "positions": positions,
    }


def wilson_95_pct(correct, n):
    if not n:
        return None
    p, z = correct / n, 1.959963984540054
    scale = 1 + z*z/n
    center = (p + z*z/(2*n)) / scale
    radius = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / scale
    return [100 * max(0.0, center - radius), 100 * min(1.0, center + radius)]


def nearest_rank(sorted_values, q):
    return sorted_values[max(0, math.ceil(q * len(sorted_values)) - 1)] if sorted_values else None


def aggregate_tasks(rows):
    done = [row for row in rows if row.get("status") == "completed"]
    n = len(done)
    correct = sum(row["correct"] for row in done)
    strict_correct = sum(row["strict_correct"] for row in done)
    capped = sum(row["finish_reason"] == "length" for row in done)
    tokens = sorted(row["completion_tokens"] for row in done if type(row.get("completion_tokens")) is int)
    return {
        "n": len(rows), "completed": n,
        "not_run": sum(row.get("status") == "not_run" for row in rows),
        "request_errors": sum(row.get("status") == "request_error" for row in rows),
        "coverage_pct": 100 * n / len(rows) if rows else None,
        "correct": correct, "accuracy_pct": 100 * correct / n if n else None,
        "accuracy_95ci_pct": wilson_95_pct(correct, n),
        # Conservative bound: unrun and failed items counted as wrong (denominator n).
        "accuracy_if_unrun_wrong_pct": 100 * correct / len(rows) if rows else None,
        "strict_correct": strict_correct, "strict_accuracy_pct": 100 * strict_correct / n if n else None,
        "strict_accuracy_95ci_pct": wilson_95_pct(strict_correct, n),
        "answer_marker_pct": 100 * sum(row["answer_marker"] for row in done) / n if n else None,
        "length_finishes": capped, "truncation_rate_pct": 100 * capped / n if n else None,
        "completion_tokens": {
            "count": len(tokens), "mean": statistics.fmean(tokens) if tokens else None,
            "p50": nearest_rank(tokens, 0.5), "p95": nearest_rank(tokens, 0.95),
            "p99": nearest_rank(tokens, 0.99), "max": tokens[-1] if tokens else None,
            "total": sum(tokens),
        },
    }


def aggregate(mode, rows):
    if mode == "tasks":
        return aggregate_tasks(rows)
    ok = [row for row in rows if not row.get("error")]
    result = {"n": len(rows), "ok": len(ok), "errors": len(rows) - len(ok)}
    if mode == "ref":
        result["completion_tokens"] = sum(len(row["token_ids"]) for row in ok)
    else:
        positions = [p for row in ok for p in row["positions"]]
        kls = sorted(p["kl_nats"] for p in positions)
        divergences = [row["first_divergence"] for row in ok if row["first_divergence"] is not None]
        result.update(
            positions=len(kls),
            mean_kl_nats=statistics.fmean(kls) if kls else None,
            median_kl_nats=statistics.median(kls) if kls else None,
            p99_kl_nats=kls[math.ceil(0.99 * len(kls)) - 1] if kls else None,
            top1_agreement_pct=100 * statistics.fmean(p["top1_agreement"] for p in positions) if kls else None,
            mean_logprob_delta=statistics.fmean(p["logprob_delta"] for p in positions) if kls else None,
            free_run_exact_matches=len(ok) - len(divergences),
            median_first_divergence=statistics.median(divergences) if divergences else None,
        )
    if mode == "ref":
        result["length_finishes"] = sum(row["finish_reason"] == "length" for row in ok)
    return result


def run_task_item(client, item):
    """One request per item. Status: completed, not_run (budget) or request_error."""
    row = {**item, "status": None, "error": None}
    t0 = time.monotonic()
    if client.deadline - t0 <= 0:
        row.update(status="not_run", error="time budget exhausted before the item started", seconds=0.0)
        return row
    try:
        usage = {}
        row.update(client.chat(item, usage=usage))
        tokens = usage.get("completion_tokens")
        row["completion_tokens"] = tokens if type(tokens) is int else None
        parsed, marked = parse_task_answer(item, row["text"])
        complete = row["finish_reason"] == "stop"
        row.update(status="completed", parsed_answer=parsed, answer_marker=marked,
                   correct=complete and same_answer(item, parsed),
                   strict_correct=complete and score_task(item, row["text"], strict=True))
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        # A request cut off by the deadline is unrun work, not a server failure.
        # Socket timeouts are capped at the remaining budget, so allow timer slack.
        budget = isinstance(exc, BudgetExhausted) or time.monotonic() >= client.deadline - 0.25
        row["status"] = "not_run" if budget else "request_error"
        row["error"] = str(exc) or type(exc).__name__
        if not budget:
            print(f"{item['id']}: {row['error']}", file=sys.stderr, flush=True)
    row["seconds"] = round(time.monotonic() - t0, 4)
    return row


def run_item(client, mode, item, reference):
    row = {**item, "error": None}
    t0 = time.monotonic()
    try:
        client.remaining()
        if mode == "ref":
            result = client.chat(item, token_ids=True, logprobs=True)
            check(result["token_ids"], "empty reference completion")
            row.update(result, schema_version=SCHEMA_VERSION, greedy=GREEDY,
                       chat_template_kwargs=TEMPLATE, seed=SEED)
        elif mode == "cmp":
            row.update(compare(client, item, reference[item["id"]],
                               teacher_distributions=getattr(client, "teacher_distributions", False)))
        else:
            raise BenchError("tasks rows are produced by run_task_item")
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        row["error"] = str(exc) or type(exc).__name__
        print(f"{item['id']}: {row['error']}", file=sys.stderr, flush=True)
    row["seconds"] = round(time.monotonic() - t0, 4)
    return row


def run(args, items, reference):
    started = time.monotonic()
    client = Client(args, started + args.budget_seconds)
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    rows_path = args.out / f"{args.mode}.jsonl"
    summary_path = args.out / f"{args.mode}.summary.json"
    if args.mode == "cmp":
        check(args.ref.resolve() not in (rows_path.resolve(), summary_path.resolve()),
              "comparison output would overwrite its reference")
    def execute(item):
        if args.mode == "tasks":
            return run_task_item(client, item)
        return run_item(client, args.mode, item, reference)

    def write_rows(outfile, results):
        for row in results:
            outfile.write(json.dumps(row, allow_nan=False) + "\n")
            outfile.flush()
            rows.append(row)

    with rows_path.open("w", encoding="utf-8") as outfile:
        if args.mode == "tasks" and args.concurrency > 1:
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                write_rows(outfile, pool.map(execute, items))
        else:
            write_rows(outfile, map(execute, items))
    summary = {
        "mode": args.mode, "model": args.model, "seed": SEED,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "time_budget_seconds": args.budget_seconds,
        "api_status": ("Perence 0a29cc6 lacks token-ID echoes and the teacher scoring endpoint"
                       if args.perence else API_STATUS),
        **aggregate(args.mode, rows),
        "per_kind": {
            kind: aggregate(args.mode, [row for row in rows if row["kind"] == kind])
            for kind in sorted({row["kind"] for row in rows})
        },
    }
    if args.mode == "cmp":
        summary.update(ref=str(args.ref), ref_skipped=getattr(args, "ref_skipped", []), kl_estimator=KL_ESTIMATOR, scoring_path=SCORING_PATH,
                       first_divergence_indexing="zero-based; null if token sequences match",
                       logprob_delta_direction="candidate minus reference; nats",
                       p99_method="nearest rank; token-weighted statistics")
    if args.mode == "tasks":
        summary.update(
            dataset_seed=args.task_seed, dataset_sha256=task_dataset_sha256(items),
            concurrency=args.concurrency, max_tokens=sorted({item["max_tokens"] for item in items}),
            accuracy_denominator=("completed items (length finishes count as incorrect); "
                                  "not_run and request_errors are excluded and reported separately"),
            concurrency_note=("greedy output can differ slightly between concurrency levels; "
                              "compare runs made at the same concurrency"),
            truncation_target_pct=TASK_TRUNCATION_TARGET_PCT,
            truncation_ok=(summary["truncation_rate_pct"] is not None
                           and summary["truncation_rate_pct"] < TASK_TRUNCATION_TARGET_PCT),
        )
        if summary["truncation_rate_pct"] is not None and not summary["truncation_ok"]:
            print(f"qualbench: truncation {summary['truncation_rate_pct']:.1f}% >= "
                  f"{TASK_TRUNCATION_TARGET_PCT:g}% target; raise TASK_MAX_TOKENS", file=sys.stderr)
        if summary["not_run"]:
            print(f"qualbench: {summary['not_run']} of {summary['n']} items not run "
                  f"(budget {args.budget_seconds:.0f} s)", file=sys.stderr)
    output = json.dumps(summary, indent=2, allow_nan=False)
    summary_file = output
    if args.mode == "tasks":
        summary["item_results"] = {
            row["id"]: ({key: row[key] for key in ("correct", "strict_correct")}
                        if row["status"] == "completed" else None)
            for row in rows
        }
        summary["item_status"] = {row["id"]: row["status"] for row in rows}
        summary_file = json.dumps(summary, indent=2, allow_nan=False)
    summary_path.write_text(summary_file + "\n", encoding="utf-8")
    print(output)
    if args.mode == "tasks":
        return 1 if summary["not_run"] or summary["request_errors"] else 0
    return 1 if summary["errors"] else 0


def task_dataset_sha256(items):
    dataset = json.dumps({"items": items, "chat_template_kwargs": TEMPLATE, "greedy": GREEDY}, sort_keys=True)
    return hashlib.sha256(dataset.encode()).hexdigest()


def mcnemar_exact(pairs, field):
    a_only = sum(a[field] and not b[field] for a, b in pairs)
    b_only = sum(b[field] and not a[field] for a, b in pairs)
    both_correct = sum(a[field] and b[field] for a, b in pairs)
    discordant = a_only + b_only
    # Conditional on discordance, the null gives Binomial(discordant, 0.5).
    tail = sum(math.comb(discordant, k) for k in range(min(a_only, b_only) + 1))
    return {
        "both_correct": both_correct, "both_incorrect": len(pairs) - both_correct - discordant,
        "a_only_correct": a_only, "b_only_correct": b_only,
        "accuracy_delta_b_minus_a_pct": 100 * (b_only - a_only) / len(pairs),
        "mcnemar_exact_two_sided_p": min(1.0, 2 * tail / (2**discordant)),
    }


def compare_tasks(a_path, b_path):
    def read_summary(path):
        with path.open(encoding="utf-8") as infile:
            summary = json.load(infile)
        check(isinstance(summary, dict) and summary.get("mode") == "tasks"
              and isinstance(summary.get("dataset_sha256"), str)
              and isinstance(summary.get("item_results"), dict),
              f"{path}: expected a tasks.summary.json with per-item results")
        for item_id, result in summary["item_results"].items():
            check(result is None or (isinstance(result, dict) and
                  all(type(result.get(key)) is bool for key in ("correct", "strict_correct"))),
                  f"{path}: invalid correctness fields for {item_id}")
        return summary

    a, b = read_summary(a_path), read_summary(b_path)
    a_items, b_items = a["item_results"], b["item_results"]
    check(a["dataset_sha256"] == b["dataset_sha256"] and a_items.keys() == b_items.keys(),
          "task datasets differ; compare runs with identical items and settings")
    # Pair only identical item IDs that completed in both runs.
    paired_ids = sorted(key for key in a_items if a_items[key] is not None and b_items[key] is not None)
    check(paired_ids, "no items completed in both runs")
    pairs = [(a_items[key], b_items[key]) for key in paired_ids]

    def excluded(summary, items):
        status = summary.get("item_status") or {}
        counts = {}
        for key, result in items.items():
            if result is None:
                reason = status.get(key) or "not_completed"
                counts[reason] = counts.get(reason, 0) + 1
        return counts

    per_kind = {}
    for kind in sorted({key.rsplit("-", 1)[0] for key in paired_ids}):
        kind_pairs = [pair for key, pair in zip(paired_ids, pairs) if key.rsplit("-", 1)[0] == kind]
        per_kind[kind] = {"paired_n": len(kind_pairs), **mcnemar_exact(kind_pairs, "correct")}
    warnings = [f"{field} differs: {a.get(field)!r} vs {b.get(field)!r}"
                for field in ("concurrency", "model", "max_tokens") if a.get(field) != b.get(field)]
    print(json.dumps({
        "a": str(a_path), "b": str(b_path), "dataset_sha256": a["dataset_sha256"],
        "n": len(a_items), "paired_n": len(pairs), "unpaired": len(a_items) - len(pairs),
        "a_excluded": excluded(a, a_items), "b_excluded": excluded(b, b_items),
        "a_accuracy_on_paired_pct": 100 * sum(x["correct"] for x, _ in pairs) / len(pairs),
        "b_accuracy_on_paired_pct": 100 * sum(y["correct"] for _, y in pairs) / len(pairs),
        "lenient": mcnemar_exact(pairs, "correct"), "strict": mcnemar_exact(pairs, "strict_correct"),
        "lenient_per_kind": per_kind, "warnings": warnings,
    }, indent=2))
    return 0


def positive_seconds(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected positive finite seconds")
    return value


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0],
                                     epilog="Exit codes: 0 complete, 1 request/data error, 2 invalid arguments, 130 interrupted.")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--mode", choices=("ref", "cmp", "tasks"))
    operation.add_argument("--compare", type=Path, nargs=2, metavar=("A.json", "B.json"),
                           help="paired exact McNemar test on two tasks.summary.json files")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="server URL, optionally ending in /v1")
    parser.add_argument("--model", default="qwen4", help="served model name")
    parser.add_argument("--out", type=Path, help="output directory (required with --mode)")
    parser.add_argument("--ref", type=Path, help="reference JSONL (cmp only)")
    parser.add_argument("--teacher-distributions", action="store_true",
                        help="include candidate top-20 logprobs in comparison rows")
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts_smoke.jsonl"),
                        help="smoke JSONL to append the embedded quality prompts to")
    parser.add_argument("--task-seed", type=int, default=20261210, help="synthetic task dataset seed")
    parser.add_argument("--concurrency", type=positive_int, help="parallel requests (tasks only, default 1)")
    parser.add_argument("--timeout", type=positive_seconds, default=60, help="request socket timeout in seconds")
    parser.add_argument("--budget-seconds", type=positive_seconds,
                        help="wall-time budget in seconds (tasks default: 60 + 2.8 s x items / "
                             "concurrency**0.75, i.e. 900 s for 300 items at C=1; ref/cmp default 840)")
    parser.add_argument("--perence", action="store_true", help="use Perence's top_k=0 convention")
    args = parser.parse_args()
    if args.mode and args.out is None:
        parser.error("--out is required with --mode")
    if (args.ref is not None) != (args.mode == "cmp"):
        parser.error("--ref is required for cmp and only accepted in cmp")
    if args.concurrency is not None and args.mode != "tasks":
        parser.error("--concurrency is only accepted with --mode tasks")
    args.concurrency = args.concurrency or 1
    if args.mode != "tasks":
        args.budget_seconds = args.budget_seconds or 840
    try:
        if args.compare:
            return compare_tasks(*args.compare)
        reference = None
        if args.mode == "tasks":
            items = task_items(args.task_seed)
            args.budget_seconds = args.budget_seconds or default_task_budget(len(items), args.concurrency)
        else:
            items = quality_prompts(args.prompts)
            if args.mode == "cmp":
                reference = load_reference(args.ref, items)
                args.ref_skipped = [i["id"] for i in items if i["id"] not in reference]
                items = [i for i in items if i["id"] in reference]
        return run(args, items, reference)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"qualbench: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("qualbench: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
