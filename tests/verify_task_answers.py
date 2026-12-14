"""Independently recompute qualbench --mode tasks ground truth from the prompt text.

Each solver parses the rendered prompt (not the generator's variables) and
recomputes the answer with separate code: hand-written civil-date arithmetic
(no datetime), Fraction/Decimal arithmetic, Counter-based list logic, a fresh
`python3 -I` subprocess for code snippets, and a record filter for JSON.

Usage: python3 tests/verify_task_answers.py [--per-family 20] [--seeds 20261210 1 2 3]
Exit 0 when every checked item matches.
"""
import argparse
import ast
from collections import Counter
from decimal import Decimal
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import random
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qualbench", ROOT / "bench" / "qualbench.py")
qualbench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualbench)

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def question(prompt):
    """Prompt text without the shared answer-format suffix."""
    return prompt.split("\n\nKeep any working brief")[0]


def need(pattern, text):
    match = re.search(pattern, text, re.S)
    if not match:
        raise AssertionError(f"template not recognised: {pattern!r} in {text[:120]!r}")
    return [int(g) if g.lstrip("-").isdigit() else g for g in match.groups()]


# Civil-date arithmetic (Howard Hinnant's days_from_civil), independent of datetime.
def days_from_civil(y, m, d):
    y -= m <= 2
    era = (y if y >= 0 else y - 399) // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def civil_from_days(z):
    z += 719468
    era = (z if z >= 0 else z - 146096) // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + (3 if mp < 10 else -9)
    return y + (m <= 2), m, d


def parse_day(text):
    y, m, d = map(int, text.split("-"))
    return days_from_civil(y, m, d)


def fmt(z):
    return "%04d-%02d-%02d" % civil_from_days(z)


def weekday(z):  # 0 = Monday; day 0 (1970-01-01) was a Thursday
    return (z + 3) % 7


def solve_arithmetic(q):
    if q.startswith("A store orders"):
        a, b, c, d, keep, rooms = need(r"orders (\d+) boxes of (\d+) pens and (\d+) boxes of (\d+) pens\. "
                                       r"It keeps (\d+) pens and divides the rest among (\d+) classrooms", q)
        rest = a * b + c * d - keep
        return rest - rooms * (rest // rooms)
    if q.startswith("A shop buys"):
        n, cost, left, price, pct, ship = need(
            r"buys (\d+) chairs for \$(\d+) each\. It sells all but (\d+) at \$(\d+) each and sells the "
            r"remaining chairs at (\d+)% off that selling price\. It pays \$(\d+) for shipping", q)
        profit = (n - left) * price + left * Fraction(price) * (100 - pct) / 100 - n * cost - ship
        assert profit.denominator == 1, "non-integer profit"
        return int(profit)
    if q.startswith("One machine"):
        r1, h1, f1, r2, h2, f2 = need(r"makes (\d+) parts per hour for (\d+) hours, but (\d+) of its parts fail "
                                      r"inspection\. A second makes (\d+) per hour for (\d+) hours, and (\d+) of", q)
        return r1 * h1 - f1 + r2 * h2 - f2
    if q.startswith("A warehouse"):
        p1, j1, p2, j2, broken, cap = need(r"ships (\d+) pallets of (\d+) jars and (\d+) pallets of (\d+) jars\. "
                                           r"Of the jars shipped, (\d+) break\. .*capacity (\d+) jars", q)
        intact = p1 * j1 + p2 * j2 - broken
        boxes = 0
        while boxes * cap < intact:
            boxes += 1
        return boxes
    if q.startswith("A tanker"):
        start, out_rate, out_min, in_rate, in_min, tanks = need(
            r"contains (\d+) liters\. It drains at (\d+) liters per minute for (\d+) minutes, then refills at "
            r"(\d+) liters per minute for (\d+) minutes\. .*each of (\d+) tanks", q)
        assert start - out_rate * out_min >= 0, "tank would run dry"
        return int(Fraction(start - out_rate * out_min + in_rate * in_min, tanks))  # floor for positives
    raise AssertionError("unknown arithmetic template")


def solve_calendar(q):
    if q.startswith("A shipment"):
        day, travel, inspect = need(r"leaves on (\S+) and arrives (\d+) calendar days later\. "
                                    r"Inspection takes another (\d+) calendar days", q)
        return fmt(parse_day(day) + travel + inspect)
    if q.startswith("What date is"):
        count, day = need(r"What date is (\d+) business days after (\S+)\?", q)
        z = parse_day(day)
        while count:
            z += 1
            count -= weekday(z) < 5
        return fmt(z)
    if q.startswith("The final meeting"):
        day, weeks, extra = need(r"meeting is on (\S+)\. The rehearsal is (\d+) weeks before the meeting, "
                                 r"and setup is (\d+) calendar days before the rehearsal", q)
        return fmt(parse_day(day) - 7 * weeks - extra)
    if q.startswith("What is the date of the"):
        nth, suffix, name, day = need(r"the (\d)(nd|rd|th) (\w+day) strictly after (\S+)\?", q)
        assert suffix == {2: "nd", 3: "rd", 4: "th", 5: "th"}[nth], "wrong ordinal suffix"
        z, seen = parse_day(day), 0
        while seen < nth:
            z += 1
            seen += DAYS[weekday(z)] == name
        return fmt(z)
    if q.startswith("A trial starts"):
        day, months, back = need(r"starts on (\S+)\. Advance (\d+) calendar months, keeping the day of month, "
                                 r"then subtract (\d+) calendar days", q)
        y, m, d = map(int, day.split("-"))
        for _ in range(months):
            m += 1
            if m == 13:
                y, m = y + 1, 1
        assert d == 1, "day-of-month clamping not exercised"
        return fmt(days_from_civil(y, m, d) - back)
    raise AssertionError("unknown calendar template")


def solve_conversion(q):
    if q.startswith("A truck"):
        n, kg, g, unloaded = need(r"carries (\d+) crates weighing (\d+) kg and (\d+) g each\. It unloads (\d+)", q)
        return (n - unloaded) * (kg * 1000 + g)
    if q.startswith("A machine is scheduled"):
        h, m1, m2, s2, idle = need(r"scheduled for (\d+) hours and (\d+) minutes on day one, and (\d+) minutes and "
                                   r"(\d+) seconds on day two\. It was idle for (\d+) seconds", q)
        return (h * 60 + m1) * 60 + m2 * 60 + s2 - idle
    if q.startswith("A relay"):
        n, metres, cm, short_n, short = need(r"uses (\d+) segments of (\d+) m and (\d+) cm each\. The last (\d+) "
                                             r"segments are each shortened by (\d+) cm", q)
        assert short_n <= n
        return n * (metres * 100 + cm) - short_n * short
    if q.startswith("A tank holds"):
        litres, added, bottles = need(r"holds ([0-9]+\.[0-9]+) liters of solution\. Add (\d+) mL, then fill "
                                      r"(\d+) bottles with 75 mL each", q)
        ml = Decimal(litres) * 1000 + added - 75 * bottles
        assert ml == int(ml) and ml >= 0
        return int(ml)
    if q.startswith("A rectangle"):
        w, h, cw, ch = need(r"is (\d+) cm by (\d+) cm\. A (\d+) mm by (\d+) mm rectangle is cut", q)
        assert cw <= w * 10 and ch <= h * 10, "cut-out does not fit"
        return (w * 10) * (h * 10) - cw * ch
    raise AssertionError("unknown conversion template")


def solve_lists(q):
    values = ast.literal_eval(need(r"List: (\[[^\]]*\])", q)[0])
    assert len(values) == 21
    if "Sort descending" in q:
        lo, hi = need(r"positions (\d+) through (\d+) inclusive", q)
        ordered = sorted(values)[::-1]
        return sum(ordered[i - 1] for i in range(lo, hi + 1))
    if "appear exactly twice" in q:
        (d,) = need(r"not divisible by (\d+)\?", q)
        return sum(1 for v, c in Counter(values).items() if c == 2 and abs(v) % d)
    if "adjacent pairs" in q:
        (d,) = need(r"sum divisible by (\d+)\?", q)
        return sum(1 for i in range(len(values) - 1)
                   if values[i + 1] > values[i] and abs(values[i] + values[i + 1]) % d == 0)
    if "ascending absolute value" in q:
        (k,) = need(r"What is entry (\d+)", q)
        unique = []
        for v in values:
            if v not in unique:
                unique.append(v)
        unique.sort(key=lambda v: (abs(v), 0 if v < 0 else 1))  # tie: the negative (smaller) first
        return unique[k - 1]
    if "Split after entry" in q:
        (k,) = need(r"Split after entry (\d+)", q)
        return len({v for v in values[:k]}.intersection(values[k:]))
    raise AssertionError("unknown lists template")


def solve_code(q):
    (snippet,) = need(r"```python\n(.*?)\n```", q)
    out = subprocess.run([sys.executable, "-I", "-c", snippet], capture_output=True, text=True, timeout=10)
    assert out.returncode == 0, out.stderr
    return int(out.stdout)


def solve_extraction(q):
    site, batch, which, leg, i, j = need(
        r"site (\w+) and batch (\d+), select the one with the (highest|lowest) revision\. From plan\.(\w+), "
        r"copy code and stops (\d) and (\d) \(1-based\)", q)
    records = json.loads(need(r"Records: (\[.*\])$", q)[0])
    matches = [r for r in records if r["site"] == site and r["batch"] == batch]
    assert len(matches) == 2 and matches[0]["revision"] != matches[1]["revision"], "ambiguous selection"
    pick = max(matches, key=lambda r: r["revision"]) if which == "highest" else \
        min(matches, key=lambda r: r["revision"])
    route = pick["plan"][leg]
    return {"route": {"code": route["code"], "stops": [route["stops"][i - 1], route["stops"][j - 1]]},
            "audit": {"hold": pick["audit"]["hold"], "ticket": pick["audit"]["ticket"]}}


SOLVERS = {"arithmetic": solve_arithmetic, "calendar": solve_calendar, "conversion": solve_conversion,
           "lists": solve_lists, "code": solve_code, "extraction": solve_extraction}


def check_items(items, per_family, rng):
    checked = mismatches = 0
    by_kind = {}
    for item in items:
        by_kind.setdefault(item["kind"], []).append(item)
    for kind, group in sorted(by_kind.items()):
        sample = group if per_family is None else rng.sample(group, min(per_family, len(group)))
        for item in sample:
            got = SOLVERS[kind](question(item["prompt"]))
            checked += 1
            if got != item["answer"] or type(got) is not type(item["answer"]):
                mismatches += 1
                print(f"MISMATCH {item['id']}: generator={item['answer']!r} independent={got!r}")
    return checked, mismatches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-family", type=int, default=20, help="random items per family per extra seed")
    parser.add_argument("--seeds", type=int, nargs="*", default=[1, 2, 3, 4, 5])
    args = parser.parse_args()
    rng = random.Random(7)
    total = bad = 0
    # The default dataset is checked in full; extra seeds are sampled.
    for seed, per_family in [(20261210, None)] + [(s, args.per_family) for s in args.seeds]:
        checked, mismatches = check_items(qualbench.task_items(seed), per_family, rng)
        print(f"seed {seed}: {checked} items checked, {mismatches} mismatches")
        total, bad = total + checked, bad + mismatches
    print(f"TOTAL {total} checked, {bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
