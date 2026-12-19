"""Verify the prices of choosing between recorded answers, without the corpus or an optimizer."""

import gzip
import hashlib
import json
import sys
from collections import Counter
from functools import lru_cache

from .menu_bound import SCALE, Problem, amount, check, encode, ratio, require

SCOPES = ("all", "first", "pair", "three", "shuffled", "question")
BILLS = ("tokens", "calls")
FLOORS = ("average", "four", "exact_average", "exact_four")
OBJECTS = ("copy", "source", "no_harm")
LEVELS = (90, 95, 99, 100)


@lru_cache(maxsize=16384)
def score(v):
    require(type(v) in (int, float) and 0 <= v <= 1, "Invalid score")
    return amount(v)


def parse(entry, columns):
    """Expand one anonymous record. Zero is exact parity with the eight-read grade."""
    order, late, hard, options = entry
    require(
        len(order) == 3
        and len(set(order)) == 3
        and all(type(i) is int and 0 <= i < 8 for i in order),
        "Need three distinct retrieval ranks",
    )
    require(late in (0, 1) and hard in (0, 1), "Invalid membership")
    require(len(options) == columns and columns > 0, "Invalid menu size")
    _, _, truth, found, match = options[0]
    require(match == 2, "Lost reference choice")
    r = score(truth)
    records = []
    for tokens, calls, f1, hit, same in options:
        require(
            type(tokens) is int
            and type(calls) is int
            and tokens >= calls >= 0
            and (calls > 0 or tokens == 0),
            "Inconsistent cost",
        )
        require(hit in (0, 1) and same in (0, 1, 2), "Invalid source comparison")
        require(same == 0 or hit == found, "Same source but different location grade")
        require(same != 2 or f1 == truth, "Different grade for a copy")
        d = r - score(f1)
        records.append((tokens, calls, d, SCALE * (found - hit), late * d, hard * d, same))
    require(any(not v[1] for v in records), "No free proposal")
    return tuple(order), late, hard, records


def shuffle(n, panel):
    return sorted(
        range(n),
        key=lambda j: hashlib.sha256(f"inspection:9053/{panel}/{j}".encode()).digest(),
    )


def cheapest(options, cost):
    """Minimum separate bills subject to pointwise constraints."""
    return (
        min(x[cost] for x in options if x[-1] == 2),
        min(x[cost] for x in options if x[-1]),
        min(x[cost] for x in options if x[2] <= 0 and x[3] <= 0),
    )


def profile(prices):
    """Sharp incremental price schedule for exact agreement, with arbitrary group sizes."""
    p = sorted(prices)
    require(p and all(type(k) is int and k >= 0 for k in p), "Invalid prices")
    result = {}
    n = len(p)
    for level in LEVELS:
        count = (n * level + 99) // 100
        cost = sum(p[:count])
        result[str(level)] = dict(
            required=count, bill=cost, positive=max(0, count - p.count(0)), last=p[count - 1]
        )
    return result


def pack(values):
    """Merge answers with equal losses. Drop dominated choices and retain a feasible fallback."""
    by_score = {}
    for c, *row in values:
        v = tuple(row)
        if v not in by_score or by_score[v] > c:
            by_score[v] = c
    keep = []
    for values, cost in sorted(by_score.items(), key=lambda item: (item[1], item[0])):
        if not any(all(a <= b for a, b in zip(obj[1:], values, strict=True)) for obj in keep):
            keep.append((cost, *values))
    i = next(i for i, v in enumerate(keep) if max(v[1:]) <= 0)
    return (keep[i], *keep[:i], *keep[i + 1 :])


def merge(group, rows):
    if group is None:
        return [list(row) for row in rows]
    for v, record in zip(group, rows, strict=True):
        for j, x in enumerate(record):
            v[j] += x
    return group


class Experiment:
    def __init__(self, panels, m):
        self.groups = {key: {} for key in SCOPES[:-1]}
        self.local = [Counter() for _ in BILLS]
        self.point = [[] for _ in BILLS]
        self.n = self.late = self.hard = 0
        for k, entries in enumerate(panels):
            ranks = [tuple(item[0]) for item in entries]
            for item, fake in zip(entries, shuffle(len(entries), k), strict=True):
                order, late, hard, rows = parse(item, m)
                self.n += 1
                self.late += late
                self.hard += hard
                for c in range(len(BILLS)):
                    self.point[c].append(cheapest(rows, c))
                    self.local[c][pack((v[c], *v[2:6]) for v in rows)] += 1
                # Count the cost in natural units at this point. Losses are already scaled.
                fixed = [row[:6] for row in rows]
                prefixes = [(), order[:1], order[:2], order, ranks[fake]]
                for key, prefix in zip(SCOPES[:-1], prefixes, strict=True):
                    data = self.groups[key]
                    data[prefix] = merge(data.get(prefix), fixed)
        require(0 < self.late <= self.n and 0 < self.hard <= self.n, "Empty subgroup")
        require(
            self.groups["three"].keys() == self.groups["shuffled"].keys(),
            "Corrupt shuffled control",
        )

    def pointwise(self):
        out = {}
        for label, table in zip(BILLS, self.point, strict=True):
            totals = {}
            for key, v in zip(OBJECTS, zip(*table, strict=True), strict=True):
                totals[key] = dict(
                    total=sum(v),
                    free=v.count(0),
                    highest=max(v),
                    lowest_paid=min(filter(bool, v), default=0),
                )
            totals["curve"] = profile([row[0] for row in table])
            out[label] = totals
        return out

    def task(self, bill, scope, floor):
        """One random draw per group. Averages allow compensation between questions."""
        c = BILLS.index(bill)
        require(floor in FLOORS and scope in SCOPES, "Unknown problem")
        k = 4 if floor.endswith("four") else 2
        allowed = 0 if floor.startswith("exact") else SCALE // 100
        budget = tuple(q * allowed for q in (self.n, self.n, self.late, self.hard)[:k])
        if scope == "question":
            rows = self.local[c].items()
        else:
            rows = (
                (pack((v[c], *v[2:6]) for v in choices), 1)
                for _, choices in sorted(self.groups[scope].items())
            )
        blocks = []
        for options, n in rows:
            blocks.append([(v[0] * n * SCALE, *(x * n for x in v[1 : k + 1])) for v in options])
        return Problem(blocks, budget)

    def jobs(self):
        for scope in SCOPES:
            for bill in BILLS:
                for floor in FLOORS:
                    yield f"{bill}/{scope}/{floor}", self.task(bill, scope, floor)


def proof(result, choices, prices):
    return dict(
        low=encode(result.low),
        high=encode(result.high),
        loss=[encode(x) for x in result.losses],
        plan=[[[j, encode(v)] for j, v in group.items()] for group in choices],
        prices=[encode(x) for x in prices],
    )


def inspect(task, cert):
    p = [ratio(v) for v in cert["prices"]]
    groups = []
    for row in cert["plan"]:
        require(len(set(j for j, _ in row)) == len(row), "Duplicated action")
        groups.append({j: ratio(v) for j, v in row})
    r = check(task, groups, p)
    require(proof(r, groups, p) == cert, "Unverified interval")
    return r


def verify(file):
    with gzip.open(file, "rt", encoding="utf-8") as f:
        data = json.load(f)
    names = data["names"]
    require(len(names) == len(set(names)) == 33 and names[0] == "fixed8", "Incorrect menu")
    sets = data["sets"]
    require(set(sets) == {"original", "additional"}, "Missing workload")
    complete = total = 0
    for name, run in sets.items():
        rows = run["panels"]
        require(
            len(rows) == (1 if name == "original" else 3) and all(len(q) == 10000 for q in rows),
            "Wrong panel",
        )
        x = Experiment(rows, len(names))
        require(x.pointwise() == run["point"], "Incorrect separate prices")
        seen = set()
        for label, task in x.jobs():
            z = inspect(task, run["certs"][label])
            seen.add(label)
            complete += int(z.exact)
            total += 1
        require(set(run["certs"]) == seen, "Unexpected proof")
    return total, complete


if __name__ == "__main__":
    total, complete = verify(sys.argv[1])
    print(f"Checked {total} bounds and all pointwise prices. Exact optima {complete}/{total}")
