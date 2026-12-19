"""An exact lower bound and a feasible upper bound for a finite menu of readers.

This module is intentionally pure Python. It does not trust a floating-point
optimizer, require raw text, or invoke any model. See FRONTIER.md.
"""

import gzip
import json
import sys
from dataclasses import dataclass
from fractions import Fraction
from math import lcm

SCALE = 10_000 * (1 << 96)
MEASURES = ("f1", "hit", "late", "hard")
FIELDS = ("time", "reader", "allocator", *MEASURES)
SCOPES = ("mix", "collection", "block")
BASE = "fixed8"
RIVAL = "open_reference_entry"
MASKS = {
    "ordinary": (0, 1),
    "protected": (0, 1, 2, 3),
    "strict": (0, 1),
    "strict_all": (0, 1, 2, 3),
    **{"omit_" + t: tuple(j for j in range(4) if j != i) for i, t in enumerate(MEASURES)},
}


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def amount(number):
    """The integer corresponding exactly to a stored binary floating-point value."""
    n, d = number.as_integer_ratio()
    require(SCALE % d == 0, "Insufficient binary precision")
    return n * (SCALE // d)


def ratio(p):
    require(
        type(p) is list and len(p) == 2 and all(type(v) is int for v in p) and p[1] > 0,
        "Expected an integer pair with positive denominator",
    )
    return Fraction(*p)


def encode(x):
    return [int(x.numerator), int(x.denominator)]


@dataclass(frozen=True)
class Problem:
    """Each option is an integer tuple (cost, loss_1, ..., loss_k)."""

    blocks: list
    budget: tuple

    def __post_init__(self):
        require(bool(self.budget) and all(type(v) is int for v in self.budget), "Bad limit")
        require(bool(self.blocks), "Need at least one group")
        for group in self.blocks:
            require(bool(group), "Empty group")
            for row in group:
                require(
                    len(row) == len(self.budget) + 1
                    and all(type(x) is int for x in row)
                    and row[0] >= 0,
                    "Check option",
                )


@dataclass(frozen=True)
class Checked:
    low: Fraction
    high: Fraction
    losses: tuple
    active: int

    @property
    def exact(self):
        return self.low == self.high


def check(table, choices, prices):
    """Evaluate every option at the proposed prices. Test actual feasibility independently."""
    require(len(choices) == len(table.blocks), "Wrong number of groups")
    k = len(table.budget)
    require(
        len(prices) == k and all(isinstance(p, Fraction) and p >= 0 for p in prices),
        "Need one nonnegative price per constraint",
    )
    denom = lcm(*(x.denominator for x in prices))
    units = [int(p * denom) for p in prices]
    lower = -sum(b * p for b, p in zip(table.budget, units, strict=True))
    sums = [Fraction(0)] * (k + 1)
    nonzero = 0
    for group, weights in zip(table.blocks, choices, strict=True):
        require(
            isinstance(weights, dict)
            and weights
            and all(
                type(j) is int and 0 <= j < len(group) and isinstance(v, Fraction) and v > 0
                for j, v in weights.items()
            )
            and sum(weights.values()) == 1,
            "Invalid mixture",
        )
        nonzero += len(weights)
        lower += min(
            r[0] * denom + sum(x * y for x, y in zip(r[1:], units, strict=True)) for r in group
        )
        for j, w in weights.items():
            for i, c in enumerate(group[j]):
                sums[i] += w * c
    require(all(x <= b for x, b in zip(sums[1:], table.budget, strict=True)), "Infeasible losses")
    lower = Fraction(lower, denom)
    require(lower <= sums[0], "Invalid dual bound")
    return Checked(lower, sums[0], tuple(sums[1:]), nonzero)


def combine(group):
    return [tuple(map(sum, zip(*values, strict=True))) for values in zip(*group, strict=True)]


def validate(panel, methods):
    n = len(methods)
    require(
        len(panel["setup"]) == n and all(type(v) is int and v >= 0 for v in panel["setup"]),
        "Wrong setup",
    )
    require(
        len(panel["denom"]) == len(MEASURES)
        and all(type(v) is int and v > 0 for v in panel["denom"]),
        "Wrong denominators",
    )
    require(panel["denom"][0] == panel["denom"][1] >= max(panel["denom"][2:]), "Wrong panel size")
    require(panel["blocks"], "Missing blocks")
    k = methods.index(BASE)
    for block in panel["blocks"]:
        require(len(block) == n, "Changed candidates")
        require(all(v == 0 for v in block[k][3:]), "Changed reference")
        for item in block:
            require(len(item) == len(FIELDS) and all(type(v) is int for v in item), "Wrong row")
            require(
                item[0] > 0 and min(item[1:3]) >= 0 and sum(item[1:3]) <= item[0], "Wrong charges"
            )
            require(item[1] % 10000 == 0, "Non-representable discount")


def matrix(panels, scope, criteria, reader=10000, allocate=True, setup=True):
    """Losses are sums, so each stratum has its own budget."""
    require(scope in SCOPES and criteria in MASKS, "Wrong question")
    require(type(reader) is int and 0 <= reader <= 10000, "Invalid reader fraction")
    require(type(setup) is bool and type(allocate) is bool and panels, "Invalid panel")
    which = MASKS[criteria]
    unit = 0 if criteria.startswith("strict") else SCALE // 100
    budget = tuple(sum(p["denom"][i] for p in panels) * unit for i in which)
    groups = []
    for panel in panels:
        items = []
        for i, block in enumerate(panel["blocks"]):
            current = []
            for j, row in enumerate(block):
                bill, large, choice = row[:3]
                if not allocate:
                    bill -= choice
                bill -= (large // 10000) * (10000 - reader)
                if i == 0 and setup:
                    bill += min(panel["setup"]) if scope == "block" else panel["setup"][j]
                current.append((bill, *(row[3 + k] for k in which)))
            items.append(current)
        if scope == "block":
            groups.extend(items)
        else:
            groups.append(combine(items))
    if scope == "mix":
        groups = [combine(groups)]
    return Problem(groups, budget)


def decode(block):
    require(type(block) is list, "Missing weights")
    dest = {}
    for j, w in block:
        require(type(j) is int and j not in dest, "Noncanonical integer index")
        dest[j] = ratio(w)
    return dest


def verify(record):
    require(record["version"] == 1 and record["scale"] == SCALE, "Wrong units")
    methods = record["methods"]
    require(
        BASE in methods and RIVAL in methods and len(set(methods)) == len(methods), "Wrong methods"
    )
    for p in record["panels"].values():
        validate(p, methods)
    keys = set()
    tight = 0
    for proof in record["proofs"]:
        name = proof["panel"]
        opts = proof["settings"]
        key = name, json.dumps(opts, sort_keys=True)
        require(key not in keys, "Duplicate problem")
        keys.add(key)
        names = ("part1", "part2", "part3") if name == "combined" else (name,)
        panels = [record["panels"][s] for s in names]
        task = matrix(panels, **opts)
        results = check(
            task, [decode(s) for s in proof["weights"]], [ratio(z) for z in proof["prices"]]
        )
        require(
            results.low == ratio(proof["lo"]) and results.high == ratio(proof["hi"]),
            "Changed certificate endpoints",
        )
        tight += int(results.exact)
    require(bool(keys), "Empty bundle")
    return len(keys), tight


if __name__ == "__main__":
    with gzip.open(sys.argv[1], "rt", encoding="utf-8") as file:
        total, same = verify(json.load(file))
    print("Verified", total, "problems,", same, "with exact optimality")
