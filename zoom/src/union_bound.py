"""Verify the best attainable speed ratio over all common reader accelerations.

Only Python's standard library and menu_bound are used. See THEORY.md §592.
"""

import gzip
import json
import sys
from fractions import Fraction
from itertools import combinations

from .menu_bound import (
    BASE,
    SCALE,
    Problem,
    check,
    decode,
    matrix,
    ratio,
    require,
    validate,
)


def crop(p, n):
    return dict(setup=p["setup"][:n], denom=p["denom"], blocks=[g[:n] for g in p["blocks"]])


def interpolate(a, b, retained):
    """Integer problem at an exact rational retention. Multiply *all* units by its denominator."""
    require(isinstance(retained, Fraction) and 0 <= retained <= 1, "Invalid price")
    require(a.budget == b.budget, "Budget changed")
    d, e = retained.numerator, retained.denominator
    groups = []
    for u, v in zip(a.blocks, b.blocks, strict=True):
        group = []
        for x, y in zip(u, v, strict=True):
            require(x[0] <= y[0] and x[1:] == y[1:], "Changed loss or negative reader time")
            group.append(((e - d) * x[0] + d * y[0], *(e * t for t in x[1:])))
        groups.append(group)
    return Problem(groups, tuple(e * t for t in a.budget))


def lines(panels, criteria):
    """All affordable *single* services and their (non-reader fee, reader fee)."""
    zero, one = [matrix(panels, "mix", criteria, reader=r) for r in (0, 10000)]
    pairs = zip(zero.blocks[0], one.blocks[0], strict=True)
    return {
        i: (x[0], y[0] - x[0])
        for i, (x, y) in enumerate(pairs)
        if all(z <= b for z, b in zip(x[1:], one.budget, strict=True))
    }


def winners(eligible, r):
    bills = {i: a + r * b for i, (a, b) in eligible.items()}
    cost = min(bills.values())
    return cost, [i for i in bills if bills[i] == cost]


def switches(eligible):
    """Keep actual interior intersections on the lower envelope, including multiple ties."""
    require(eligible, "No feasible stand-alone method")
    points = {Fraction(0), Fraction(1)}
    for (a, b), (u, v) in combinations(set(eligible.values()), 2):
        if b == v:
            continue
        r = Fraction(u - a, b - v)
        if 0 < r < 1 and a + r * b == winners(eligible, r)[0]:
            points.add(r)
    return sorted(points)


def problems(record):
    require(record["version"] == 1 and record["scale"] == SCALE, "Wrong arithmetic")
    methods = record["methods"]
    n = record["current"]
    require(
        BASE in methods[:n] and len(methods) == len(set(methods)) and 0 < n < len(methods),
        "Bad menu",
    )
    panels = record["panels"]
    for p in panels:
        validate(p, methods)
    for menu, size in (("current", n), ("all", len(methods))):
        samples = [crop(p, size) for p in panels]
        for rule in ("protected", "ordinary"):
            single = lines(samples, rule)
            grid = switches(single)
            for scope in ("mix", "block"):
                for paid in (True, False):
                    a, b = [
                        matrix(samples, scope, rule, reader=z, allocate=paid) for z in (0, 10000)
                    ]
                    for r in grid:
                        best, ids = winners(single, r)
                        key = menu, rule, scope, paid, r
                        yield key, interpolate(a, b, r), best / SCALE, ids, len(single)


def verify(record):
    """Reconstruct every price and policy. Certificates for a subset of knots cannot pass."""
    k = 0
    limits = {}
    for trial, proof in zip(problems(record), record["proofs"], strict=True):
        key, problem, best, ids, _ = trial
        *mode, r = key
        require(mode == proof["mode"] and type(proof["mode"][3]) is bool, "Wrong question")
        require(
            r == ratio(proof["r"]) and best == ratio(proof["best"]) and ids == proof["ids"],
            "Wrong envelope",
        )
        bound = check(
            problem, [decode(b) for b in proof["weights"]], [ratio(v) for v in proof["prices"]]
        )
        fee = bound.low / (SCALE * r.denominator)
        require(fee > 0 and bound.exact and fee == ratio(proof["fee"]), "Wrong optimum")
        g = tuple(mode)
        limits[g] = max(limits.get(g, (0, r)), (best / fee, r))
        k += 1
    require(k and len(limits) == 16, "Missing comparison")
    return k, limits


if __name__ == "__main__":
    with gzip.open(sys.argv[1], "rt", encoding="utf-8") as file:
        total, result = verify(json.load(file))
    print("Verified", total, "rational optima on", len(result), "continuous comparisons")
    for mode, (ratio_, r_) in result.items():
        print(*mode, "max", float(ratio_), "at", float(r_))
