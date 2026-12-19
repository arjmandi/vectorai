"""Compare every threshold with exhaustive and independent finite calculations."""

import sys
from fractions import Fraction as Q
from math import lcm

import numpy as np

from src.olive import cap_factor, decisions, extreme, gain, length_factor, thresholds, witness
from src.pine_data import receipt as records
from src.rowan import check
from src.velocity_store import check_seals
from src.walnut import bags, matrices

from .common import write


def triples(k):
    a = bags(4, k)
    lengths = a.sum(1)
    unit, x, _ = matrices(a)
    amount = 0
    valid = 0
    hit = set()
    for i, first in enumerate(lengths):
        v = int(first)
        for j, second in enumerate(lengths):
            if i == j:
                continue
            b = int(second)
            c = int(np.minimum(a[i], a[j]).sum())
            d = int(unit - x[i, j])
            diff = x[j] - x[i]
            for r in range(1, k + 1):
                subset = diff[lengths == r]
                empirical = Q(int(subset.max()), d)
                h = max(b - v, 0)
                upper = extreme(v, b, c, r)
                check(empirical <= upper <= gain(v, r, h))
                if empirical == gain(v, r, h):
                    hit.add((v, h, r))
                amount += len(subset)
                valid += int(empirical == upper)
    check(amount == len(a) ** 2 * (len(a) - 1) and len(hit) == k * k * (k + 1) // 2)
    return dict(limit=k, bags=len(a), triples=amount, attained=valid, required=len(hit))


def larger(k):
    denominator = lcm(*range(1, 2 * k + 1)) ** 2
    for a in range(1, k + 1):
        rows = []
        for b in range(1, k + 1):
            for c in range(min(a, b) + 1):
                if a == b == c:
                    continue
                row = []
                for r in range(1, k + 1):
                    g = extreme(a, b, c, r)
                    check(g <= gain(a, r, max(0, b - a)))
                    x = g * denominator
                    check(x.denominator == 1)
                    row.append(int(x))
                rows.append(row)
        yield a, denominator, rows


def run(k):
    rng = np.random.default_rng(202612171 + k)
    generators = ("length", "flat", "varied", "point")
    out = []
    c = cap_factor(k)
    for a, d, rows in larger(k):
        theory = length_factor(a, k)
        check(max(max(x) for x in rows) == theory * d)
        check(
            all(
                witness(a, r, h) == gain(a, r, h) for h in range(k - a + 1) for r in range(1, k + 1)
            )
        )
        trials = []
        for r in range(k):
            trials.append((generators[0], tuple(int(i == r) for i in range(k))))
        trials.append((generators[1], (1,) * k))
        for _ in range(40):
            trials.append((generators[2], tuple(map(int, rng.integers(1, 10**5, size=k)))))
            nonzero = rng.choice(k, size=min(4, k), replace=False)
            trials.append(
                (
                    generators[3],
                    tuple(int(rng.integers(1, 10**5)) if i in nonzero else 0 for i in range(k)),
                )
            )
        for seq, (name, w) in enumerate(trials):
            peaks, h = thresholds(a, w)
            q = sum(w)
            p = peaks[-1]
            opt = max(sum(t * x for t, x in zip(w, v, strict=True)) for v in rows)
            check(opt == p * d)
            mass = tuple(v * p.denominator for v in w)
            for e in (-1, 0, 1):
                verdict, r = decisions(a, p.numerator + e, mass)
                check(r == h and verdict[-1] == e)
            out.append(
                dict(
                    maximum=k,
                    a=a,
                    trial=seq,
                    law=name,
                    rivals=len(rows),
                    h=h,
                    cap=float(c / (1 + c)),
                    length=float(theory / (1 + theory)),
                    histogram=float(p / (p + q)),
                    numerator=p.numerator,
                    denominator=p.denominator,
                    total=q,
                )
            )
    return out


def main(stage):
    check_seals("OLIVE-PLAN", "OLIVE-CORE", "OLIVE-CODE")
    tables = {
        "olive_triples": [triples(k) for k in range(1, 6)],
        "olive_laws": [row for k in (1, 2, 3, 5, 8, 16, 30) for row in run(k)],
    }
    for name, rows in tables.items():
        check(stage in ("verify", "export"))
        if stage == "export":
            write(name, rows)
        else:
            check(records(name) == [{k: str(v) for k, v in x.items()} for x in rows])
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
