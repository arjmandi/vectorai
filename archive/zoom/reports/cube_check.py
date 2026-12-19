"""Independent polynomial and graph checks for every question in the passage lab."""

import json
import subprocess
from fractions import Fraction

import numpy as np
from numpy.polynomial import polynomial as poly

from src.cube_solve import ARC, ORDER, U, integrate

from .books import OUT
from .cube import FILE, LAB, payload, render

FLAGS = np.array([[(m >> j) & 1 for j in range(4)] for m in range(16)], dtype=bool)


def change(z, p):
    return float(np.prod(np.where(FLAGS, p, 1 - p), axis=1) @ z)


def polynomial(z, p):
    result = np.zeros(5)
    for flags, u in zip(FLAGS, z, strict=True):
        factor = [u]
        for flag, x in zip(flags, p, strict=True):
            factor = poly.polymul(factor, [0, x] if flag else [1, -x])
        result[: len(factor)] += factor
    return result


def line(coefficients, n, d):
    # First four exact moments of (j+d)/n for j uniform from 0 to n-1.
    mean = Fraction(n - 1, 2)
    second = Fraction((n - 1) * (2 * n - 1), 6)
    third = Fraction(n * (n - 1) ** 2, 4)
    moments = [
        1,
        (mean + d) / n,
        (second + 2 * d * mean + d * d) / (n * n),
        (third + 3 * d * second + 3 * d * d * mean + d**3) / n**3,
    ]
    return float(poly.polyder(coefficients) @ np.asarray(moments, float)[: len(coefficients) - 1])


def best(z, bill, cap):
    candidates = [m for m in range(1, 16) if bill[m] <= cap]
    limit = max(z[m] for m in candidates)
    return min((m for m in candidates if z[m] >= limit - 1e-12), key=lambda m: (bill[m], m))


def case(j, row, mode, order, rng):
    if mode == "edge":
        z = integrate(row["edge"], order)
    else:
        basis = U[:, ORDER <= order]
        z = np.array(row[mode]) @ basis @ basis.T
        z -= z[0]
    p = rng.random(4)
    p[j % 4] = j % 2
    gradient = []
    for i in range(4):
        h = p.copy()
        h[i] = 1
        low = p.copy()
        low[i] = 0
        gradient.append(change(z, h) - change(z, low))
    n = 2 ** (j % 7 if j else 16)
    coefficients = polynomial(z, p)
    steps = dict(
        left=line(coefficients, n, 0),
        mid=line(coefficients, n, Fraction(1, 2)),
        simpson=change(z, p),
    )
    price = row["price"]
    budget = [[cap, best(z, price, cap)] for cap in sorted(set(price[1:]))]
    a, b = map(int, rng.permutation(4)[:2])
    return dict(
        q=j,
        mode=mode,
        order=order,
        z=z.tolist(),
        p=p.tolist(),
        grad=gradient,
        value=change(z, p),
        steps=steps,
        n=n,
        budget=budget,
        a=a,
        b=b,
    )


def exercise():
    assert FILE.read_text() == render()
    rows = payload()
    y = np.array([r["actual"] for r in rows])
    dx = np.stack([y[:, t] - y[:, s] for s, t in ARC], axis=1)
    tally = dict(
        better=int((dx > 0).sum()),
        worse=int((dx < 0).sum()),
        tied=int((dx == 0).sum()),
        calls=y.size,
        monotone=int((dx.min(axis=1) >= 0).sum()),
        sole=int((y[:, -1] > y[:, :-1].max(axis=1)).sum()),
        mean=[float(y[:, ORDER == k].mean()) for k in range(5)],
    )
    rng = np.random.default_rng(433)
    tests = [
        case(i, r, mode, order, rng)
        for i, r in enumerate(rows)
        for mode in ("edge", "actual", "direct")
        for order in range(1, 5)
    ]
    raw = subprocess.run(
        ["node", str(LAB / "cube-check.cjs")],
        input=json.dumps(dict(rows=rows, tests=tests, tally=tally), allow_nan=False).encode(),
        stdout=subprocess.PIPE,
        check=True,
    )
    stats = json.loads(raw.stdout)
    assert stats["cases"] == len(tests) and stats["max_error"] < 2e-10
    stats["summary"] = tally
    stats["choices"] = sum(len(t["budget"]) for t in tests)
    return stats


if __name__ == "__main__":
    report = exercise()
    (OUT / "cube_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
