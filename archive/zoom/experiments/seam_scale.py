"""Exact fractions for the continuation and physical/analytic address tests."""

import csv
from fractions import Fraction
from math import ceil

import numpy as np

from src.folio_data import ROOT
from src.seam_exact import brackets
from src.seam_law import minimax_share, moments, optimum, risk
from src.seam_scale import bounds, evaluate, explicit


def exact():
    digits = 6
    a, d = moments(4.0)
    z, _ = optimum([1.0], 4, 0.0, 1.0)
    for name, value in (("original", 1.0), ("robust", z[0]), ("uniform", float(d / a))):
        text = f"{value:.6f}"
        low, high = brackets([1], [text], 4, [0], 1, digits)
        actual = float(text)
        yield dict(
            name=name,
            ratio=4,
            vector=text,
            low=low / 10**digits,
            high=high / 10**digits,
            expected=float(risk([1], [actual], 4, [0], 1)),
            empty=(1 - actual) ** 2,
        )
    lo, hi = brackets([1, 1], ["4/5", "7/5"], "1/3", [0, 0], 2, digits)
    yield dict(
        name="vector",
        ratio="1/3",
        vector="4/5 7/5",
        low=lo / 10**digits,
        high=hi / 10**digits,
        expected=float(risk([1, 1], [0.8, 1.4], 1 / 3, [0, 0], 4)),
        empty=0.2,
    )


def table(n, m, physical):
    p = 0.99
    share, error = bounds(n, m, p)
    threshold = Fraction(1, 100)
    minimum = ceil(n * (1 - (threshold / Fraction(99, 100)) ** 2))
    if m < n and share <= float(threshold):
        raise AssertionError("Unexpected feasibility")
    out = dict(
        panel="numeric" if physical else "analytic",
        n=n,
        kept=m,
        ratio=m / n,
        restricted=share,
        unrestricted=error,
        minimum_share=n,
        minimum_response=minimum,
        lp="",
        lp_lower="",
        observed="",
        observed_error="",
        mass_error="",
        max_norm="",
    )
    if physical:
        q, k, v, j, u = explicit(n, m, p)
        mass, y = evaluate(q, k, v)
        short, z = evaluate(q, j, u)
        lp = minimax_share(y[:, :m])
        e = np.linalg.norm(y - z, axis=1)
        out.update(
            lp=lp.error,
            lp_lower=lp.lower,
            observed=max(e),
            observed_error=max(abs(e - error)),
            mass_error=max(np.max(abs(mass - 1)), np.max(abs(short - 1))),
            max_norm=max(np.linalg.norm(u, axis=1)),
        )
        if (
            abs(lp.error - share) > 5e-8
            or out["observed_error"] > 5e-12
            or out["mass_error"] > 5e-12
            or not np.isfinite(u).all()
        ):
            raise ArithmeticError("Failed finite comparison")
        # A separate verification of worst mixing on the actual softmax entries.
        ratio = y[:, :m] @ lp.weights
        alpha = np.sqrt(ratio)
        s = alpha / (1 + alpha)
        maximum = max(abs(ratio * (1 - s) / (ratio * (1 - s) + s) - (1 - s)))
        if abs(maximum - share) > 5e-8:
            raise ArithmeticError("Nonoptimal mixture")
    return out


def series():
    for n in (4, 16, 64, 128, 1024, 2**20, 2**30):
        for m in sorted({1, n // 4, n // 2, n - 1, n}):
            yield table(n, m, n <= 128)


def main():
    for name, rows in [("continuation", list(exact())), ("scale", list(series()))]:
        with (ROOT / "results" / f"seam_{name}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
