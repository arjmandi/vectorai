"""Analytic reference. Sizes above a million are not materialized here."""

import math
import sys
import time

import mpmath as mp
from scipy.special import roots_legendre

from src.shore import TOL, rule
from src.shore_gauss import high_gauss, lower, marginal, sufficient, supplied, true, two_strips
from src.strips_depth import logistic

from .common import write


def grid(n):
    rule.cache_clear()
    t = time.perf_counter_ns()
    full = rule(n, packed=False)
    t1 = time.perf_counter_ns()
    short = rule(n)
    t2 = time.perf_counter_ns()
    return dict(
        n=n,
        depth=short.depth,
        spacing=short.spacing,
        lattice=full.x.size,
        retained=short.x.size,
        centre=2 * short.central + 1,
        tail=short.moment,
        alias=short.alias,
        truncation=short.omission,
        matching=short.moment_error,
        moments=short.error_check,
        cut=short.cut * n * short.weights.sum(),
        bound=short.bound + short.cut * n * short.weights.sum(),
        unpacked=(t1 - t) * 1.0e-9,
        prepared=(t2 - t1) * 1.0e-9,
        minimum=short.x[0],
        rounded=int((short.x == 1).sum()),
    )


def scalar(n, a, large):
    grid = rule(n)
    direct = rule(n, packed=False)
    old = logistic()
    exact = true(n, a)
    m = sufficient(n, a, TOL)
    if two_strips(n, a, m) > 2 * TOL or (m > 1 and two_strips(n, a, m - 1) <= 2 * TOL):
        raise ArithmeticError("Invalid certified order")

    def record(method, nodes, result, calls, rest=0.0):
        err = abs(result - exact)
        return dict(
            n=n,
            a=a,
            method=method,
            nodes=nodes,
            target=float(exact),
            value=float(result),
            absolute=float(err),
            per_site=float(err / n),
            meets=int(err <= 2 * TOL),
            counted=calls,
            omitted=float(rest),
            bound=float(two_strips(n, a, m)),
            gauss=m,
            necessary=lower(n) if a == 0.25 else "",
        )

    yield record("initial", 1, marginal(n, a, 0), 1)
    for name, g in (("lattice", direct), ("packed", grid), ("previous", old)):
        t = g.t if name == "previous" else g.x
        yield record(name, len(t), supplied(n, a, t, g.weights), len(t))
    for k in (5, 8):
        x, w = roots_legendre(k)
        yield record("fixed", k, supplied(n, a, (x + 1) * 0.5, w * 0.5), k)
    if not large and n <= 1 << 20:
        for name, k in (("equal", len(grid.x)), ("published_bound", m)):
            val, used, remainder = high_gauss(n, a, k)
            yield record(name, k, val, used, remainder)


def main(stage):
    if stage not in ("pilot", "test"):
        raise ValueError("Check stage")
    powers = [4, 8, 14] if stage == "pilot" else [*range(4, 21), 24, 32, 40, 50]
    with mp.workdps(75):
        lines = []
        designs = []
        for power in powers:
            n = 1 << power
            designs.append(grid(n))
            lines.extend(scalar(n, 0.25, False))
            print(n, designs[-1]["retained"], lines[-1]["gauss"], lines[-1]["absolute"], flush=True)
        for j in range(powers[1] if stage == "pilot" else 16):
            lines.extend(scalar(1 << 20, 4.0 * 2**j / (1 << 20), True))
    if not all(math.isfinite(float(x["absolute"])) for x in lines):
        raise ArithmeticError("Nonfinite estimate")
    print("worst", max(x["absolute"] for x in lines if x["method"] == "packed"), flush=True)
    if stage == "test":
        write("shore_grid", designs)
        write("shore_scalar", lines)


if __name__ == "__main__":
    main(sys.argv[1])
