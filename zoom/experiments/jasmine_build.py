"""Propose settings numerically and supply independently checkable brackets."""

import json
from time import perf_counter as clock

import mpmath as mp
import numpy as np

from src.jasmine import extremes, initial, optimal, require
from src.jasmine_verify import UNIT, D, bounds, bracket, power_peak, scaled
from src.velocity_store import check_seals

from .common import write
from .jasmine_public import CERT, COUNTS, LIMITS, RULES, TOL


def elliptic(m, r):
    if not r:
        return np.empty(0), 0.0
    with mp.workdps(50):
        parameter = 1 - mp.mpf(1) / m
        K = mp.ellipk(parameter)

        def dn(k):
            return float(mp.ellipfun("dn", mp.mpf(k) / (2 * r) * K, parameter))

        s = np.array([dn(k) for k in range(2 * r - 1, 0, -2)])
        x = np.array([dn(k) for k in range(2 * r, -1, -2)])
    D = (s[None, :] - x[:, None]) / (s[None, :] + x[:, None])
    v = np.prod(D, axis=1)
    require(np.all(v[:-1] * v[1:] < 0))
    spread = np.ptp(np.log(np.abs(v)))
    require(spread < 1e-8, "Check elliptic sample construction")
    return np.log(s), float(spread)


def build(m, method, n):
    a = 1 / m
    power = 0
    steps = 0
    spread = 0.0
    now = clock()
    if method == "power":
        nodes = []
        power = n
        b = power_peak(m, n)
    else:
        if method == "best":
            y, steps = optimal(a, n)
        elif method == "elliptic":
            y, spread = elliptic(m, n)
        else:
            y = initial(a, n, method)
        x, _ = extremes(a, y)
        nodes = [scaled(q) for q in np.exp(y)]
        b = bracket(m, nodes, [scaled(q) for q in np.exp(x)])
    runtime = clock() - now
    now = clock()
    stats = bounds(m, nodes, b, power)
    return (
        dict(m=m, method=method, r=n, nodes=nodes, brackets=b),
        stats,
        dict(
            m=m,
            method=method,
            r=n,
            steps=steps,
            unweighted_log_gap=spread,
            seconds=runtime,
            verify=clock() - now,
        ),
    )


def main():
    check_seals("JASMINE-PLAN", "JASMINE-MATH", "JASMINE-CORE", "JASMINE-CODE")
    require(not CERT.exists())
    archive = {}
    keep = set()

    def acquire(m, rule, n, store=False):
        k = (m, rule, n)
        if k not in archive:
            archive[k] = build(*k)
        if store:
            keep.add(k)
        return archive[k][1]

    t = clock()
    for m in LIMITS:
        for rule in RULES:
            for n in COUNTS:
                acquire(m, rule, n, True)
        for rule in ("best", "power"):
            for tol in TOL:
                target = UNIT // 10**tol
                low = 0
                high = 1
                while acquire(m, rule, high)[2] > target:
                    low = high
                    high *= 2
                    require(high < 2**28)
                while low + 1 < high:
                    n = (low + high) // 2
                    left, _, right = acquire(m, rule, n)
                    if left > target:
                        low = n
                    elif right <= target:
                        high = n
                    else:
                        raise ArithmeticError("Need a sharper interval")
                require(acquire(m, rule, low, True)[0] > target >= acquire(m, rule, high, True)[2])
        print(m, len(archive), len(keep), round(clock() - t, 2), flush=True)
    data = dict(D=D, unit=UNIT, cases=[archive[k][0] for k in sorted(keep)])
    CERT.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    write("jasmine_build", [archive[k][2] for k in sorted(keep)])


if __name__ == "__main__":
    main()
