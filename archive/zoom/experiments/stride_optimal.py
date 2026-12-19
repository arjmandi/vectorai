"""Prove the minimum observation count and try to reach it, probe by probe."""

from fractions import Fraction as F
from hashlib import sha256
from math import isqrt, nextafter
from time import perf_counter as clock

import numpy as np

from src.native import extension
from src.strand import conductance, reflected
from src.strata import ensure, plan, read_window

from .common import write
from .reader_replay import records
from .stride_full import EPS, NAMES, digest, probes
from .stride_local import LARGE, ROUNDS, E, N, sites


def up(x):
    return nextafter(float(x), np.inf)


def down(x):
    return nextafter(float(x), -np.inf)


def reference(mode, ix):
    path = NAMES[mode]
    t = clock()
    a = extension("stride").generated(N, mode, ix, EPS, LARGE, False)
    local = [r for r in records("stride_local") if r["path"] == path]
    ensure([r["bracket"] for r in local] == [digest(a[:, i]) for i in range(len(EPS))])
    low = a[:, -1, 0].copy()
    high = a[:, -1, 1].copy()
    previous = {int(r["radius"]): r["proof"] for r in records("stride_green") if r["path"] == path}
    radius = np.full((len(ix), len(EPS)), -1)
    for r in sorted([LARGE, *(v * isqrt(conductance(mode)) for v in ROUNDS)]):
        limits, work, raw = reflected(N, mode, ix, r)
        ensure(previous[r] == digest(raw, limits) and np.array_equal(work, sites(ix, r)))
        low = np.maximum(low, limits[:, 0])
        high = np.minimum(high, limits[:, 1])
        radius[(limits[:, 3, None] <= EPS) & (radius < 0)] = r
    ensure((low <= high).all() and (radius > 0).all())
    print(path, "earlier", round(clock() - t, 3), flush=True)
    return low, high, radius


def comparison(mode):
    label = NAMES[mode]
    ix = probes(E, 64)
    low, high, prior = reference(mode, ix)
    rows = []
    summary = []
    for k, tol in enumerate(EPS):
        t = clock()
        plans = [plan(N, mode, j, tol) for j in ix]
        prepare = clock() - t
        t = clock()
        outcomes = []
        for p in plans:
            lo, hi = read_window(p)
            center = (lo + hi) / 2
            mid = F(float(center))
            error = max(mid - lo, hi - mid)
            outcomes.append((lo, hi, float(mid), (hi - lo) / 2, error))
        elapsed = clock() - t
        batch = []
        for i, (p, (lo, hi, value, rational, err)) in enumerate(zip(plans, outcomes, strict=True)):
            ensure(lo <= F(float(high[i])) and hi >= F(float(low[i])))
            h = sha256(str((p, lo, hi)).encode()).hexdigest()
            r = int(prior[i, k])
            old = 1 + min(p.j, r) + min(p.n - 1 - p.j, r)
            ensure(old >= p.count and p.lower > p.eps >= p.upper)
            batch.append(
                dict(
                    path=label,
                    n=N,
                    tol=tol,
                    index=i,
                    position=p.j,
                    left=p.left,
                    right=p.right,
                    count=p.count,
                    one_less_left=p.fail_left,
                    one_less_right=p.fail_right,
                    achieved_mass=up(p.upper),
                    one_less_mass=down(p.lower),
                    value=value,
                    rational=up(rational),
                    error=up(err),
                    rational_pass=int(rational <= p.eps),
                    binary_pass=int(err <= p.eps),
                    numerical=up(rational - p.upper),
                    margin=down(p.eps - err),
                    prior_radius=r,
                    prior_distinct=old,
                    prior_visits=2 * r + 1,
                    sha=h,
                )
            )
        rows.extend(batch)
        mid = next(r for r in batch if r["position"] == N // 2)
        info = dict(
            path=label,
            n=N,
            tol=tol,
            requests=len(ix),
            positions=digest(ix),
            mean=np.mean([r["count"] for r in batch]),
            center=mid["count"],
            single_center=mid["one_less_mass"],
            mass_center=mid["achieved_mass"],
            max_mass=max(r["achieved_mass"] for r in batch),
            min_failure=min(r["one_less_mass"] for r in batch),
            max_error=max(r["error"] for r in batch),
            min_slack=min(r["margin"] for r in batch),
            rational=sum(r["rational_pass"] for r in batch),
            binary=sum(r["binary_pass"] for r in batch),
            old_distinct=np.mean([r["prior_distinct"] for r in batch]),
            old_visits=np.mean([r["prior_visits"] for r in batch]),
            plan=prepare,
            read=elapsed,
        )
        summary.append(info)
        print(
            label,
            tol,
            info["center"],
            info["binary"],
            info["min_slack"],
            round(elapsed, 3),
            flush=True,
        )
    return rows, summary


def main():
    rows, summary = [], []
    for mode in (2, 3):
        a, b = comparison(mode)
        rows.extend(a)
        summary.extend(b)
    write("stride_optimal", summary)
    write("stride_windows", rows)


if __name__ == "__main__":
    main()
