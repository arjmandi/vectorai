"""Scale full release schedules at fixed and changing precision. No document text."""

import sys
import time

import numpy as np

from experiments.claim_scale import make, write
from src.claim_anchor import curve, one, prices, solve
from src.claim_mask import Requirements
from src.clause_data import RESULTS


def make_law(n, style):
    g = np.random.default_rng(945 * n + 317)
    a = make(n, style, 948 * n + 7)
    p, q = a.p, a.q
    costs = g.integers(1, 63, n)
    if style == "near":
        p = q = -np.expm1(-(1 + g.normal(size=n) * 2e-12) * costs / n)
    if style == "fall":
        p = q = 0.1 * np.geomspace(1, 1e-70, n)
    if style == "unit":
        p = q = g.uniform(0.001, 0.05, n)
        costs[:] = 1
    return Requirements(p, q, costs)


def audit(a, x, log=False):
    """Where both envelopes fit, compare all changes and maximum regret at either slope."""
    prior = a.prices()
    assert not log
    p = np.r_[0, np.exp(prior.log_price), np.exp(x.log_price)]

    def score(y):
        return (np.exp(y.log_mass)[:, None] - y.costs[:, None] * p[None]).max(0)

    caps = np.unique(np.r_[x.costs, prior.costs])
    j = np.searchsorted(prior.costs, caps, "right") - 1
    y = x.display(caps)
    old = prior.shown[j]
    diff = score(prior) - score(x)
    return dict(
        drift=np.abs(diff).max(),
        regret=diff.max(),
        fee_count=len(caps),
        different=(y != old).any(axis=1).sum(),
        unequal_bits=(y != old).sum(),
        mass_drift=np.abs(np.exp(a.evidence(y)) - np.exp(x.log_mass[x.indices(caps)])).max(),
    )


def compare(n, style, reps):
    a = make_law(n, style)
    timing = []
    exact = n <= 512 or (n <= 2048 and style == "unit")
    for step in range(reps):
        if exact and step % 2 == 0:
            t = time.perf_counter()
            other = a.prices()
            ref = time.perf_counter() - t
        t0 = time.perf_counter()
        rates, w = solve(a)
        t1 = time.perf_counter()
        x = curve(a, rates)
        t2 = time.perf_counter()
        if exact and step % 2:
            t = time.perf_counter()
            other = a.prices()
            ref = time.perf_counter() - t
        if not exact:
            ref = np.nan
        p = np.partition(rates, n // 2)[n // 2]
        t3 = time.perf_counter()
        one(a, p)
        t4 = time.perf_counter()
        timing.append([t1 - t0, t2 - t1, t2 - t0, t4 - t3, ref])
    scan, hull, total, direct, ref = np.median(timing, axis=0)
    y = curve(a, rates, True)
    auditdata = dict.fromkeys(
        ["drift", "regret", "fee_count", "different", "unequal_bits", "mass_drift"], np.nan
    )
    if exact:
        assert len(other.costs) > 0
        auditdata = audit(a, x)
    caps = np.random.default_rng(713).integers(0, a.total + 1, 10000)
    t0 = time.perf_counter()
    idx = x.indices(caps)
    t1 = time.perf_counter()
    assert np.all(x.costs[idx] <= caps)
    t2 = time.perf_counter()
    reads = 0
    for z in idx[:512]:
        reads += len(x.change(0, z))
    t3 = time.perf_counter()
    active = np.mean(idx > 0)
    return dict(
        n=n,
        style=style,
        repeat=reps,
        words=a.total,
        all_mask_bytes=n * (a.total + 1),
        prob_knots=len(x.ends),
        log_knots=len(y.ends),
        prob_bytes=x.nbytes,
        log_bytes=y.nbytes,
        scan_s=scan,
        hull_s=hull,
        compile_s=total,
        one_log_s=direct,
        all_words_s=ref,
        speed=ref / total,
        lookup_s_10000=t1 - t0,
        slice_s_512=t3 - t2,
        positive=active,
        returned=reads,
        **vars(w),
        **auditdata,
    )


def numerical(n, style, steps):
    a = make_law(n, style)
    ref, w = prices(a)
    for k in steps:
        tic = time.perf_counter()
        x, s = prices(a, k)
        elapsed = time.perf_counter() - tic
        p = np.r_[0, np.exp(ref.log_price), np.exp(x.log_price)]

        def score(z, p=p):
            j = len(z.log_price) - np.searchsorted(
                z.log_price[::-1], np.log(np.where(p == 0, 1, p)), side="right"
            )
            j[p == 0] = len(z.log_price)
            return np.exp(z.log_mass[j]) - p * z.costs[j]

        caps = np.unique(np.r_[x.costs, ref.costs])
        delta = score(ref) - score(x)
        assert delta.max() < s.bound + 2e-9 and delta.min() > -2e-9
        yield dict(
            n=n,
            style=style,
            limit=k,
            knots=len(x.ends),
            original=len(ref.ends),
            time_s=elapsed,
            price_regret=delta.max(),
            price_gain=-delta.min(),
            changed=(x.costs[x.indices(caps)] != ref.costs[ref.indices(caps)]).sum(),
            prices=len(p),
            budgets=len(caps),
            bound=s.bound,
            **vars(s),
        )


def run(mode):
    if mode not in ("all", "smoke"):
        raise ValueError(mode)
    ext = "smoke" if mode == "smoke" else "scale"
    sizes = [32, 128] if mode == "smoke" else [32, 128, 512, 2048, 16384, 131072, 1048576]
    prices(make_law(30, "unit"))
    with (
        open(RESULTS / f"anchor_{ext}.csv", "w") as out,
        open(RESULTS / f"anchor_{ext}_limits.csv", "w") as lim,
    ):
        for n in sizes:
            for style in ["iid", "block", "rare", "correlated", "near", "fall", "unit"]:
                x = compare(n, style, 3 if n <= 512 else 5 if n < 100000 else 3)
                write(out, x)
                if n in [128, 2048, 131072] or (n >= 1000000 and style in ("rare", "block")):
                    for z in numerical(n, style, (0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 64)):
                        write(lim, z)
                print(
                    n,
                    style,
                    x["prob_knots"],
                    x["log_knots"],
                    x["depth"],
                    round(x["compile_s"], 6),
                    x["drift"],
                    flush=True,
                )


if __name__ == "__main__":
    run(sys.argv[1])
