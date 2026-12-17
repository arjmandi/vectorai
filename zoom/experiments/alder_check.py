"""Check each enclosure on real reachable states, with a separate path for the continuous law."""

import sys

import numpy as np

from src.alder import BINS, COUNTS, calculate, quadrature
from src.alder_read import Plan, acquire
from src.cedar import choose, state
from src.guten import check
from src.velocity_store import check_seals

from .cedar_report import validate
from .cedar_select import causal, choices, dataset
from .reader_replay import records


def inputs():
    check_seals(
        "ALDER-PLAN",
        "ALDER-CORE",
        "ALDER-READ",
        "ALDER-CHECK-CODE",
        "CEDAR-CHOICE",
        "CEDAR-CORE",
        "CEDAR-SELECT-CODE",
        "CEDAR-REPORT",
    )
    return choices(), dataset("test")


def tasks(s, t, b, rule):
    steps = []

    def obs(active, k, x, demand):
        steps.append((k, state(x, k, rule.temperature, rule.horizon(k)), demand.copy()))

    n, r = causal(rule, s, t, b, 128, obs)
    return steps, n, r


def bench(rule, work, m):
    examples = []
    for k, x, base in work:
        sorted_out = calculate("sort", x, rule, m).verify(rule.price)
        exact = sorted_out.low
        merge = calculate("merge", x, rule, m).verify(rule.price, exact)
        result = calculate("enclose", x, rule, m).verify(rule.price, exact)
        if m == 128:
            check(np.array_equal(result.plan, base))
        diff = float(np.max(abs(exact - merge.low)))
        check(diff < 1e-10)
        miss = np.maximum(result.low - exact, exact - result.high)
        examples.append(
            dict(
                method=rule.name,
                bins=m,
                seen=k,
                n=len(base),
                alternatives=x.pending.shape[1],
                sorted_events=int(sorted_out.stats[:, 6].sum()),
                merged_events=int(merge.stats[:, 6].sum()),
                merge_probes=int(merge.stats[:, 4].sum()),
                merge_comparisons=int(merge.stats[:, 5].sum()),
                **dict(zip(COUNTS[1:], result.stats[:, 1:].sum(0).tolist(), strict=True)),
                max_extra=result.stats[:, 2].max(),
                shift=int((result.plan != base).sum()),
                gap=diff,
                escape=float(max(0, miss.max())),
                widest=float((result.high - result.low).max()),
            )
        )
    return examples


def check_continuous(x, k, result, indices, rule):
    max_error = 0.0
    miss = 0.0
    for i in indices:
        exact, err = quadrature(x.pending[i], x.paid[i], rule.signal, rule.credit)
        max_error = max(max_error, err)
        miss = max(miss, float(np.maximum(result.low[i] - exact, exact - result.high[i]).max()))
        if not result.unresolved[i]:
            check(choose(exact[None], rule.price)[0] == result.plan[i])
    check(miss < 1.0e-10)
    return dict(
        method=rule.name,
        seen=k,
        n=len(result.plan),
        sample=len(indices),
        values=len(indices) * x.pending.shape[1],
        max_error=max_error,
        escape=miss,
        **dict(zip(COUNTS[1:], result.stats[:, 1:].sum(0).tolist(), strict=True)),
    )


def execute(rule, s, t, b, m, hits, macs, prior, now):
    used = np.zeros(s.shape, bool)
    counts = []
    trials = []

    def ask(i, j):
        check(len(i) > 0 and not used[i, j].any() and len(set(zip(i, j, strict=True))) == len(i))
        used[i, j] = True
        counts.append(len(i))
        return t[i, j]

    def obs(k, x, res, decision):
        if not m:
            res.verify(rule.price, continuous=True)
            indices = np.random.default_rng(201268 + k).choice(
                len(decision), size=min(60, len(decision)), replace=False
            )
            trials.append(check_continuous(x, k, res, indices, rule))
        else:
            exact = calculate("merge", x, rule, m)
            res.verify(rule.price, exact.low)
            check(np.array_equal(exact.plan, decision))

    chooser = Plan(rule, m, obs)
    paid = acquire(s, ask, chooser)
    n = paid.counts
    check(np.array_equal(used, paid.seen) and np.array_equal(b.order, paid.order))
    check(
        np.array_equal(np.take_along_axis(used, b.order, axis=1), np.arange(32)[None] < n[:, None])
    )
    check(
        np.array_equal(
            np.take_along_axis(paid.score, b.order, axis=1),
            np.where(np.arange(32)[None] < n[:, None], b.t, b.s),
        )
    )
    check(sum(counts) == n.sum() and len(counts) == int(paid.turns.max()))
    if m in (8, 128):
        check(np.array_equal(n, prior if m == 8 else now))
    ix = np.arange(len(n))
    q = hits[ix, n]
    v = dict(
        method=rule.name,
        bins=m,
        matches=q.sum(),
        short=q.sum(0)[0],
        mid=q.sum(0)[1],
        long=q.sum(0)[2],
        unresolved=chooser.unknown,
        reads=n.sum(),
        tokens=b.cost[ix, n].sum(),
        macs=macs[ix, n].sum(),
        skipped=int((n == 0).sum()),
        rounds=paid.turns.max(1).sum(),
    )
    for name, r in (("eight", prior), ("fine", now)):
        h = hits[ix, r]
        v.update(
            {
                name + "_changed": (r != n).sum(),
                name + "_gained": (q & ~h).sum(),
                name + "_lost": (~q & h).sum(),
            }
        )
    return v, trials


def run(verify):
    if verify:
        check_seals("ALDER-CHECK")
    (rules, primary), (s, t, b, hits, macs) = inputs()
    original = {(r["method"], int(r["bins"])): r for r in records("cedar_resolution")}
    jobs, paths, continuous = [], [], []
    for rule in rules:
        work, n, r = tasks(s, t, b, rule)
        earlier, _ = causal(rule, s, t, b, 8)
        for m in BINS:
            sample = bench(rule, work, m)
            print(
                "checked",
                rule.name,
                m,
                sum(v["n"] for v in sample),
                sum(v["fallback"] for v in sample),
                flush=True,
            )
            jobs.extend(sample)
        for m in (*BINS, 0):
            path, info = execute(rule, s, t, b, m, hits, macs, earlier, n)
            if m in (8, 128):
                old = original[rule.name, m]
                check(
                    all(
                        int(old[k]) == path[k]
                        for k in ("short", "mid", "long", "reads", "rounds", "tokens", "macs")
                    )
                )
            continuous.extend(info)
            paths.append(path)
        print("continuous", rule.name, path["unresolved"], path["matches"], flush=True)
    for name, rows in [("jobs", jobs), ("paths", paths), ("continuous", continuous)]:
        validate("alder_" + name, rows, verify)


if __name__ == "__main__":
    check(sys.argv[1:] in (["export"], ["verify"]))
    run(sys.argv[1] == "verify")
