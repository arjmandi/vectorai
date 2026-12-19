"""Price once for a sentence that is visible anywhere in a view."""

import sys
import time

import numpy as np

from src.coverage import OFFSETS
from src.data import RESULTS
from src.effort import allocate
from src.runs import compile_runs, kernel

from .claim_eval import forecast
from .claim_fit import Batch
from .common import bootstrap, write
from .extend import posterior


def marks(x):
    return x[:, :, None] + np.arange(-2, 3)[None, None, :]


def sort_unique(x):
    v = np.sort(x.reshape(len(x), -1), axis=1)
    v[:, 1:] = np.where(v[:, 1:] == v[:, :-1], -1, v[:, 1:])
    return np.sort(v, axis=1)[:, ::-1]


def summation(loc, mass, mode):
    """Direct ranking by marginal probability of belonging to the missing quote."""
    raw = marks(loc)
    g = np.arange(5)
    inc = (OFFSETS[:, :1] <= g) & (g < OFFSETS[:, :1] + OFFSETS[:, 1:])
    gamma = inc / OFFSETS[:, 1:] if mode == "fraction" else inc
    per_anchor = mass @ gamma
    step = int(raw.max() + 1)
    key = raw + np.arange(len(loc), dtype="i8")[:, None, None] * step
    value, rev = np.unique(key.ravel(), return_inverse=True)
    total = np.bincount(rev, weights=per_anchor.ravel())
    ind = value // step
    offset = np.arange(len(value)) - np.cumsum(np.r_[0, np.bincount(ind)])[:-1][ind]
    out = np.full((len(raw), int(offset.max()) + 1), -1, "i")
    score = np.full_like(out, -1.0, dtype="d")
    out[ind, offset] = value % step
    score[ind, offset] = total
    return out, score


def pay(ids, words, limits):
    """Open in address-priority order. Include the next item only if it fits."""
    best = []
    for limit in limits:
        mask = np.zeros_like(ids, bool)
        remaining = np.full(len(ids), limit, int)
        for j in range(ids.shape[1]):
            price = words[ids[:, j]]
            take = (ids[:, j] >= 0) & (price <= remaining)
            remaining -= price * take
            mask[:, j] = take
        best.append(np.where(mask, ids, -1))
    return best


def read(p, selection, words):
    a = np.sort(selection, axis=1)
    actual = a >= 0
    size = actual.sum(1)
    assert ((np.diff(a, axis=1) != 0) | ~actual[:, 1:]).all()
    known = ((p.start[:, None] <= a) & (a < p.start[:, None] + p.size[:, None])).sum(1)
    book = np.searchsorted(p.edges[1:], a, side="right")
    continuing = (np.diff(a, axis=1) == 1) & (np.diff(book, axis=1) == 0) & actual[:, :-1]
    chunks = size - continuing.sum(1)
    return dict(
        union=(known == p.size).astype(float),
        recall=known / p.size,
        unique=size,
        new_words=(actual * words[a]).sum(1),
        runs=chunks,
        empty=(size == 0).astype(float),
    )


def compact(ids, words, mode, limit):
    """Best feasible complete prefix under a separate per-request resource constraint."""
    n = len(ids)
    selected = np.full((n, 80), -1, "i")
    for j in range(ids.shape[1]):
        active = sort_unique(marks(ids[:, j, : j + 1]))
        mask = active >= 0
        price = (mask * words[active]).sum(1) if mode == "words" else mask.sum(1)
        keep = price <= limit
        selected[keep] = -1
        selected[keep, : active.shape[1]] = active[keep]
    return selected


def run(name):
    p = Batch(name)
    n = len(p.x)
    words = p.data["meta"][:, 0].astype(int).clip(1)
    z, aux, total, cal, cfg = forecast(p)
    raw = posterior(p.data["field"][:, :, 0])
    with np.load(RESULTS / f"claims_{name}.npz") as f:
        fixed = {k: f[k] for k in ("bounded", "greedy", "individual")}
    kernel()
    out = {}
    records = []
    predictions = {}
    clock = []

    def add(tag, mode, limit, ids, gap=0.0):
        result = read(p, ids, words)
        out[tag, mode, limit] = result
        records.append(
            dict(
                method=tag,
                metric=mode,
                limit=limit,
                n=n,
                lp_gap=gap,
                **{k: v.mean() for k, v in result.items()},
            )
        )
        if mode == "sites" and limit == 33:
            predictions[tag] = ids[:, :60] if ids.shape[1] <= 60 else np.sort(ids, axis=1)[:, -60:]
        print(
            name,
            tag,
            mode,
            limit,
            round(result["union"].mean(), 4),
            round(result["unique"].mean(), 2),
            round(result["new_words"].mean(), 1),
            round(result["runs"].mean(), 2),
            flush=True,
        )

    sites = (20, 33, 40)
    widths = (364, 585, 695)
    for mode, cost, caps in [("sites", None, sites), ("words", words, widths)]:
        for tag, mass in [("exact", z), ("field", raw)]:
            budgets = list(range(8, 49)) if mode == "sites" and tag == "exact" else list(caps)
            start = time.perf_counter()
            ids, value, spent, active = compile_runs(p.x, p.edges, mass, budgets, cost)
            clock.append(
                dict(
                    method=tag,
                    metric=mode,
                    seconds=time.perf_counter() - start,
                    sites=active.mean(),
                    budgets=len(budgets),
                    max_limit=max(budgets),
                )
            )
            assert (spent <= np.array(budgets)[None]).all()
            for limit in caps:
                j = budgets.index(limit)
                add(tag, mode, limit, ids[:, j])
                if tag == "exact" and mode == "sites":
                    for variant, weight in [("pooled", cal), ("unit", np.ones(n))]:
                        target = int((limit - budgets[0]) * n)
                        start = time.perf_counter()
                        quantity, gap = allocate(value * weight[:, None], target)
                        clock.append(
                            dict(
                                method=variant,
                                metric=mode,
                                seconds=time.perf_counter() - start,
                                sites=active.mean(),
                                budgets=1,
                                max_limit=limit,
                            )
                        )
                        add(variant, mode, limit, ids[p.i, quantity], gap / n)
        for tag in ("fraction", "member"):
            idx, s = summation(p.x, z, tag)
            if mode == "words":
                s = s / words[idx]
            order = np.argsort(-s, axis=1, kind="stable")
            ordered = np.take_along_axis(idx, order, axis=1)
            for limit, loc in zip(
                caps,
                pay(ordered, words if mode == "words" else np.ones(words.shape, int), caps),
                strict=True,
            ):
                add(tag, mode, limit, loc)
        for tag, sections in fixed.items():
            for limit in caps:
                add(tag, mode, limit, compact(sections, words, mode, limit))
    # Charge a two-sentence opening per connected component.
    price = 2
    caps = [33, 40]
    results, values, spend, visits = compile_runs(p.x, p.edges, z, caps, opening=price)
    for k, budget in enumerate(caps):
        add("exact", "opening", budget, results[:, k])
        metrics = out["exact", "opening", budget]
        assert np.array_equal(spend[:, k], metrics["unique"] + price * metrics["runs"])
    pairs = []
    for (tag, mode, limit), data in out.items():
        if tag not in ("exact", "pooled"):
            continue
        for (ref, m, b), other in out.items():
            if ref == tag or m != mode or b != limit:
                continue
            for y in ("union", "recall", "unique", "new_words", "runs"):
                change = data[y] - other[y]
                d, lo, hi = bootstrap(change, p.groups)
                pairs.append(
                    dict(
                        method=tag,
                        metric=mode,
                        limit=limit,
                        baseline=ref,
                        outcome=y,
                        delta=d,
                        lo=lo,
                        hi=hi,
                        wins=(change > 0).sum(),
                        losses=(change < 0).sum(),
                    )
                )
    root = "reading_cost_" + name
    write(root, records)
    write(root + "_time", clock)
    write(root + "_diff", pairs)
    np.savez_compressed(RESULTS / (root + ".npz"), **predictions)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        assert job in ("trial", "hold")
        run(job)
