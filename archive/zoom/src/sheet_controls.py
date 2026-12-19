"""Competing explanations of the same size, from fixed marginal scores to joint log laws."""

import numpy as np

from .claim_anchor import solve
from .claim_mask import Requirements
from .claim_mixture import Menu, render
from .show_evidence import add_best, optimize, ordered_view

CAPS = (112, 256, 512)
RULES = ("", "_reverse", "_single")


def expected_sign(guess, mention, positive):
    return mention * np.where(guess == 1, positive, np.where(guess == 2, 1 - positive, 0.0))


def pooled(single):
    """Allocate B words separately as a multiple choice knapsack, before any sharing."""
    t = np.asarray(single, float)
    if t.ndim != 2 or 0 in t.shape or not np.isfinite(t).all():
        raise ValueError("Check standalone utility curves")
    m, size = t.shape
    # Row b, column j splits b between j for this statement and b-j previously.
    remain = np.arange(size)[:, None] - np.arange(size)[None, :]
    valid = remain >= 0
    prev = np.zeros(size)
    choices = []
    for i in range(m):
        h = np.where(valid, prev[remain] + t[i], -np.inf)
        index = h.argmax(1)
        prev = h[np.arange(size), index]
        choices.append(index)
    take = np.zeros(m, int)
    budget = size - 1
    for i in reversed(range(m)):
        take[i] = choices[i][budget]
        budget -= take[i]
    return take, float(prev[-1])


def separate(laws, cost, w, caps, rule, spread, extra, priority):
    """At each depth combine individual solutions. The initial ballot pays each topic in full."""
    fees = np.asarray(cost)
    counts = np.arange(max(caps) + 1)
    n = len(fees)

    # Records of older mandatory text are only paid once in an expanding view.
    def solve_at(b, locks):
        mandatory = locks == 1
        used = int(fees[mandatory].sum())
        available = b - used
        if spread:
            table = []
            values = []
            for j, law in enumerate(laws):
                x = law.best(counts[: available + 1] + used, locks)
                table.append(x.shown)
                u = x.log_mass
                empty = np.log1p(-law.p).sum()
                ratio = (
                    np.exp(u) * (-np.expm1(np.minimum(0.0, empty - u)))
                    if empty < 0
                    else np.zeros(len(u))
                )
                values.append(w[j] * ratio / (-np.expm1(empty) if empty < 0 else 1.0))
            take, _ = pooled(values)
            union = np.any(np.array([v[t] for v, t in zip(table, take, strict=True)]), 0)
        else:
            amount = used + available // len(laws)
            union = np.any([law.best([amount], locks).shown[0] for law in laws], 0)
        if int(union @ fees) > b:
            raise ArithmeticError("Duplicate charge in union")
        if extra:
            z = np.where(union, 1, locks)
            union = add_best(priority, cost, [b], z)[1][0]
        return union

    def choose(b, locks):
        z = np.zeros(n, np.int32) if locks is None else locks
        return np.stack([solve_at(k, z) for k in b])

    return optimize(choose, caps, n, rule)


def greedy(t, w, caps, power):
    value = 0.0
    mask = np.zeros(t.n, bool)
    out = []
    for cap in caps:
        b = cap - int(t.cost @ mask)
        while True:
            candidates = np.flatnonzero(~mask & (t.cost <= b))
            if not len(candidates):
                break
            trials = np.tile(mask, (len(candidates), 1))
            trials[np.arange(len(candidates)), candidates] = True
            scores = t.value(trials, w)
            k = np.argmax((scores - value) / t.cost[candidates] ** power)
            i = candidates[k]
            mask[i] = True
            value = scores[k]
            b -= t.cost[i]
        out.append(mask.copy())
    return np.stack(out)


def direct(t, p, q, margins, w, *, caps=CAPS):
    cost = t.cost
    laws = [Requirements(a, b, cost) for a, b in zip(p.T, q.T, strict=True)]
    rates = np.array([solve(h)[0] for h in laws]).T
    denom = np.maximum(margins.sum(0), 1.0e-14)
    energy = np.maximum(t.full, 1.0e-14)
    by_span = dict(
        each=margins.sum(1),
        signed=margins @ w,
        any_mark=-np.expm1(np.log1p(-margins).sum(1)),
        union=-np.expm1(np.log1p(-margins * w).sum(1)),
        fraction=margins @ (w / denom),
        unweighted=margins @ (1.0 / denom),
        separate_rates=(rates @ w) * cost,
        balanced_rates=(rates @ (w / energy)) * cost,
        independent_log=-np.log1p(-margins) @ w,
        independent_balanced=-np.log1p(-margins)
        @ (w / np.maximum(-np.log1p(-margins).sum(0), 1.0e-14)),
    )
    for k, v in by_span.items():
        for rule in RULES:
            yield k + rule, optimize(lambda b, z, v=v: add_best(v, cost, b, z)[1], caps, t.n, rule)
        for exponent in (0.0, 0.5, 1.0):
            yield (
                f"ratio_{k}_{exponent}",
                ordered_view(np.argsort(-v / cost**exponent, kind="stable"), cost, caps),
            )
    for k, v in {
        "log": w,
        "secant": w / energy,
        "unit_log": np.ones_like(w),
        "last_tangent": t.gradient(t.full, w),
    }.items():
        for rule in RULES:
            yield k + rule, optimize(lambda b, z, v=v: t.linear(v, b, z)[1], caps, t.n, rule)
    for power in (0.0, 1.0):
        yield f"marginal_{power}", greedy(t, w, caps, power)
    for spread in (False, True):
        for extra in (False, True):
            for rule in RULES:
                name = ("split" if spread else "equal") + ("_refill" if extra else "") + rule
                yield name, separate(laws, cost, w, caps, rule, spread, extra, by_span["fraction"])


def price_views(p, q, cost, w, *, steps=128, tol=1.0e-6, log=None, caps=CAPS):
    law = Menu(p, q, w)
    proof = law.releases(cost, tol=tol, steps=steps, log=log)
    displays = {
        k: render(law, proof, cost, caps, k)
        for k in ("price", "greedy", "sum", "sum_reverse", "sum_single")
    }
    return proof, displays


def answer_key(marked, cost, eligible, caps):
    """Count complete answers by an exact subset transform over the small audience."""
    c = np.asarray(cost)
    y = np.asarray(marked)
    w = np.asarray(eligible)
    if (
        y.ndim != 2
        or y.dtype.kind != "b"
        or c.shape != (len(y),)
        or y.shape[1] > 20
        or w.dtype.kind != "b"
        or w.shape != (y.shape[1],)
        or c.dtype.kind not in "iu"
        or np.any(c <= 0)
        or np.any(c > 2**31 - 1)
    ):
        raise ValueError("Check marked positions, costs and topics")
    y = y[:, w & y.any(0)]
    k = y.shape[1]
    ids = y @ (1 << np.arange(k))
    p = np.zeros(1 << k, dtype=np.int64)
    np.add.at(p, ids, c)
    for i in range(k):
        a = p.reshape(-1, 2, 1 << i)
        a[:, 1] += a[:, 0]
    # The complement consists of spans whose incidence is a subset of the omitted topics.
    fees = int(c.sum()) - p[::-1]
    count = np.bitwise_count(np.arange(1 << k))
    cheapest = np.full(k + 1, int(c.sum()) + 1, np.int64)
    np.minimum.at(cheapest, count, fees)
    shared = np.searchsorted(cheapest, caps, side="right") - 1
    repeated = np.searchsorted(np.sort(c @ y).cumsum(), caps, side="right")
    if np.any(shared < repeated):
        raise ArithmeticError("Sharing cannot reduce this ceiling")
    return shared, repeated, cheapest
