"""Exact expected distinct-term credit from gaps between actual word matches."""

from itertools import combinations, product

import numpy as np

from .native import extension

RATES = np.array([0.5, 0.125, 1 / 32])
MODES = ("bag", "distance", "pairs", "subsets", "full")


def columns(kind):
    mode = MODES.index(kind)
    group = list(range(10))
    for b in (10, 20, 30):
        if mode in (1, 2, 4):
            group.extend(range(b, b + 4))
        if mode in (2, 3, 4):
            group.extend(range(b + 4, b + 8))
        if mode >= 3:
            group.extend((b + 8, b + 9))
    return np.array(group, dtype=int)


def positional(bank, rates=RATES):
    return extension("coincidence").Intervals(bank.ptr, bank.idx, bank.weights, rates)


def effective(rates, steps):
    """Equivalent rate for a uniform Euler or backward Euler subdivision per word."""
    r = np.asarray(rates, "d")
    if (
        type(steps) is not int
        or steps <= 0
        or np.any(r < 0)
        or np.any(r >= steps)
        or not np.isfinite(r).all()
    ):
        raise ValueError("Check integration grid")
    return -steps * np.log1p(-r / steps), steps * np.log1p(r / steps)


def enumerate_cuts(q, d, weights, rates=RATES):
    """Independent tiny oracle. Sum over every cut pattern and all choices of types."""
    if len(d) > 13:
        raise ValueError("The reference scales exponentially")
    qpos = {}
    for i, t in enumerate(q):
        if t >= 0 and weights[t] > 0 and len(qpos) < 80:
            qpos.setdefault(t, i)
    hits = [(i, t) for i, t in enumerate(d) if t in qpos]
    seen = list(dict.fromkeys(t for _, t in hits))
    cap = sum(weights[k] for k in qpos)
    v = [weights[t] for t in seen]
    out = [
        len(qpos),
        cap,
        len(hits),
        sum(weights[t] for _, t in hits),
        sum(v),
        sum(x * x for x in v),
        len(v),
        sum(x * y for x, y in combinations(v, 2)),
        max(v, default=0),
        sum(v) / cap if cap else 0,
    ]
    for rate in rates:
        row = np.zeros(10)
        for (i, u), (j, t) in combinations(hits, 2):
            if t == u:
                continue
            val = weights[u] * weights[t] * np.exp(-rate * (j - i))
            row[0] += val
            row[1 if qpos[u] < qpos[t] else 2] += val * np.exp(-abs(qpos[u] - qpos[t]) / 4.0)
            row[3] = max(row[3], val)
        keep = np.exp(-rate)
        for edges in product((False, True), repeat=max(0, len(d) - 1)):
            prob = keep ** (len(edges) - sum(edges)) * (1 - keep) ** sum(edges)
            if prob == 0.0:
                continue
            start = 0
            for end in [*[i + 1 for i, e in enumerate(edges) if e], len(d)]:
                active = list(dict.fromkeys(k for k in d[start:end] if k in qpos))
                row[4] += prob * sum(weights[u] for u in active)
                for u, v in combinations(active, 2):
                    pair = prob * weights[u] * weights[v]
                    row[5] += pair
                    row[6 if qpos[u] < qpos[v] else 7] += pair * np.exp(
                        -abs(qpos[u] - qpos[v]) / 4.0
                    )
                for k in range(3, len(active) + 1):
                    for subset in combinations(active, k):
                        value = prob * np.prod([weights[u] for u in subset])
                        if k == 3:
                            row[8] += value
                        row[9] += value
                start = end
        row[9] = np.log1p(row[9])
        out.extend(row)
    return np.asarray(out)
