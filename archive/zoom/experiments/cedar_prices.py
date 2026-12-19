"""Fixed-count and expected-mixture comparisons in both work currencies."""

import numpy as np

from src.grove import SOURCE
from src.guten import check
from src.sparse_frontier import Hull

from .cedar_fixed import FIXED, load
from .defer_prices import verify_lp
from .defer_report import band, div


def panel(kind):
    names, data = load()
    check(kind in ("tokens", "macs"))
    if kind == "tokens":
        indices = [names.index((SOURCE, f"fixed{j}")) for j in range(33)]
    else:
        indices = list(range(FIXED))
    return [".".join(names[i]) for i in indices], data[kind][:, indices], data["hits"][:, indices]


def estimate(kind, draws, raw, accounts, fixed=None):
    """accounts is {label: (book-level hits, book-level cost)}."""
    options, cost, scores = panel(kind) if fixed is None else fixed
    check(cost.shape == scores.shape == (60, len(options)) and len(set(options)) == len(options))
    check(raw.shape == (60,) and draws.shape[1] == 60 and np.all(draws[0] == 1))
    units = 1e9 if kind == "macs" else 1e6
    base = draws @ raw
    x = draws @ cost
    y = draws @ scores
    best = y.max(1)
    target = base - 54
    strict = np.maximum(base, best) - 54
    envelope = Hull(x, y)
    records = []
    segments = []

    def point(label, what, seg):
        z = seg.endpoint(options, x, y)
        segments.append(dict(panel=kind, method=label, test=what, cost=z.pop("tokens"), **z))

    def goal(level, name):
        m = envelope.pay(level)
        v = np.where(y >= level[:, None], x, np.inf)
        pure = v.min(1)
        check(np.all(np.isfinite(pure) == np.isfinite(m.value)))
        ok = np.isfinite(pure)
        check((pure[ok] + 0.1 >= m.value[ok]).all())
        if ok[0]:
            verify_lp(5400 - y[0], -x[0] / units, 5400 - level[0], -m.value[0] / units)
            leader = options[int(np.argmin(v[0]))]
        else:
            leader = None
        point("all", name, m)
        return pure, m.value, leader

    p, low, first = goal(target, "floor")
    q, high, second = goal(strict, "strict")
    check(target[0] == 2682)
    for label, (counts, prices) in accounts.items():
        check(counts.shape == prices.shape == (60,))
        hits = draws @ counts
        work = draws @ prices
        u = envelope.earn(work)
        v = envelope.pay(hits)
        verify_lp(x[0] / units, y[0], work[0] / units, u.value[0])
        if np.isfinite(v.value[0]):
            verify_lp(5400 - y[0], -x[0] / units, 5400 - hits[0], -v.value[0] / units)
        point(label, "same_work", u)
        point(label, "same_hits", v)
        original = band("change", (hits - base) / 54)
        strongest = band("strongest", (hits - best) / 54)
        quality = band("gain", (hits - u.value) / 54)
        rate = band("strict_ratio", div(high, work))
        reliable = (
            hits[0] >= strict[0]
            and original["change_low"] >= -1
            and strongest["strongest_low"] >= -1
            and quality["gain_low"] > 0
            and rate["strict_ratio_n"] == len(draws) - 1
            and rate["strict_ratio_low"] >= 2
        )

        def number(z):
            return float(z[0]) if np.isfinite(z[0]) else None

        records.append(
            dict(
                panel=kind,
                method=label,
                controls=len(options),
                hits=int(hits[0]),
                spent=int(work[0]),
                floor=int(target[0]),
                strict=int(strict[0]),
                best=options[int(y[0].argmax())],
                peak=int(best[0]),
                first=first,
                second=second,
                pure=number(p),
                mixed=number(low),
                strict_pure=number(q),
                strict_mixed=number(high),
                passed=int(hits[0] >= target[0]),
                higher=int(hits[0] >= strict[0]),
                qualifies=int((hits[1:] >= strict[1:]).sum()),
                reliable=int(reliable),
                **original,
                **strongest,
                **quality,
                **rate,
                **band("fixed_ratio", div(p, work)),
                **band("mix_ratio", div(low, work)),
                **band("same_hits", div(v.value, work)),
            )
        )
    return records, segments
