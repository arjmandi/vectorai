"""Replay each retained commitment. Use integer arithmetic at all observed price changes."""

import numpy as np

from src.carry import METHODS
from src.edge_data import digest
from src.rooted_features import patterns
from src.shelves_grade import resamples
from src.shelves_grade import titles as work_means
from src.tariff import GRID, audit, cuts, integer, price, steps, winning
from src.tariff_scan import STATIC, empty, event, extrema, hindsight, price_panel
from src.vertex_data import titles
from src.vertex_score import indices
from src.vertex_study import verify

from .carry_grade import policies
from .carry_plan import THRESHOLD, policy_file, source
from .common import write
from .rooted_data import tab
from .tariff_plan import file, seals


def static(b, menus, cost, words, state):
    out = {}
    with np.load(policy_file(b), allow_pickle=False) as t:
        for name in STATIC:
            k = {"unpriced": "adaptive", "fixed_unpriced": "fixed", "strict": "adaptive"}.get(
                name, name
            )
            family = "exact" if name == "strict" else "main"
            routes = t["machine_" + family + "_r"][:, METHODS.index(k)]
            v = price(menus, cost, words, routes)
            actual = v[np.arange(len(state)), state]
            out[name] = np.repeat(actual[:, None, :], len(GRID), axis=1)
    return out


def chosen(data):
    """Use only the selected deployment price for the planned uncertainty calculation."""
    j = GRID.index(32)
    return {k: v[:, j].sum(1) / 4 for k, v in data.items()}


def paired(data, book):
    idx, sizes = indices(book, np.full(len(book), True, dtype=bool))
    rows = chosen(data)
    weights = resamples(np.random.default_rng(71017), "title", sizes, 20000)
    out = []
    for k in ("fixed", "reduction", "unpriced", "strict", "all", "lower"):
        diff = rows[k] - rows["adaptive"]
        v = work_means(diff[idx], sizes)
        stats = weights @ v
        lo, hi, a, b = np.quantile(stats, [0.025, 0.975, 0.025 / 3, 1 - 0.025 / 3])
        main = k in ("fixed", "reduction", "unpriced")
        out.append(
            dict(
                quote=1,
                left=k,
                right="adaptive",
                primary=int(main),
                works=len(sizes),
                saving=v.mean(),
                low=lo,
                high=hi,
                adjusted_low=a if main else "",
                adjusted_high=b if main else "",
                wins=(diff > 0).sum(),
                losses=(diff < 0).sum(),
                same=(diff == 0).sum(),
            )
        )
    return out


def read_book(x, orders, cost, fn, row, changes, initial):
    given = orders["given"]
    p = integer(orders["mass"])
    with np.load(file(x.book), allow_pickle=False) as t:
        trace, line, tape = t["trace"], t["line"], t["tape"]
    chart = audit(given, p, cost, x.cost, trace, line, tape)
    if row["review"] != digest(fn):
        raise ValueError("Check second reader archive")
    with np.load(fn, allow_pickle=False) as t:
        z = t["z"][:, :3].astype(float)
    if not np.isfinite(z).all():
        raise ValueError("Invalid actual response")
    actual = patterns(z >= THRESHOLD)
    result = static(x.book, given, cost, x.cost, actual)
    n = len(p)
    for k in ("adaptive", "fixed", "lower"):
        result[k] = np.full((n, len(GRID), 3), -1, np.int64)
    small, required = hindsight(given, cost, x.cost, actual)
    for i, low in enumerate(small):
        knots = list(steps(low))
        event(changes, initial, "lower", knots, low)
        for t, k in enumerate(GRID):
            a, b = min(low, key=lambda v: (v[0] * 32 + v[1] * k, v[1]))
            result["lower"][i, t] = a, b - int(required[i]), required[i]
    for k in STATIC:
        v = result[k][:, 0, :].sum(0)
        event(changes, initial, k, [], [(int(v[0]), int(v[1] + v[2]))])
    details = []
    for i, kind, slice_ in cuts(trace):
        scores = line[slice_]
        realized = chart[slice_, actual[i], :]
        if not np.all(realized[:, 2] == required[i]):
            raise ArithmeticError("Disagreement on reference")
        knots = list(steps(scores))
        points = [(int(a), int(b + c)) for a, b, c in realized]
        event(changes, initial, kind, knots, points)
        for j, k in enumerate(GRID):
            result[kind][i, j] = realized[winning(scores, k)]
        delta = np.diff(realized[:, :2], axis=0)
        ups = delta[:, 1] > 0
        change = [
            int(a) * x.denominator + int(b) * x.numerator
            for (a, b), x in zip(delta, knots, strict=True)
        ]
        details.append(
            dict(
                kind=kind,
                steps=len(delta),
                reversals=ups.sum(),
                affected=ups.any(),
                higher=sum(v > 0 for v in change),
                lower=sum(v < 0 for v in change),
                max_words=delta[:, 1].max(initial=0) / 4,
                free=len(small[i]),
            )
        )
    summary = []
    for kind in ("adaptive", "fixed"):
        records = [item for item in details if item["kind"] == kind]
        summary.append(
            dict(
                book=x.book,
                method=kind,
                n=n,
                **{
                    k: sum(v[k] for v in records)
                    for k in ("steps", "reversals", "affected", "higher", "lower", "free")
                },
                max_words=max(v["max_words"] for v in records),
            )
        )
    if any((v < 0).any() for v in result.values()):
        raise ArithmeticError("Missing or negative cost")
    return result, summary


def main():
    seals()
    old = policies()
    verify("TARIFF-ROUTES.sha256", ("results/tariff_routes.csv",))
    rows = tab("tariff_routes")
    if tuple(int(x["book"]) for x in rows) != titles("test"):
        raise ValueError("Incomplete price panel")
    for x, y in zip(rows, old, strict=True):
        if x["sha256"] != digest(file(int(x["book"]))) or x["review"] != y["review"]:
            raise ValueError("Data changed")
    changes, initial = empty()
    result = []
    records = []
    books = []
    for (x, orders, cost, fn), row in zip(source("test"), rows, strict=True):
        values, a = read_book(x, orders, cost, fn, row, changes, initial)
        result.append(values)
        records.extend(a)
        books.append(np.full(len(x.qs), x.book))
        print("replay", x.book, len(changes), flush=True)
    data = {k: np.concatenate([v[k] for v in result]) for k in result[0]}
    billing = price_panel(data)
    intervals = extrema(changes, initial)
    confidence = paired(data, np.concatenate(books))
    write("tariff_costs", billing)
    write("tariff_switches", records)
    write("tariff_extremes", intervals)
    write("tariff_paired", confidence)
    for r in intervals:
        if r["extreme"] == "max" and r["method"] in ("further", "cheapest", "fixed"):
            print(r, flush=True)


if __name__ == "__main__":
    main()
