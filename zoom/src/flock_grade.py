"""Price the stronger opening for every queue and test the registered comparisons."""

from types import SimpleNamespace

import numpy as np

from .breadth import first
from .extent import BASE, BUDGET
from .extent_grade import FIELDS, grade
from .flock_view import preserve, protect
from .shelves_grade import resamples, titles
from .vertex_score import indices

SHARED = ("incoming", "single", "online")
GRADES = ("fixed", "reuse", "floor", "protected")
ROSTER = (("primary", 0), ("primary", 1), ("four", 0), ("four", 1), ("one", 0))


def versions(name, rank, paid):
    yield name + "_fixed", rank
    yield name + "_reuse", rank
    yield name + "_floor", rank
    yield name + "_protected", preserve(rank, paid)


def set_rows(record, labels):
    return first(labels.support, labels.need, record)


def shelf(rows, book, mask, old):
    panel = SimpleNamespace(book=book, ticket=np.arange(len(book)))
    new = protect(old, panel)
    table = []
    levels = []
    result = {}
    for name, q in rows.items():
        w = (
            old
            if name.endswith("_reuse")
            else new
            if name.endswith(("_protected", "_floor"))
            else np.broadcast_to(BUDGET, old.shape)
        )
        v, c = grade(q, w, book, mask)
        if not np.array_equal(w.sum(0), len(book) * BUDGET) or np.min(np.diff(v, axis=1)) < -1e-12:
            raise ArithmeticError("Lost position or overdrawn")
        result[name] = v
        for i, line in enumerate(v.mean(0)):
            table.append(
                dict(
                    method=name,
                    width=BUDGET[i],
                    hits=c[i, 0],
                    hits4=c[i, 1],
                    hits1=c[i, 2],
                    **dict(zip(FIELDS, line, strict=True)),
                )
            )
    goal = result["paid"][:, -1, :5].mean(0)
    for k, v in result.items():
        for tol in (0.0, 0.01):
            hit = v[:, :, :5].mean(0) >= goal - tol - 1e-12

            def when(z):
                return BUDGET[np.flatnonzero(z)[0]] if z.any() else 0

            levels.append(
                dict(
                    method=k,
                    tolerance=tol,
                    four_goals=when(hit[:, :4].all(1)),
                    five_goals=when(hit.all(1)),
                    single=when(hit[:, 4]),
                )
            )
    return table, levels, result


def paired(screens, shelves, book, masks, draws=20000):
    labels = []
    values = []

    def pair(method, other, group, view, width):
        ix, sizes = indices(book, masks[group])
        x = screens[method, view, width][ix, 0]
        y = screens[other, view, width][ix, 0]
        labels.append((method, other, view, width, group, "complete"))
        values.append(titles(x - y, sizes))

    for other in ("single", "popular", "exclude", "batch", "average", "paid", "incoming"):
        pair("online", other, "four", "rank", 32)
    for other in ("single", "paid", "incoming"):
        for group in ("primary", "one"):
            pair("online", other, group, "rank", 32)
        for group in ("primary", "four"):
            pair("online", other, group, "zoom", 4096)
    for other, depth in (("paid", 512), ("incoming_reuse", 256)):
        for j, (group, column) in enumerate(ROSTER):
            labels.append(
                (
                    "online_protected",
                    other,
                    "shelf",
                    256,
                    group,
                    "complete" if not column else "coverage",
                )
            )
            values.append(
                shelves["online_protected"][:, 256 - BASE, j] - shelves[other][:, depth - BASE, j]
            )
    v = np.stack(values, axis=1)
    n, m = v.shape
    if n != 19 or m != 29:
        raise ArithmeticError("Check family size")
    paired = resamples(np.random.default_rng(8924), "title", [1] * n, draws) @ v
    mean = v.mean(0)
    low, high = np.quantile(paired, (0.025, 0.975), axis=0)
    cut = np.quantile(np.max(abs(paired - mean), axis=1), 0.95)
    return [
        dict(
            method=k,
            against=q,
            view=a,
            width=b,
            other_width=512 if a == "shelf" and q == "paid" else b,
            subset=g,
            term=t,
            n=n,
            tests=m,
            draws=draws,
            change=mean[j],
            low95=low[j],
            high95=high[j],
            radius=cut,
            low=mean[j] - cut,
            high=mean[j] + cut,
        )
        for j, (k, q, a, b, g, t) in enumerate(labels)
    ]
