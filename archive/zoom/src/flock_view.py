"""Online and full-edition posterior rankings and a protected opening."""

import numpy as np

from .breadth import join
from .extent import BASE, BUDGET, LAST, batches
from .flock import POWERS, record
from .reciprocal_view import WIDTHS, Reading

MIX = (0.25, 0.5, 0.75)
HISTORY = ("online", "popular", "batch", "global")
FIXED = ("single", "exclude", "average")
HYBRID = ("online_mix", "single_mix")
METHODS = (*HISTORY, *FIXED, "matched", *HYBRID)
REFERENCES = ("paid", "incoming", "gradient")
PROTECT = 96


def posterior(t, batch):
    raw = record(t["probability"], t["count"], POWERS, batch)
    return {
        k: {p: raw[h, j] for j, p in enumerate(POWERS)}
        for h, k in enumerate(("batch", "global") if batch else ("online", "popular"))
    }


def ranks(x):
    """IDs in the common eligible array are already sorted."""
    order = np.argsort(-x, axis=1, kind="stable")
    a = np.empty_like(order)
    np.put_along_axis(a, order, np.arange(1, x.shape[1] + 1)[None, :], axis=1)
    return a


def paid_part(t):
    if (
        t["paid"].shape != t["seen"].shape
        or t["seen"].dtype.kind != "b"
        or not np.isfinite(t["paid"]).all()
        or np.any(np.diff(t["ids"].astype("i8")) <= 0)
    ):
        raise ValueError("Check prior shortlist")
    return t["seen"] / (ranks(np.where(t["seen"], t["paid"], -np.inf)) + 32.0)


def mix(score, paid, share):
    return share * paid + (1.0 - share) / (32.0 + ranks(score))


def candidates(t):
    online = posterior(t, False)
    batch = posterior(t, True)
    base = t["probability"]
    prior = paid_part(t)
    return {
        **online,
        **batch,
        "single": {0: base},
        "exclude": {1: online["online"][1]},
        "average": {0.5: mix(t["score"], prior, 0.5)},
    }


def extra(t, book, parameter):
    a = parameter["online"]
    p = paid_part(t)
    return {
        "matched": {a: book["batch"][a]},
        **{
            name + "_mix": {w: mix(book[name][parameter[name]], p, w) for w in MIX}
            for name in ("online", "single")
        },
    }


def chosen(t, parameters):
    """One call per history direction. Return only the selected powers."""
    prior = paid_part(t)
    out = {"average": mix(t["score"], prior, 0.5), "single": t["probability"]}
    for use, requests in (
        (False, [("online", 0), ("exclude", 0), ("popular", 1)]),
        (True, [("matched", 0), ("batch", 0), ("global", 1)]),
    ):
        powers = sorted({parameters[k] for k, h in requests})
        obs = record(t["probability"], t["count"], powers, use)
        for k, h in requests:
            out[k] = obs[h, powers.index(parameters[k])]
    for k in ("online", "single"):
        out[k + "_mix"] = mix(out[k], prior, parameters[k + "_mix"])
    return out


def display(t, score, words, price):
    ids = t["ids"]
    if (
        not np.isfinite(score).all()
        or np.min(score) <= 0
        or not np.array_equal(ids, np.flatnonzero(words >= 30))
        or score.shape[1] != len(ids)
    ):
        raise ValueError("Check view scores")
    n = len(score)
    r = np.empty((n, LAST), "i")
    z = np.full((n, WIDTHS[-1] // 30), -1, "i")
    a = np.empty((n, len(WIDTHS)), "i")
    for j, u in enumerate(score):
        choice = Reading(ids, np.log(u))
        r[j] = choice.rank(LAST)
        path, ends = choice.menu(words, price)
        z[j, : len(path)] = path
        a[j] = ends
    return r, z, a


def preserve(first, paid):
    new = join(first[:, :32], paid)
    n = len(first)
    h = np.full((n, PROTECT), -1, dtype="i")
    for j in range(n):
        positions = np.isin(new[j], paid[j, :64])
        if positions.sum() != 64:
            raise ArithmeticError("Missing prior")
        m = max(32, int(np.flatnonzero(positions)[-1] + 1))
        h[j, :m] = new[j, :m]
    out = join(h, first)
    if not np.array_equal(out[:, :32], first[:, :32]):
        raise ArithmeticError("Lost first view")
    for j, v in enumerate(out):
        if not np.isin(paid[j, :64], v[:PROTECT]).all():
            raise ArithmeticError("Lost usual response")
    return out


def protect(width, panel, anchor=PROTECT):
    if (
        width.shape != (len(panel.book), len(BUDGET))
        or width.dtype.kind not in "ui"
        or width.min() < BASE
        or width.max() > LAST
        or not BASE <= anchor < LAST
        or np.any(np.diff(width.astype(int), axis=1) < 0)
    ):
        raise ValueError("Invalid old schedule")
    out = np.tile(BUDGET, (len(width), 1)).astype(np.uint16)
    units = np.arange(anchor + 1, LAST + 1)
    for k in batches(panel, 32):
        m = len(k)
        if not np.array_equal(width[k].sum(0), BUDGET * m):
            raise ArithmeticError("Wrong queue")
        when = np.array([np.searchsorted(row, units) for row in width[k]])
        i, j = np.indices(when.shape)
        seq = np.lexsort((i.ravel(), j.ravel(), when.ravel()))
        levels = np.empty(len(seq), int)
        levels[seq] = np.arange(len(seq)) // m
        count = np.bincount((levels + i.ravel() * len(units)), minlength=len(seq)).reshape(m, -1)
        out[k, anchor - BASE + 1 :] = anchor + count.cumsum(1)
        if not np.array_equal(out[k].sum(0), BUDGET * m):
            raise ArithmeticError("Overdrawn queue")
    return out
