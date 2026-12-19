"""Rows indexed by question, ordered prefix and reply. Fold by whole works only."""

import numpy as np

from .lily import components, sequence

PIVOTS = list(sequence(128, 6))[-1][0]
TASKS = ("moment", "membership", "length", "direct")


def check(ok):
    if not ok:
        raise ValueError("Invalid training projection")


def starts(size):
    z = np.asarray(size)
    check(z.ndim == 1 and len(z) > 0 and z.dtype.kind in "iu" and np.all(z >= 0))
    return np.cumsum(z, dtype=np.int64) - z


def reduce(rows, size):
    """Sum the rows assigned to each prefix, including zero-length prefixes."""
    i = starts(size)
    check(len(rows) == sum(map(int, size)))
    out = np.zeros((len(size), *rows.shape[1:]), np.float64)
    nz = size > 0
    if np.any(nz):
        out[nz] = np.add.reduceat(rows, i[nz], axis=0, dtype=np.float64)
    return out


def tasks(data, grades):
    h = data["question"]
    sized = data["mask"]
    k = data["n"]
    w = data["weight"]
    nonempty = sized > 0
    tok = np.repeat(h, sized)
    cand = np.repeat(h, k)
    addr = data["address"]
    check(np.array_equal(addr, data["prefix"][data["prefix"] >= 0]))
    check(np.min(w) > 0 and np.all(data["ref"] >= 0))
    check(grades.shape == data["lengths"].shape and np.all(grades[data["empty"]] == 0))
    book = data["ids"] // 100000
    check(book.min() >= 0)
    prop = np.repeat(w / np.maximum(sized, 1), sized)
    hit = data["hit"].astype(float)
    cols, _ = components(np.maximum(1, data["ref"]), PIVOTS)
    y = cols[tok] * hit[:, None]
    avg = reduce(data["x"], sized)[nonempty] / sized[nonempty, None]
    return {
        "moment": (data["x"], y, prop, book[tok]),
        "membership": (data["x"], hit, prop, book[tok]),
        "length": (avg.astype("f"), data["ref"][h[nonempty]], w[nonempty], book[h[nonempty]]),
        "direct": (data["choice"], grades[cand, addr], np.repeat(w / k, k), book[cand]),
    }


def fit(task, held, estimator):
    x, y, weight, book = task
    test = book == held
    train = ~test
    distinct = set(book)
    check(len(distinct) >= 2 and held in distinct and len(set(book[train])) == len(distinct) - 1)
    check(len(x) == len(y) == len(train) == len(weight) and (weight > 0).all())
    w = weight[train]
    estimator.fit(x[train], y[train], sample_weight=w / w.mean())
    out = estimator.predict(x[test], thread_count=1)
    check(out.shape == (test.sum(), *y.shape[1:]) and np.isfinite(out).all())
    return test, out
