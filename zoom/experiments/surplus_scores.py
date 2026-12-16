"""Nested out-of-work predictions. Never learn choices on the answers used to fit a scorer."""

import argparse
from hashlib import sha256
from itertools import combinations
from time import perf_counter

import numpy as np

from src.data import CACHE
from src.vertex_study import verify

from .common import write
from .jury_fit import data_for, fit, truth
from .jury_inputs import PANELS

HOME = CACHE / "surplus"


def arrays(book):
    work = np.unique(book)
    if len(work) != 19:
        raise ValueError("Check work partition")
    for test in work:
        inside = work[work != test]
        inner = np.full(len(book), -1, "i")
        for group in range(6):
            inner[np.isin(book, inside[group::6])] = group
        if not np.array_equal(inner < 0, book == test):
            raise ArithmeticError("Outer membership changed")
        yield int(test), inner


def assignments(inner):
    """Reuse the fit on twelve books to predict both excluded groups."""
    groups = range(6)
    for k in groups:
        yield (k,), (inner >= 0) & (inner != k), inner == k
    for a, b in combinations(groups, 2):
        test = (inner == a) | (inner == b)
        yield (a, b), (inner >= 0) & ~test, test


def fingerprint(y):
    return sha256(np.ascontiguousarray(y).view("u1")).hexdigest()


def score_work(book, inner, x, y):
    nested = np.full((7, *y.shape), np.nan)
    records = []
    for group, train, test in assignments(inner):
        keep = inner >= 0
        if np.any(train & test) or np.any((train | test) != keep):
            raise ValueError("Invalid training split")
        assert len(np.unique(book[train])) == 18 - 3 * len(group)
        start = perf_counter()
        pred = fit(x[keep], y[keep], train[keep], test[keep])
        if len(group) == 1:
            nested[0, test] = pred
        else:
            a, b = group
            nested[a + 1, inner == b] = pred[inner[test] == b]
            nested[b + 1, inner == a] = pred[inner[test] == a]
        records.append(
            dict(
                excluded="_".join(map(str, group)),
                train=int(train.sum()),
                test=int(test.sum()),
                seconds=perf_counter() - start,
                sha256=fingerprint(pred),
            )
        )
    for k in range(7):
        valid = (inner >= 0) & ((inner != k - 1) if k else True)
        if not np.all(np.isfinite(nested[k, valid])) or not np.all(np.isnan(nested[k, ~valid])):
            raise ArithmeticError("Missing or forbidden prediction")
    return records, nested


def report(panel, pilot=False):
    for manifest in ("SURPLUS-PLAN", "SURPLUS-PRICE", "JURY", "JURY-INPUTS", "JURY-FITTED"):
        verify(manifest + ".sha256")
    data = data_for(panel)
    book = data["ids"] // 100000
    y = truth(panel, data["ids"])
    HOME.mkdir(exist_ok=True, parents=True)
    records = []
    for work, inner in arrays(book):
        start = perf_counter()
        rec, prediction = score_work(book, inner, data["single"], y)
        if pilot:
            print(
                "pilot", panel, work, len(rec), prediction.shape, perf_counter() - start, flush=True
            )
            return
        np.save(HOME / f"{panel}-{work}.npy", prediction)
        records.extend(dict(work=work, **row, archive=fingerprint(prediction)) for row in rec)
        print(panel, work, round(perf_counter() - start, 3), flush=True)
    write("surplus_nested_" + panel, records)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("panel", choices=PANELS)
    p.add_argument("--pilot", action="store_true")
    x = p.parse_args()
    report(x.panel, x.pilot)
