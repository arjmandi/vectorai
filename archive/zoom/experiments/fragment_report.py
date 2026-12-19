"""Follow-up contrasts from existing per-book results, without touching any predictions."""

import json

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS

from .common import bootstrap, write


def contrast(d, k, x, y, extra):
    a = d[d.method == x].set_index("book").sort_index()
    b = d[d.method == y].set_index("book").sort_index()
    assert a.index.equals(b.index) and a.index.is_unique and np.array_equal(a.n, b.n)
    diff = (a[k] - b[k]).to_numpy()
    theta, lo, hi = bootstrap(diff, a.index.to_numpy(), 5000)
    leave = (np.sum(diff) - diff) / (len(diff) - 1)
    return dict(
        **extra,
        method=x,
        control=y,
        metric=k,
        n=int(a.n.sum()),
        books=len(a),
        a=a[k].mean(),
        b=b[k].mean(),
        gain=theta,
        lo=lo,
        hi=hi,
        weakest=leave.min(),
        highest=leave.max(),
        positive=int(sum(diff > 0)),
        negative=int(sum(diff < 0)),
    )


def words():
    d = pd.read_csv(RESULTS / "completion_words_test_books.csv")
    selected = json.loads((OUT / "completion-words.json").read_text())["pick"]
    rows = []
    for (name, cap), panel in d.groupby(["subset", "cap"]):
        for target in ("full", "fraction"):
            x = selected["new"][target]
            for control in ("full", "fraction"):
                y = selected["earlier"][control]
                for k in ("full", "fraction", "words", "shown"):
                    meta = dict(subset=name, cap=cap, goal=target, prior=control)
                    rows.append(contrast(panel, k, x, y, meta))
    write("completion_words_extra", rows)


def balance():
    d = pd.read_csv(RESULTS / "balance_test_calibration.csv")
    rows = []
    for key, panel in d[d.book != 37].groupby("method"):
        t = panel.drop(columns="method").rename(columns={"law": "method"})
        for x, y in (("balanced", "single"), ("balanced", "mixture"), ("mixture", "single")):
            for k in ("nll", "brier", "fraction_brier"):
                rows.append(contrast(t, k, x, y, dict(reader=key)))
    write("balance_calibration_diff", rows)


if __name__ == "__main__":
    words()
    balance()
