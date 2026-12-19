"""Test a conditional lexical model as an extra signal for the more expensive reader."""

import sys
from time import perf_counter

import numpy as np

from src.two_linear import Linear
from src.two_refine import OBSERVED
from src.two_titles import collapse
from src.twowiki import HOME

from .common import write
from .two_titles import tasks, train


def fit(release):
    begin = perf_counter()
    linear = Linear.load(release)
    x, y = [], []
    for q, key in tasks("stack", release=release):
        names = {t for t, _ in key}
        titles, blocks = collapse(q)
        chosen = [t for t in titles if t in names]
        lines = [s for t, s in zip(titles, blocks, strict=True) if t in names]
        if len(chosen) != len(names) or len(names) < 2:
            continue
        x.append(linear.coordinates(q.question, chosen, lines))
        y.extend((t, j) in key for t, a in zip(chosen, lines, strict=True) for j in range(len(a)))
    x = np.vstack(x)
    with np.load(HOME / f"level-{release}.npz") as f:
        if not np.array_equal(f["y"], y):
            raise ValueError("Check first-stage targets")
        a = f["x"]
    full = np.asfortranarray(np.column_stack((a[:, :-OBSERVED], x, a[:, -OBSERVED:])))
    print("assembled", release, x.shape, full.shape, perf_counter() - begin, flush=True)
    y = np.asarray(y, "i")
    results = [
        train(full, y, f"combo-{release}", 315, 6, 0.114, 11076),
        train(full[:, :-OBSERVED], y, f"plain-{release}", 315, 6, 0.114, 11076),
    ]
    write("twowiki_combo_" + release, results)


if __name__ == "__main__":
    for job in sys.argv[1:]:
        fit(job)
