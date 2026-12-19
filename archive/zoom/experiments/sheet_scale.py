"""Scale the linear prefix oracle, distinguished from the adaptive price solver."""

import gc
import resource
import sys
from time import perf_counter as clock

import numpy as np

from src.claim_mask import Requirements
from src.claim_mixture import Menu
from src.native import extension

from .common import write


def examples(n, d, kind):
    g = np.random.default_rng(815 + n + 1000 * d)
    p = np.empty((n, d))
    q = np.empty_like(p)
    for j in range(d):
        scale = 2 * (j + 1) / d
        p[:, j] = g.random(n) * (scale / n if kind == "rare" else 0.23)
        q[:, j] = p[:, j] + (1 - p[:, j]) * g.uniform(0.16, 0.98, n)
        q[::73, j] = p[::73, j]
    return p, q, np.ones(d) / d, g.permutation(n).astype("i")


def exercise(n, d, kind):
    p, q, w, idx = examples(n, d, kind)
    t = clock()
    x = Menu(p, q, w)
    warm = clock() - t
    costs = []
    for _ in range(3):
        t = clock()
        values = x.prefix(idx)
        costs.append(clock() - t)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    if abs(values[-1] - 1) > 1.0e-9 or (np.diff(values) < 0).any():
        raise ArithmeticError("Incorrect total")
    error = np.nan
    if n <= 512:
        panels = np.argsort(idx)[None, :] < np.arange(n + 1)[:, None]
        expected = np.zeros(n + 1)
        for j in range(d):
            law = Requirements(p[:, j], q[:, j], np.ones(n, int))
            f = law.evidence(panels)
            expected += np.exp(f) * (-np.expm1(f[0] - f)) * w[j] / (-np.expm1(f[0]))
        error = np.max(abs(values - expected))
        if error > 1.0e-10:
            raise ArithmeticError("Independent scan disagreement")
    return dict(
        shape=kind,
        n=n,
        questions=d,
        inputs=p.size,
        init=warm,
        first=costs[0],
        second=costs[1],
        third=costs[2],
        median=np.median(costs),
        rss=rss,
        output=values.nbytes,
        dense_mask_bytes=(n + 1) * n,
        error=error,
        total=values[-1],
        increments=np.count_nonzero(np.diff(values)),
        quarter=values[n // 4],
        middle=values[n // 2],
        most=values[n * 7 // 8],
    )


def run():
    extension("claim_mixture")
    rows = []
    for n in (64, 512, 8192, 65536, 262144, 1048576):
        for d in (1, 17):
            for shape in ("rare", "dense"):
                z = exercise(n, d, shape)
                rows.append(z)
                print(n, d, shape, round(z["median"], 5), z["rss"], z["increments"], flush=True)
                write("sheet_scale", rows)
                gc.collect()


if __name__ == "__main__":
    run()
