"""Give each competing fixed-reader mixture the benefit of held-out cost and utility."""

import json
import sys

import numpy as np
import pandas as pd

from src.data import RESULTS

from .bid_eval import CHOICE, LEVELS
from .common import hull as exhaustive
from .common import write
from .duet_eval import hull


def compare(x, y, pool, controls, draws):
    # Rows are title clusters. Use totals for tokens, equal weights for quality.
    x = x[controls + pool].to_numpy(dtype=float)
    y = y[controls + pool].to_numpy(dtype=float)
    n = len(controls)
    costs = draws @ x
    values = (draws @ y) / draws.sum(1, keepdims=True)
    gaps = np.empty((len(draws), len(pool)))
    for i, (a, b) in enumerate(zip(costs, values, strict=True)):
        pts = hull(a[:n], b[:n])
        assert a[pts[0]] <= a[n:].min()
        gaps[i] = b[n:] - np.interp(a[n:], a[pts], b[pts])
    lo, hi = np.quantile(gaps[1:], [0.025, 0.975], axis=0)
    for k, key in enumerate(pool):
        cost = costs[0, n + k]
        mean = values[0, n + k]
        other, i, j, share = exhaustive(costs[0, :n], values[0, :n], cost)
        np.testing.assert_allclose(mean - other, gaps[0, k], atol=1e-12)
        yield dict(
            method=key,
            mean=mean,
            tokens=int(cost),
            competing=len(controls),
            low=controls[i],
            high=controls[j],
            low_share=share,
            other=other,
            delta=gaps[0, k],
            lo=lo[k],
            hi=hi[k],
        )


def run(part):
    config = json.loads(CHOICE.read_text())
    source = pd.read_csv(RESULTS / f"bid_{part}_books.csv")
    quality = source[source.subset == "primary"]
    cost = source[source.subset == "denominator"].pivot(
        index="book", columns="method", values="tokens"
    )
    if part == "test":
        cost = cost.rename(index={37: 35}).groupby(level=0).sum()
    assert not cost.isna().any().any()
    assert cost.min(axis=1).max() == 0
    m = len(cost)
    ids = np.random.default_rng(315).integers(m, size=(5000, m))
    draws = np.vstack([np.ones(m), (ids[:, :, None] == np.arange(m)).sum(1)])
    answer = []
    for family in ("start", "full", "any"):
        selection = config[family]
        pool = sorted(
            {
                selection[str(level)][k]
                for level in LEVELS
                for k in ("best", "simple", "exact", "alternate")
            }
        )
        if family == "any":
            pool = sorted(
                set(pool)
                | {
                    config[d]["4"][k]
                    for d in ("start", "full")
                    for k in ("best", "exact", "simple")
                }
            )
        controls = quality[quality["mode"].isin(["default", "none", "every", "strong", "fixed"])]
        if family != "any":
            controls = controls[controls.design == family]
        keys = sorted(set(controls.method))
        for field in ("complete", "fraction", "reward"):
            value = quality.pivot(index="book", columns="method", values=field)
            assert cost.index.equals(value.index) and not value.isna().any().any()
            for item in compare(cost, value, pool, keys, draws):
                answer.append(dict(pool=family, measure=field, **item))
    write(f"bid_{part}_hull", answer)
    a = pd.DataFrame(answer)
    print(a[(a.pool == "any") & a.method.str.endswith("_4")].round(5).to_string(index=False))


if __name__ == "__main__":
    run(sys.argv[1])
