import numpy as np
import pandas as pd
import pytest

from experiments.common import hull
from experiments.reread_eval import best_static
from experiments.reread_plan import BLOCK, CONFIGS, allocate, simple, strategy


@pytest.mark.parametrize("seed", range(80))
def test_best_mixture_is_exact(seed):
    rng = np.random.default_rng(seed)
    t = np.r_[0, rng.integers(1, 100, size=30)]
    acc = rng.integers(0, 30, size=31)
    df = pd.DataFrame(dict(method=np.arange(31), tokens=t, complete=acc))
    for budget in [0, 36, 55.25, 99, 150]:
        i, j, p = best_static(df, "complete", budget)
        i, j = int(i), int(j)
        assert 0 <= p <= 1
        assert p * t[i] + (1 - p) * t[j] <= budget + 1e-10
        assert p * acc[i] + (1 - p) * acc[j] == pytest.approx(hull(t, acc, budget)[0])


def fake(seed):
    rng = np.random.default_rng(seed)
    n = BLOCK + 3
    q = np.zeros((n, 5, 5))
    q[:, 1, 1] = 0.4
    q[:, 4, 2] = 0.35
    q[:, 3, 3] = 0.25
    d = {k: q for k in ("predicted", "common", "independent")}
    d["odds"] = np.exp(rng.normal(size=(n, 32)))
    for k in ["negative", "local", "separate", "pooled", "pooled_negative"]:
        d[k] = rng.dirichlet([1, 1, 1], (n, 32))
    return d, rng.integers(32, 385, size=(n, 32))


@pytest.mark.parametrize("name", [*CONFIGS, "rank", "uncertain", "edge"])
@pytest.mark.parametrize("cap", [1, 2, 4])
def test_future_block_cannot_change_schedule(name, cap):
    a, cost = fake(192)
    options = ["batch", "sum" if name in CONFIGS else "simple"]
    for mode in options:
        _, order, value = strategy(a, cost, name, mode)
        paid, quota = allocate(order, cost, value, cap)
        assert cost[paid].sum() <= quota <= cost.sum() * cap / 8
        _, short, score = strategy({k: z[:BLOCK] for k, z in a.items()}, cost[:BLOCK], name, mode)
        observed, limit = allocate(short, cost[:BLOCK], score, cap)
        assert cost[:BLOCK][observed].sum() <= limit
        np.testing.assert_array_equal(observed, paid[:BLOCK])


def test_flat_scores_allow_the_edge_control():
    cost = np.full((17, 32), 384)
    d, _ = fake(42)
    d = {k: v[:17] for k, v in d.items()}
    w = d["odds"] = np.ones_like(cost)
    order, _ = simple(w, cost)["edge"]
    _, rank, points = strategy(d, cost, "edge", "simple")
    np.testing.assert_array_equal(order, rank)
    assert points.max() == 32
    mask, limit = allocate(order, cost, points, 2)
    assert cost[mask].sum() == limit
