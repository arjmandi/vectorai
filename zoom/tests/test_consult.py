from itertools import product

import numpy as np
import pytest

from src.consult import (
    ASK,
    DEPTHS,
    KINDS,
    RATES,
    additional,
    after,
    amounts,
    before,
    charges,
    depth,
    larger,
    payment,
    stage0,
    stage1,
    visible,
    vote,
)


def example(seed=71):
    rng = np.random.default_rng(seed)
    n = 17
    p = rng.normal(size=(n, 8))
    a = rng.normal(size=(n, 8, 6))
    a[:, :, :2] = [3, 5]
    q = np.arange(1, n + 1)
    cost = rng.integers(10, 340, size=p.shape) + q[:, None]
    return visible(p, a, cost, q)


@pytest.mark.parametrize("a,b", [*((j, j) for j in range(9)), *((ASK, j) for j in range(6))])
def test_sunk_cost(a, b):
    v = example()
    i = np.full(len(v.b), a)
    j = np.full(len(v.b), b)
    deep, short = payment(i, j)
    observed = charges(v, i, j)
    assert np.array_equal(short, depth(i))
    assert np.array_equal(deep, larger(j))
    for k in range(len(i)):
        t, s = deep[k], short[k]
        f = v.token[k, :t].sum()
        w = v.token[k, :s].sum()
        billed = ((f + 20 * t + 16 if t else 0) + 0.30 * (w + 20 * s + 16 if s else 0)) / 180
        np.testing.assert_allclose(observed[k], [t, s, f, w, billed])
        if i[k] == ASK:
            assert s == 1
        if a == ASK and b == 5:
            assert billed == pytest.approx(v.cost[k, 5])


@pytest.mark.parametrize("index,mode", list(product(range(len(RATES)), KINDS)))
def test_maximization(index, mode):
    v = example(index)
    rng = np.random.default_rng(index)
    n = len(v.b)
    u = rng.normal(size=(n, 8))
    bonus = rng.normal(size=n)
    y = before(u, v.cost, index, mode, bonus)
    d = rng.normal(size=(n, 5))
    a = after(d, v.cost, RATES[index])
    for k in range(n):
        best = [0, *u[k]]
        if mode == "large":
            best = best[:5]
        if mode in ("option", "expected"):
            best.append(bonus[k])
        oracle = np.argmax(
            [val - RATES[index] * v.cost[k, 5 if z == ASK else z] for z, val in enumerate(best)]
        )
        assert y[k] == (ASK if mode == "paid" else oracle)
        np.testing.assert_allclose(a[k], np.r_[0, d[k]] - RATES[index] * np.r_[v.cost[k, :5], 0])


@pytest.mark.parametrize("j", range(30))
def test_no_option_improvement_with_perfect_information(j):
    v = example(j)
    rng = np.random.default_rng(j)
    true = rng.normal(size=(len(v.b), 8))
    p = RATES[j % len(RATES)]
    branch = after(true[:, :5], v.cost, p).max(1) - p * v.cost[:, 5]
    informed = np.column_stack([np.zeros(len(v.b)), true]) - p * v.cost
    assert np.all(branch <= informed.max(1) + 1e-12)
    assert np.all(additional(v.cost)[:, 5] == 0)


def test_wrong_prices_and_visibility():
    v = example()
    for a, b in [(0, 2), (5, 8), (9, 6), (9, -1), (-1, 3), (10, 9)]:
        with pytest.raises(ValueError):
            payment(np.array([a]), np.array([b]))
    with pytest.raises(ValueError):
        amounts(-v.token)
    with pytest.raises(ValueError):
        v.append(np.array([0]), np.zeros((1, 2, 6)))
    with pytest.raises(ValueError):
        vote(v.b, np.zeros((len(v.b), 9, 6)), 1.0, 0.5)
    with pytest.raises(ValueError):
        before(np.ones((len(v.b), 8)), v.cost, 0, "option")
    idx = np.array([1, 5, 7])
    raw = np.tile([0, 2, 7, 3, 1, 1], (len(idx), 1))
    add = v.append(idx, raw)
    assert np.array_equal(add[:, : v.feature.shape[1]], v.feature[idx])
    assert np.array_equal(stage0(v, dict(mode="fixed", id=2), {}), np.full(len(v.b), 2))
    cfg = dict(mode="threshold", limit=4, null=0.5, id=1)
    assert (stage0(v, cfg, {}) == ASK).all()
    assert (stage1(v, idx, raw, cfg, {}) == 1).all()
    assert (stage1(v, idx, raw, dict(cfg, limit=2), {}) == 5).all()
    assert list(DEPTHS) == [1, 2, 4, 8]
