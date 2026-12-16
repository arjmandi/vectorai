from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from src.rungs_grade import COMPARISONS, effects, fixed, oracle, rate


def slow(counts, cost, cap):
    # Enumerate vertices including a fractional move on one row.
    best = Fraction()
    for seq in product((0, 1, 2), repeat=len(cost)):
        used = sum(c * k for c, k in zip(cost, seq, strict=True))
        if used > cap:
            continue
        num, den = counts[np.arange(len(cost)), seq].sum(0).tolist()
        best = max(best, Fraction(num, den))
        for i, t in enumerate(seq):
            for high in range(t + 1, 3):
                w = int((high - t) * cost[i])
                part = min(int(cap - used), w)
                x, y = (counts[i, high] - counts[i, t]).tolist()
                best = max(best, Fraction(num * w + part * x, den * w + part * y))
    return best


@pytest.mark.parametrize("seed", range(40))
def test_privileged(seed):
    rng = np.random.default_rng(seed)
    n = 4
    costs = rng.integers(1, 10, size=n)
    cap = rng.integers(0, 2 * costs.sum() + 1)
    z = rng.integers(0, 10, size=(n, 3, 2))
    z[:, :, 1] += z[:, :, 0] + 1
    out = oracle(z, costs, cap)
    assert out["used"] <= cap
    assert Fraction(out["num"], out["den"]) == slow(z, costs, cap)
    y = fixed(z.sum(0, keepdims=True), [1, 2, 3], 1 + cap / costs.sum())[0][0]
    assert out["exact"] + 1e-12 >= y


def test_mix():
    z = np.array([[[1, 4], [6, 8], [5, 6]]])
    out = fixed(z, [1, 2, 3], 1.5)
    assert tuple(float(v[0]) for v in out) == pytest.approx((3.5 / 6, 0, 1, 0.5))
    with pytest.raises(ValueError):
        fixed(z, [1, 2, 3], 3.5)


def test_paired():
    rng = np.random.default_rng(12)
    n = 23
    x = rng.integers(1, 10, size=(n, 5, 3))
    x[:, :, 0] = np.minimum(x[:, :, 1], x[:, :, 2])
    raw = rate(x)
    cost = rng.integers(2, 5, n)
    times = cost * rng.integers(1, 3, n)
    d = [1, 2, 3, 1, 3]
    scores = {t: raw[:, j % 5] for j, t in enumerate(["index", *COMPARISONS]) if t != "fixed"}
    groups = np.arange(n) % 4
    diff = effects(groups, raw, d, cost, times, scores, repetitions=30, seed=3)
    assert len(diff) == 10 and diff[1]["control"] == "fixed"
    assert all(v["sources"] == 4 for v in diff)
    unit = np.random.default_rng(3)
    v = []
    for _ in range(30):
        ix = np.concatenate([np.where(groups == i)[0] for i in unit.integers(4, size=4)])
        a, b = raw[ix, 0].sum(0)
        value = fixed(raw[ix].sum(0, keepdims=True), d, times[ix].sum() / cost[ix].sum())[0][0]
        v.append(a / b - value)
    assert np.quantile(v, 0.025) == pytest.approx(diff[1]["low95"])
