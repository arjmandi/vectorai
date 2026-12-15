from itertools import product

import numpy as np
import pytest
from scipy.special import softmax

from src.opportunity import fees
from src.paid_spans import DEPTH
from src.scan_budget import (
    Prefix,
    allocation,
    distribution,
    fields,
    passages,
    removal,
    resolve,
    work,
)


def make(seed=1, n=3):
    g = np.random.default_rng(seed)
    q = g.integers(1, 59, n)
    d = g.integers(1, 383, (n, 8))
    p = -np.sort(g.normal(size=(n, 8)) * 3, axis=1)
    h = g.normal(size=(n, 8, 6))
    h[:, :, 0] = 0
    h[:, :, 1] = 1
    a = dict(prior=p, head=h, lengths=d, question=q, starts=np.zeros_like(d), ends=np.ones_like(d))
    x = passages(p, d, q)
    return a, g.normal(size=x.shape[2])


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("unit", ["locations", "tokens"])
def test_optimum(seed, unit):
    a, c = make(seed)
    x = passages(a["prior"], a["lengths"], a["question"])
    p = distribution(x, c)
    mask = Prefix(unit, 2.5).get(a["prior"], a["lengths"], a["question"], c)
    d = a["lengths"] if unit == "tokens" else np.ones_like(a["lengths"])
    prices = d.cumsum(1) - d[:, :1]
    gains = np.rint((p[:, :8].cumsum(1) - p[:, :1]) * 2**20)
    cap = int(1.5 * len(p) * (160 if unit == "tokens" else 1))
    row = np.arange(len(p))
    assert prices[row, mask - 1].sum() <= cap
    best = max(
        gains[row, s].sum() for s in product(range(8), repeat=len(p)) if prices[row, s].sum() <= cap
    )
    assert gains[row, mask - 1].sum() == best


@pytest.mark.parametrize("seed", range(30))
def test_laws(seed):
    p = softmax(np.random.default_rng(seed).normal(size=(41, 9)) * 4, axis=1)
    p[0] = [0, 0, 1, 0, 0, 0, 0, 0, 0]
    p[1] = [0, 0, 0, 0, 0, 0, 0, 0, 1]
    p[2] = [1, 0, 0, 0, 0, 0, 0, 0, 0]
    z = removal(p)
    np.testing.assert_allclose(z, p[:, :-1].cumsum(1), atol=2e-15, rtol=0.0)
    prev = 1.0
    for i in [1, 2, 4, 8, 32, 128, 4096]:
        s = removal(p, i)
        assert np.all(s >= z - 2.0e-12)
        assert np.all(s <= prev + 2.0e-12)
        assert np.all(np.diff(s, axis=1) >= -1.0e-14)
        prev = s


@pytest.mark.parametrize("seed", range(40))
def test_hidden(seed):
    a, c = make(seed, 41)
    depth = np.random.default_rng(seed).integers(1, 9, 41)
    p, d, q = a["prior"], a["lengths"], a["question"]
    mask = np.arange(8)[None, :] < depth[:, None]
    before = fields(p, a["head"], d, q, depth)
    a["head"][~mask] = np.nan
    now = fields(p, a["head"], d, q, depth)
    for x, y in zip(before, now, strict=True):
        np.testing.assert_array_equal(x, y)
    assert (now[3] < depth).all()
    g = np.random.default_rng(seed)
    v = g.integers(-100, 101, (len(depth), 17, 2))
    arr = allocation(v, depth, 0.125)
    tasks = work(now[2], arr.argmax(1))
    assert not tasks[~mask].any()
    assert np.all((tasks > 0).sum(1) == DEPTH[arr.argmax(1)])
    assert np.all(arr < 200)
    amounts = fees(d, q)
    cost = now[-1]
    for i, k in enumerate(depth):
        for j in np.flatnonzero(DEPTH <= k):
            plan = work(now[2][i : i + 1], np.array([j]))[0]
            idx = np.flatnonzero(plan)
            assert amounts[i, idx, plan[idx] - 1].sum() == cost[i, j]
    for mode in ("fixed", "buffer", "gap", "mass", "price", "locations", "tokens"):
        out = Prefix(mode, 1).get(p, d, q, c)
        assert ((out >= 1) & (out <= 8)).all()


class Mock:
    def predict(self, x, thread_count):
        assert np.isfinite(x).all()
        return np.full((len(x), 32), 0.25)


@pytest.mark.parametrize("seed", range(12))
def test_skip(seed):
    a, _ = make(seed, 60)
    p, d, q = a["prior"], a["lengths"], a["question"]
    depth = Prefix("gap", 0).get(p, d, q, None)
    a["head"][np.arange(8)[None, :] >= depth[:, None]] = np.nan
    invoices = fees(d, q)

    def read(i, j, w):
        assert (j < depth[i]).all()
        return np.tile([5, 12, 8.0, 1.0, 1.0], (len(i), 1)), invoices[i, j, w - 1]

    result = resolve(a, depth, dict(weight=0.5, cap=96, style="fit"), {"scan": Mock()}, read)
    assert result.tokens.sum() <= len(q) * 96
    assert (result.rank < depth).all()
    assert (result.visits <= depth).all()
    assert np.array_equal(result.left == 5, result.paid > 0)


def test_invalid():
    for k, v in (
        ("bad", 2),
        ("mass", 2),
        ("gap", -1),
        ("buffer", 8),
        ("locations", 0),
        ("fixed", 1.5),
    ):
        with pytest.raises(ValueError):
            Prefix(k, v)
    with pytest.raises(ValueError):
        removal(np.zeros((1, 9)))
    a, _ = make()
    with pytest.raises(ValueError):
        passages(-a["prior"], a["lengths"], a["question"])
