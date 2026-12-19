"""Independent references for each exact marginal and for a wider affordable menu."""

from itertools import product

import numpy as np
import pytest

from src.boundary_buy import PLANS, deals, execute, prepare, single
from src.edition_review import CUTS, Hist, Study
from src.offer_sets import expected
from src.review_spend import SCALE, allocate


@pytest.mark.parametrize("seed", range(124))
def test_marginal(seed):
    g = np.random.default_rng(seed)
    m = int(g.integers(4, 26))
    r = int(g.integers(1, m + 1))
    b = int(g.integers(2, 7))
    n = 2
    z = g.normal(size=(n, m)) * 3
    if seed % 3 == 0:
        z = np.round(z)
    p, q = g.dirichlet(np.ones(b) * 0.4, size=(2, n, r))
    if seed % 5 == 1:
        q = p.copy()
    w = g.integers(1, 270, size=z.shape)
    if seed % 4 == 0:
        w[:] = 27
    k = int(g.integers(1, m + 1))
    h = int(g.integers(k, m + 1))
    scale = 100 * (1 + int(g.integers(4)))
    pricing = single(z, p, q, w, k, h, scale)
    for i in range(r):
        first = [i, *[j for j in range(m) if j != i]]
        x = expected(
            z[:, first], p[:, i : i + 1], q[:, i : i + 1], w[:, first], [0, 1], k, h, scale
        )
        np.testing.assert_allclose(pricing[:, i], x[:, 1] - x[:, 0], rtol=1.0e-10, atol=1.0e-12)


@pytest.mark.parametrize("seed", range(96))
def test_trade(seed):
    g = np.random.default_rng(seed)
    n, m = g.integers(1, 6), int(g.integers(1, 9))
    a = g.integers(-9, 8, (n, m))
    costs = g.integers(0, 20, (n, m))
    cap = int(g.integers(3, 62))
    costs[:, -1] = 0
    selections = np.array(list(product(range(m), repeat=n)))
    rows = np.arange(n)
    v = a[rows, selections].sum(1)
    w = costs[rows, selections].sum(1)
    upper = v[w <= cap].max()
    lower = w[(w <= cap) & (v == upper)].min()
    act, total, best, _, _ = deals(a / SCALE, costs, cap)
    assert total == lower and upper == best
    alt = allocate(a / SCALE, costs, cap)
    assert best == alt.gain[-1]
    np.testing.assert_array_equal(act, alt.choice)


@pytest.mark.parametrize("seed", range(32))
def test_large(seed):
    g = np.random.default_rng(seed)
    a = g.normal(size=(32, 96))
    w = g.integers(0, 900, size=a.shape)
    w[:, 0] = 0
    k = 5000
    ids, total, best, _, _ = deals(a, w, k)
    v = np.rint(a * SCALE).astype(int)
    # Independent capacity DP.
    current = np.zeros(k + 1, dtype=int)
    for values, fees in zip(v, w, strict=True):
        new = np.full(k + 1, -(2**62))
        for x, y in zip(values, fees, strict=True):
            new[y:] = np.maximum(new[y:], x + current[: k - y + 1])
        current = new
    assert best == current.max()
    assert total == current.argmax()


def test_nomination():
    g = np.random.default_rng(42)
    z = g.normal(size=(3, 512)) * 2
    ids = np.argsort(-z, axis=1)[:, :64]
    s = Study(z, g.integers(8, 250, z.shape), ids, g.integers(10, 300, ids.shape))
    d = Hist(g.dirichlet(np.ones(16), size=(2, len(CUTS) + 1)), 0.0, 1.0, np.ones(4) * 0.25)
    table = prepare(s, d)
    x = g.normal(size=s.tokens.shape)
    for duty in ("all", "address", "large", "reading", "add"):
        r = execute(s, table, PLANS, duty, 12)
        assert np.array_equal((r.shown() * s.tokens).sum(1), r.charge)
        assert r.charge.sum() <= s.tokens[:, :12].sum()
        t, u = r.unfold(s, x)
        assert np.all(t.tokens.shape == s.tokens.shape)
        for i, k in enumerate(r.width):
            assert set(x[i, r.shown()[i]]) == set(u[i, :k])


def test_nonadditive():
    # Neither single noisy likelihood ever crosses 2. Two can cross one another.
    z = np.log([[2.0, 1.0, 0.04, 0.02]])
    p = np.full((1, 2, 2), 0.5)
    q = np.array([[[0.3, 0.7], [0.3, 0.7]]])
    fee = np.ones_like(z)
    v = expected(z, p, q, fee, [0, 1, 2], 1, 2)
    g = single(z, p, q, fee, 1, 2)
    assert abs(g[0, :, 0, 0].sum()) <= 1.0e-12
    assert v[0, 2, 0, 0] > v[0, 0, 0, 0] + 0.01
