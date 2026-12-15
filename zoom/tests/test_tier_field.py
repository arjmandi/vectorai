from itertools import product

import numpy as np
import pytest

from src.flip_price import crossing
from src.review_gradient import evaluate
from src.tier_field import TierField, knots, project, risky


@pytest.mark.parametrize("seed", range(36))
def test_median_by_independent_exhaustion(seed):
    g = np.random.default_rng(seed)
    m = seed % 6 + 2
    x = g.integers(0, 8, (14, m + 1)).astype(float)
    x[:, -1] += 1
    x[0, :-1] = 0.0
    x[1, :-1] = 3.0
    x /= x.sum(1, keepdims=True)
    q = project(x)
    for p, val, gap in zip(x[:, :-1], q.values, q.distance, strict=True):
        exact = min(np.minimum(abs(p - hi), abs(p - lo)).sum() for hi, lo in product(p, repeat=2))
        assert abs(gap - exact) < 1.0e-13
        assert np.unique(val).size <= 2
        for w in set(p):
            assert np.unique(val[p == w]).size == 1


@pytest.mark.parametrize("seed", range(39))
def test_shared_law_affine_cones_with_zeros_and_ties(seed, tmp_path):
    g = np.random.default_rng(seed)
    m = 2 + seed % 8
    n = 1 + seed % 7
    a, b = g.integers(0, 5, (2, n)).astype(float)
    a[0] += 1
    b[-1] += 1
    a /= a.sum()
    b /= b.sum()
    k = 1 + seed % 9
    times = g.random(3)
    table = TierField.construct(m, a, b, times, k)
    path = tmp_path / "tiers.npz"
    table.save(path)
    back = TierField.load(path)
    values = np.concatenate((table.grid, g.random(10), np.array([0.0, 1.0, 1.0e-13])))
    x = np.arange(m) < g.integers(1, m, size=(len(values), 1))
    p = np.where(x, 1.0, values[:, None])
    p = np.take_along_axis(p, g.random(p.shape).argsort(1), axis=1)
    p *= g.random((len(p), 1)) / p.sum(1, keepdims=True)
    p[0] = 0
    full = np.column_stack((p, 1.0 - p.sum(1)))
    q = project(full)
    assert q.distance.max() < 1.0e-14
    w = back.predict(q)
    np.testing.assert_allclose(w, crossing(full, a, b, k), rtol=0.0, atol=2.0e-12)
    _, z = evaluate(full, a, b, np.broadcast_to(times[:, None], (3, m)), k)
    np.testing.assert_allclose(back.predict(q, curve=True), z, rtol=0.0, atol=2.0e-12)


@pytest.mark.parametrize("seed", range(48))
def test_projected_error_and_lipschitz(seed):
    g = np.random.default_rng(seed)
    m = 2 + seed % 9
    a, b = g.dirichlet(np.ones(6), 2)
    table = TierField.construct(m, a, b, [0.0, 0.5, 1.0], k=5)
    p = g.dirichlet(np.full(m + 1, 0.3), 12)
    obs = crossing(p, a, b, 5)
    y, lo, hi = table.bounds(p)
    assert ((obs >= lo - 1e-14) & (obs <= hi + 1e-14)).all()
    q = project(p)
    assert np.all(abs(obs.sum(1) - y.sum(1)) <= q.distance + 1e-12)
    _, v = evaluate(p, a, b, np.broadcast_to(np.array([0.0, 0.5, 1.0])[:, None], (3, m)), 5)
    assert np.all(abs(v - table.predict(q, curve=True)) <= q.distance[:, None, None] + 1.0e-12)
    # A direct perturbation under site-specific observation likelihoods.
    a, b = g.dirichlet(np.ones(5), (2, m))
    x = g.dirichlet(np.ones(m + 1), len(p))
    r = g.random() ** 5
    w = p * (1 - r) + x * r
    d = abs(w[:, :-1] - p[:, :-1]).sum(1)
    diff = crossing(p, a, b) - crossing(w, a, b)
    assert (abs(diff) <= d[:, None] + 1.0e-12).all()
    assert (abs(diff.sum(1)) <= d + 1.0e-12).all()


def test_hazards():
    x = np.array([np.ones(32), np.arange(1, 33), np.r_[1.0, 1.0, np.zeros(30)], np.zeros(32)])
    p = np.column_stack((x, np.ones(4)))
    p /= p.sum(1, keepdims=True)
    np.testing.assert_array_equal(risky(p), [True, False, True, False])
    with pytest.raises(ValueError):
        project([[1.0, -1.0, 1.0]])
    with pytest.raises(ValueError):
        knots([0.0], [1.0, 0.0])
    with pytest.raises(ValueError):
        TierField.construct(1, [1.0], [1.0])
