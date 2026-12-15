from itertools import product

import numpy as np
import pytest
from scipy.special import rel_entr, softmax

from src.facet_bounds import approximate, bound, boxes, chord, preview
from src.facet_index import center, interleave, novel_order, panel, source_properties
from src.facets import solve


@pytest.mark.parametrize("seed", range(44))
def test_corner_projections(seed):
    g = np.random.default_rng(seed)
    n, m = 3, 2
    p, r = softmax(g.normal(size=(2, n)), axis=1)
    w = softmax(g.normal(size=m))
    t = g.uniform(0.1, 0.6)
    lo, hi = preview(g.uniform(0.03, 1, (n, m)), seed % 8)
    a, b = boxes(lo, hi, p, r, w, t)
    gradients = []
    for bits in product([0, 1], repeat=6):
        k = np.where(np.asarray(bits).reshape(lo.shape), hi, lo)
        grad = k @ (w / (p @ k)) / t - np.log(p / r)
        gradients.append(grad - p @ grad)
    assert np.allclose(a, np.min(gradients, axis=0))
    assert np.allclose(b, np.max(gradients, axis=0))
    assert np.log(np.exp(gradients) @ p).max() <= chord(a, b, p) + 1e-10


@pytest.mark.parametrize("seed", range(64))
def test_certificate(seed):
    g = np.random.default_rng(seed)
    n, m = g.integers(2, 64), g.integers(1, 10)
    r = softmax(g.normal(size=n))
    w = softmax(g.normal(size=m))
    t = g.uniform(0.06, 0.9)
    k = g.uniform(0.03, 1, (n, m))
    full = solve(k, r, w, t, tol=1e-15)
    lo, hi = preview(k, seed % 16)
    p, claimed = approximate(lo, hi, r, w, t, steps=seed % 12)
    assert (lo <= k).all() and (hi >= k).all()
    assert rel_entr(p, full.p).sum() <= claimed + 5e-8
    for _ in range(2):
        test = np.where(g.random(k.shape) < 0.5, lo, hi)
        exact = solve(test, r, w, t, tol=1e-15)
        assert rel_entr(p, exact.p).sum() <= claimed + 5e-8
    # In a degenerate interval the KL upper bound is the exact current dual residual.
    u = k @ (w / (p @ k)) / t - np.log(p / r)
    expect = np.log(p @ np.exp(u)) - p @ u
    assert abs(bound(k, k, p, r, w, t) - expect) <= 1e-9


@pytest.mark.parametrize("seed", range(45))
def test_proposals(seed):
    g = np.random.default_rng(seed)
    m, n = seed % 11 + 2, seed + 26
    a = g.normal(size=(n, 4))
    t = g.uniform(-1, 1, (n, m))
    sizes = g.integers(4, 280, n)
    base = panel(a, t, sizes, 20)
    other = g.permutation(n)
    shifted = panel(a[other], t[other], sizes[other], 20)
    assert len(set(base.ids)) == 20
    assert np.array_equal(other[shifted.ids], base.ids)
    assert np.allclose(base.kernel, shifted.kernel, atol=1e-5)
    assert np.allclose(base.features, shifted.features, atol=1e-5)
    assert np.isclose(base.prior.sum(), 1)
    for name in ("novel", "gain"):
        ids = novel_order(base.prior, base.kernel, 10, greedy=name)
        assert len(set(ids)) == 10


def test_source_and_duplicates():
    docs = ["Alice looks at her watch.", "A new watch.", "Bob sees Alice.", "the"]
    assert np.allclose(source_properties(docs), source_properties(docs[::-1])[::-1])
    assert source_properties(["the", "a"]).shape == (2, 21)
    assert np.array_equal(interleave([1, 2, 3], [1, 4, 3], 3), [1, 2, 4])
    assert np.allclose(center(np.ones((4, 3)), np.array([1, 1, 3, 3])), 0)
    with pytest.raises(ValueError):
        interleave([1, 1], [1, 1], 2)
    with pytest.raises(ValueError):
        preview([[0.999999, 1.03]], 1)
    with pytest.raises(ValueError):
        boxes([[0.5]], [[0.4]], [1], [1], [1], 1)
    with pytest.raises(ValueError):
        panel(np.ones((4, 3)), np.ones((4, 6)), [1, 1, 1, 1])
