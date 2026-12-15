from itertools import product
from math import comb

import numpy as np
import pytest
from rapidfuzz.distance import LCSseq

from src.word_change import draw, exposure, labels, margins, prior


def value(groups, target, s):
    return LCSseq.similarity([w for g, on in zip(groups, s, strict=True) if on for w in g], target)


@pytest.mark.parametrize("seed", range(96))
def test_all_derivatives(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(1, 8))
    groups = [r.integers(1, 5, int(r.integers(0, 4))).tolist() for _ in range(n)]
    target = r.integers(1, 5, int(r.integers(0, 13))).tolist()
    masks = np.array(list(product([False, True], repeat=n)))
    v, base = margins(groups, target, masks)
    raw = np.array([value(groups, target, s) for s in masks])
    np.testing.assert_array_equal(raw, base)
    z = np.arange(len(raw))
    for k in range(n):
        pos = 1 << (n - k - 1)
        gain = raw[z | pos] - raw[z & ~pos]
        np.testing.assert_array_equal(v[:, k, 0], gain)
        np.testing.assert_array_equal(v[:, k, 1], gain > 0)
        if k + 1 < n:
            j = pos // 2
            both = raw[z | pos | j]
            a, b = raw[(z | pos) & ~j], raw[(z | j) & ~pos]
            neither = raw[z & ~(pos | j)]
            np.testing.assert_array_equal(v[:, k, 2], (both > a) & (both > b))
            np.testing.assert_array_equal(v[:, k, 3], both + neither - a - b)
        else:
            assert not v[:, k, 2:].any()
    # Integrate the exact polynomial using the beta integrals for each full mask.
    w = np.array([1.0 / ((n + 1) * comb(n, int(k))) for k in masks.sum(1)])
    allocation = w @ v[:, :, 0]
    assert np.all(allocation >= 0)
    assert np.isclose(allocation.sum(), raw[-1])
    # Differentiate the Bernoulli interpolation on a non-uniform curve.
    rates = r.uniform(0.2, 2, n)

    def prob(t):
        p = -np.expm1(-t * rates)
        return np.prod(np.where(masks, p, 1.0 - p), axis=1)

    t = 0.36
    numerical = ((prob(t + 1.0e-6) - prob(t - 1.0e-6)) @ raw) / 2.0e-6
    analytic = (prob(t) @ v[:, :, 0]) @ (rates * np.exp(-t * rates))
    assert np.isclose(analytic, numerical, atol=5.0e-9)


@pytest.mark.parametrize("seed", range(30))
def test_local(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 120))
    lengths = rng.integers(1, 18, n)
    r = prior(rng.normal(size=n), lengths)
    target = np.linspace(0, len(r), 32)
    prob = exposure(r, target)
    np.testing.assert_allclose(prob.sum(1), target, atol=2.0e-9, rtol=0.0)
    assert (np.diff(prob, axis=0) >= -1.0e-14).all()
    masks = draw(r, 20, rng, 16)
    assert masks.shape == (32, len(r))
    y, h, b = labels([["a"] for _ in r], ["a", "a"], r, 20, rng)
    assert (y[:, :, 3] == 1).all()
    assert np.all(h <= 0.0)
    assert max(b) <= 2.0


def test_degenerate():
    g = [[], [], []]
    assert not margins(g, [], np.ones((4, 3), bool))[0].any()
    with pytest.raises(ValueError):
        margins(g, [], np.ones((4, 2), bool))
    with pytest.raises(ValueError):
        exposure([2.0, -3.0], [1.0])
    with pytest.raises(ValueError):
        exposure([1.0, 2.0], [3.0])
    with pytest.raises(ValueError):
        prior([1.0, 2.0], [2.5, 2])
