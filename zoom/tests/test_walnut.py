from dataclasses import replace
from fractions import Fraction as Q
from itertools import combinations
from math import comb

import numpy as np
import pytest

from src.walnut import (
    bags,
    dimension,
    encode,
    entries,
    flow,
    hypotheses,
    incidence,
    matrices,
    rank_mod,
    verify_small,
)
from src.walnut_risk import continuous, enumerate_grid, error, evaluate, first, minimize, polynomial


@pytest.mark.parametrize("v", range(1, 6))
@pytest.mark.parametrize("k", range(1, 5))
def test_rank(v, k):
    n = hypotheses(v, k)
    a = bags(v, k)
    assert a.shape == (n, v)
    assert len(set(map(tuple, a))) == n
    q = verify_small(v, k, 3)
    assert q["f1"] == dimension(v, k)
    assert q["jaccard"] == q["mixed"] == n
    assert entries(v, k, 1) >= q["f1"]
    assert entries(v, k, 0) == k
    assert entries(v, k, k) >= n


def test_aliased_bags():
    y = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]])
    p = np.array([0.5, 0.5, 0, 0])
    q = np.array([0, 0, 0.5, 0.5])
    x = encode(y, p)
    assert np.array_equal(x, encode(y, q))
    assert flow(x, y[0]) == 0.5
    den, f, j = matrices(y)
    assert (f[0] @ p) == (f[0] @ q)
    assert (j[0] @ p) / den == 0.5
    assert (j[0] @ q) / den == pytest.approx(1 / 3)


def test_no_unsupported_claims_of_rank():
    t = np.array([[1, 2], [0, 7]])
    assert rank_mod(t, 7) == 1
    assert rank_mod(t, 11) == 2
    with pytest.raises(ValueError):
        rank_mod(t, 9)
    with pytest.raises(ValueError):
        incidence(np.array([[0, 0]]))


@pytest.mark.parametrize("n", range(1, 11))
@pytest.mark.parametrize("h", range(8))
def test_optimal_radius(n, h):
    c = minimize(n, h)
    assert c.radius == enumerate_grid(n, h, n * 2)
    assert float(c.radius) <= continuous(h) + 1.0e-14
    if h >= n:
        assert c.radius == 0
    if h == 1:
        assert c.radius == first(n)
    if h:
        assert c.radius <= minimize(n, h - 1).radius
    longer = minimize(n, h, 2 * n + 4)
    assert longer.radius <= c.radius and longer.radius == enumerate_grid(n, h, 2 * n + 4)
    with pytest.raises(ValueError):
        replace(c, radius=c.radius + Q(1, 10**18)).audit()


@pytest.mark.parametrize("n", range(2, 7))
def test_lower_bound_on_all_conjunctions(n):
    v = 2 * n
    for h in range(1, min(4, n)):
        law = minimize(n, h)
        p = {k: a - b for k, a, b in law.pair()}
        mass = []
        for x in combinations(range(v), n):
            k = sum(i < n for i in x)
            mass.append((set(x), p.get(k, Q(0)) / (comb(n, k) ** 2)))
        assert sum(r for _, r in mass) == 0
        for j in range(h + 1):
            for sub in combinations(range(v), j):
                assert sum(r for x, r in mass if x.issuperset(sub)) == 0
        score = sum(r * Q(len(x & set(range(n))), len(x | set(range(n)))) for x, r in mass)
        assert score == 2 * law.radius


def test_rational_interpolation():
    points = (0, 3, 7, 10)

    def get(i):
        return Q(i, 20 - i)

    coef = polynomial(points, [get(i) for i in points], 3)
    for i in points:
        assert evaluate(points, coef, i) == get(i)
    assert error(points, 20) > 0
    with pytest.raises(ValueError):
        error((2, 2), 10)


@pytest.mark.parametrize("seed", range(12))
def test_nonuniform_repeated_words(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(1, 4, (50, 7))
    w = rng.dirichlet(np.ones(len(y)))
    code = encode(y, w)
    x = rng.integers(0, 4, 7)
    truth = float((2 * np.minimum(y, x).sum(1) / (y.sum(1) + x.sum())) @ w)
    assert flow(code, x) == pytest.approx(truth)
    stages = [flow(code, x, k) for k in (0.0, 0.01, 0.05, 0.1, 0.2, 1.0, 2.0)]
    assert np.min(np.diff(stages)) >= -1e-14 and stages[-1] <= truth + 1e-14
