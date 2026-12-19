import itertools
import math
import numpy as np
import pytest

from src.role_math import (
    R,
    POW,
    field,
    integrate,
    signature,
    product,
    explicit,
    degree,
    total,
    weights,
    marginals,
    objective,
    brute,
    mixture,
)


@pytest.mark.parametrize("n", range(11))
def test_three_solutions(n):
    rng = np.random.default_rng(16 + n)
    x = rng.random((n, R))
    if n:
        x[0, 2:] = 0.0
    z = explicit(x)
    c = signature(x)
    np.testing.assert_allclose(product(x), z, atol=1e-12)
    np.testing.assert_allclose(integrate(c), z, atol=1e-12)
    for t in (0.0, 0.04, 0.5, 0.99, 1.0, 2.0):
        observed = field(t, z * t**POW, c)
        slope = POW * z * t ** np.maximum(0, POW - 1)
        np.testing.assert_allclose(observed, slope, atol=2e-10)


def test_tied_roles():
    v = np.arange(1, 8)
    z = total(np.repeat(v[:, None], R, axis=1))
    for k in range(R + 1):
        exact = sum(math.prod(t) for t in itertools.combinations(v, k)) * math.perm(R, k)
        assert z[k] == exact


def test_observation():
    rng = np.random.default_rng(725)
    c = np.tril(rng.random((5, 5)))
    c[0, 0] = 0
    z = rng.uniform(0.25, 2.0, (6, 4))
    m = marginals(z)
    np.testing.assert_allclose(m.sum(0), np.arange(5), atol=3e-15)
    for mask in range(1 << len(z)):
        keep = np.array([bool(mask >> j & 1) for j in range(len(z))])
        a = objective(z, keep, c)
        b = brute(z, keep, c)
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_inclusion_is_log_derivative():
    rng = np.random.default_rng(764)
    x = np.exp(rng.normal(size=(8, 4)))
    dx = 1e-5
    m = marginals(x)
    for j in range(len(x)):
        y = x.copy()
        y[j] *= math.exp(dx)
        a = total(y)
        y[j] *= math.exp(-2.0 * dx)
        b = total(y)
        np.testing.assert_allclose((np.log(a) - np.log(b)) / (2 * dx), m[j], atol=5e-10)


def test_only_the_pattern_changes():
    rng = np.random.default_rng(631)
    x = rng.normal(size=(7, 96))
    votes = rng.normal(size=(7, 96, 4))
    shift = rng.integers(0, 4, x.shape)
    base = weights(x, votes, 1.25, 0.0)
    for beta in (0.25, 1.0, 2.0):
        w = weights(x, votes, 1.25, beta)
        u = weights(x, votes, 1.25, beta, shift)
        np.testing.assert_array_equal(np.sort(w, axis=-1).round(13), np.sort(u, axis=-1).round(13))
        np.testing.assert_allclose(w.sum(-1), base.sum(-1))
        np.testing.assert_allclose(w[1], weights(x[1], votes[1], 1.25, beta))


def test_rounding_problem_has_a_positive_solution():
    # The log-field representation can lose all small terms near a single dominant passage.
    a = np.full((7, 4), 2.0**-67)
    a[0] = 1.0
    exact = degree(explicit(a))[4]
    assert exact > 0 and total(a)[4] == exact
    assert degree(integrate(signature(a)))[4] == 0.0


@pytest.mark.parametrize("h", [np.eye(5), np.array([]), np.zeros((5, 5)), np.ones((5, 5))])
def test_bad_priors(h):
    with pytest.raises(ValueError):
        mixture(h)
