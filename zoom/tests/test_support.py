from itertools import permutations, product

import numpy as np
import pytest

from src.support import (
    certificate,
    coefficients,
    contributions,
    direct,
    distribution,
    field,
    independent,
    optimum,
    order_matrix,
    path_value,
    rule,
    solve,
)


def small(seed):
    rng = np.random.default_rng(seed)
    v = rng.uniform(0.06, 0.94, 9)
    return distribution(
        6,
        [0.65, 0.35],
        [([[0, 1], v[:2]], [[2, 3], v[2:4]]), ([[0, 1], v[4:6]], [[3, 4, 5], v[6:]])],
    )


@pytest.mark.parametrize("seed", range(8))
def test_posterior_by_enumeration(seed):
    d = small(seed)
    joint = np.zeros((d.count, d.degree + 1))
    total = 0.0
    for pi, group in zip(d.weights, d.components, strict=True):
        (ids, p, _, z), (idx, q, _, w) = group
        for seq in product((False, True), repeat=len(p) + len(q)):
            if not any(seq[: len(p)]) or not any(seq[len(p) :]):
                continue
            prob = np.r_[p, q]
            mass = pi * np.where(seq, prob, 1 - prob).prod() / (z * w)
            total += mass
            label = np.r_[ids, idx][np.array(seq)]
            joint[label, len(label)] += mass
    assert total == pytest.approx(1.0, abs=1.0e-12)
    np.testing.assert_allclose(joint, coefficients(d), atol=1.0e-12)
    x = np.linspace(0, 1, 21)
    f, t = field(d, x)
    assert t[0] == pytest.approx(0.0, abs=1.0e-10) and t[-1] == pytest.approx(1.0, abs=1.0e-10)
    np.testing.assert_allclose(
        f, joint @ (x[None, :] ** np.arange(d.degree + 1)[:, None]), atol=1.0e-12
    )
    v = direct(d, k=4)
    np.testing.assert_allclose(v, contributions(d, k=4), atol=1.0e-12)
    for n in range(1, 8):
        for kind in ["lower", "upper"]:
            x1, w = rule(n, kind)
            assert np.all(w > 0) and w.sum() == pytest.approx(1.0)
            assert np.allclose(x1**0 @ w, 1.0)
        assert np.all(contributions(d, 4, n, "lower") <= v + 1.0e-12)
        assert np.all(contributions(d, 4, n, "upper") >= v - 1.0e-12)


@pytest.mark.parametrize("seed", range(8))
def test_nested_optimum_enumerated(seed):
    d = small(seed)
    v = contributions(d, 4)
    for weights in [None, np.array([1.0, 0.5, 0.9, 0.4])]:
        a = order_matrix(v, weights)
        w = optimum(a)
        factor = 1.0 if weights is None else weights
        value = sum(path_value(v, w) * factor)
        brute = max(sum(path_value(v, list(perm)) * factor) for perm in permutations(range(6), 4))
        assert value == pytest.approx(brute, abs=1.0e-12)
        tops = independent(v)
        oracle = np.array([v[sel, j].sum() for j, sel in enumerate(tops)])
        assert np.all(oracle + 1e-12 >= path_value(v, w))
        assert np.array_equal(w, solve(d, 4, orders=[1, 2, 3], importance=weights).order)


@pytest.mark.parametrize("seed", range(4))
def test_interval_certificate(seed):
    rng = np.random.default_rng(seed)
    low = rng.uniform(0.05, 1, (5, 3))
    hi = low + 0.001
    w = certificate(low, hi)
    if w is not None:
        for _i in range(50):
            actual = rng.uniform(low, hi)
            assert np.array_equal(w, optimum(order_matrix(actual)))
    assert certificate(low, low + 10.0) is None
