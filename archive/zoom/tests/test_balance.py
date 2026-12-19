from itertools import combinations

import numpy as np
import pytest
from scipy.special import softmax

from src.balance import METHODS, charges, integrate
from src.coalition import Distribution
from src.display_set import solve


def fixture(seed, p=8, L=3, tilt=False):
    rng = np.random.default_rng(seed)
    n = 3
    table = np.tril(rng.random((n, 5, 5)))
    table[:, 0] = 0
    table /= table.sum((1, 2), keepdims=True)
    raw = np.exp(rng.normal(size=(n, L, p)) * (2.5 if tilt else 1))
    grouping = softmax(rng.normal(size=(n, 5, L)), axis=2)
    shift = rng.normal(size=(n, p)) * (1.9 if tilt else 0.5)
    base = Distribution.from_components(raw, table, grouping)
    target = Distribution.from_components(raw * np.exp(shift[:, None, :]), table, grouping)
    return base, target, shift


@pytest.mark.parametrize("seed", range(47))
def test_exact_target(seed):
    a, b, shift = fixture(seed, 11, 4)
    for name in METHODS:
        proj = integrate(a, b, name, limit=1100, tol=1.0e-7)
        assert np.all(proj.report["violation"] < 2.0e-11)
        assert np.all(proj.report["drop"] >= -2e-11)
        assert np.all(proj.report["bound"] < 1.01e-7)
        assert np.all(proj.report["bound"] <= proj.report["coarse"] + 1e-12)
        np.testing.assert_allclose(proj.achieved, b.share, atol=2e-8)
        error = proj.delta - shift
        assert np.max(np.ptp(error, axis=1)) < 2e-5
        tilted = proj.apply(a, b)
        np.testing.assert_array_equal(tilted.share, b.share)
        np.testing.assert_allclose(tilted.hit, b.hit, atol=1e-7)


def probs(group, k):
    idx = np.array(list(combinations(range(group.shape[-1]), k)), int)
    u = group[:, :, idx].prod(3)
    return u / u.sum(2, keepdims=True)


@pytest.mark.parametrize("seed", range(114))
def test_bound_for_all_events(seed):
    a, b, _ = fixture(seed, 7, 3, True)
    p = integrate(a, b, METHODS[seed % len(METHODS)], limit=seed % 18, tol=0.0)
    est = p.apply(a, b, locked=False)
    tv = np.zeros(len(a.w))
    weighted = np.zeros_like(tv)
    for k in range(1, 5):
        d = 0.5 * np.abs(probs(est.w, k) - probs(b.w, k)).sum(2)
        tv += (d * charges(a)[:, :, k - 1]).sum(1)
        weighted += k * (d * charges(a)[:, :, k - 1]).sum(1)
    assert np.all(8 * tv <= p.report["bound"] + 5e-12)
    assert np.all(2 * weighted <= p.report["bound"] + 5e-12)
    tilted = p.apply(a, b)
    cuts = (1, 3, 5)
    proposed, info = solve(tilted, cuts=cuts)
    _, truth = solve(b, cuts=cuts)
    for q, order in enumerate(proposed):
        ideal = truth["value"][q]
        obtained = b.gain(q, order, cuts)[0]
        assert (
            ideal - obtained <= p.report["bound"][q] + info["upper"][q] - info["value"][q] + 1.0e-11
        )


@pytest.mark.parametrize("seed", range(42))
def test_dynamics(seed):
    a, b, _ = fixture(seed)
    base = integrate(a, b, "unit", limit=0)
    unit = integrate(a, b, "unit", limit=1)
    sym = integrate(a, b, "binary", limit=1)
    assert np.all(unit.report["drop"] >= base.report["kl"] - 2e-12)
    np.testing.assert_allclose(unit.delta, np.log(b.share / a.share), atol=1e-12)
    cap = charges(a).sum((1, 2))[:, None]
    vacancy = np.log((cap - a.share) / (cap - b.share))
    np.testing.assert_allclose(2 * sym.delta, unit.delta + vacancy, atol=1e-12)
    gain = (base.report["kl"] - ((cap - b.share) * vacancy).sum(1)) / 2
    assert np.all(sym.report["drop"] >= gain - 2e-12)


def test_validation():
    base, goal, _ = fixture(52)
    with pytest.raises(ValueError):
        integrate(base, goal, "unknown")
    with pytest.raises(ValueError):
        integrate(base, goal, tol=-1)
    other = fixture(7)[0]
    with pytest.raises(ValueError):
        integrate(base, other)
    zero = integrate(base, base, limit=8, tol=0.01)
    assert np.all(zero.report["steps"] == 0)
    np.testing.assert_allclose(zero.delta, 0)


def test_extreme():
    m = np.zeros((1, 5, 5))
    m[0, 1, 1] = 1.0
    priors = np.ones((1, 5, 1))
    x = np.array([[[1.0, 1.0e-17, 1.0e-17, 1.0e-20]]])
    a = Distribution.from_components(x, m, priors)
    b = Distribution.from_components(np.roll(x, 1, axis=-1), m, priors)
    p = integrate(a, b, "binary_history")
    np.testing.assert_allclose(p.achieved, b.share, atol=1.0e-10)
