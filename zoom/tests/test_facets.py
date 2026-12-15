from itertools import combinations

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, minimize_scalar
from scipy.special import rel_entr, softmax

from src.facets import (
    checked_partial,
    decide,
    dual_value,
    flip_price,
    primal,
    solve,
    threshold,
)


def sample(seed):
    g = np.random.default_rng(seed)
    n, m = g.integers(3, 10), g.integers(1, 7)
    return (
        np.exp(g.uniform(-5, 0, (n, m))),
        softmax(g.normal(size=n)),
        softmax(g.normal(size=m)),
        g.uniform(0.06, 0.9),
    )


@pytest.mark.parametrize("seed", range(44))
def test_reduced_matches_equilibrium_and_primal(seed):
    k, r, w, temp = sample(seed)
    s = solve(k, r, w, temp, tol=1e-14)
    assert s.gap < 2e-13
    assert abs(s.gap - (dual_value(s.u, k, np.log(r), w, temp) - s.value)) < 1e-12
    assert np.isclose(s.p.sum(), 1)
    assert np.allclose(s.p, softmax(np.log(r) + k @ (w / (s.p @ k)) / temp), atol=1e-6)
    res = minimize(
        lambda z: -primal(softmax(z), k, np.log(r), w, temp),
        np.log(r),
        jac=lambda z: gradient(z, k, r, w, temp),
        tol=1e-11,
    )
    assert -res.fun <= s.value + 1e-11
    # Compare against a separately integrated ODE, independent of Newton.
    z = solve_ivp(
        lambda _, u: w / (softmax(np.log(r) + k @ u / temp) @ k) - u,
        (0, 25),
        np.zeros(len(w)),
        rtol=2e-9,
        atol=1e-11,
    )
    assert z.success
    assert np.allclose(s.p, softmax(np.log(r) + k @ z.y[:, -1] / temp), atol=1e-6)
    assert np.allclose(solve(k[::-1, ::-1], r[::-1], w[::-1], temp).p[::-1], s.p, atol=1e-5)


def gradient(z, k, r, w, temp):
    p = softmax(z)
    g = k @ (w / (p @ k)) - temp * (z - np.log(r))
    return p * (p @ g - g)


@pytest.mark.parametrize("seed", range(90))
def test_arbitrary_unseen_bounds_and_decisions(seed):
    k, r, w, temp = sample(seed)
    mask = np.arange(len(r)) <= seed % len(r)
    p, bound = checked_partial(k[mask], r, mask, k[~mask] ** 0.65, w, temp, steps=seed % 10)
    opt = solve(k, r, w, temp, tol=2e-15)
    assert rel_entr(p, opt.p).sum() <= bound + 2e-7
    order = np.argsort(-p)
    for margin in (0, 0.01, 0.1, 0.5):
        allowed = decide(p, bound, range(1, len(r) + 1), margin)
        regret = np.sort(opt.p)[::-1].cumsum() - opt.p[order].cumsum()
        assert (regret[allowed] <= margin + 2e-7).all()


@pytest.mark.parametrize("seed", range(36))
def test_all_competing_sets_against_independent_optimization(seed):
    rng = np.random.default_rng(seed)
    p = softmax(rng.normal(size=7))
    p[rng.uniform(size=len(p)) < 0.2] = 0
    p /= p.sum()
    top = np.argsort(-p, kind="stable")
    margin = (0, 0.012, 0.27, 0.95)[seed % 4]
    k = seed % 6 + 1
    prices = []
    for alt in combinations(range(len(p)), k):
        sign = np.zeros(len(p))
        sign[top[:k]] -= 1
        sign[list(alt)] += 1
        if not sign.any():
            continue

        def dual(h, sign=sign):
            return np.log1p(-h * margin) - p @ np.log1p(-h * sign)

        cost = minimize_scalar(dual, bounds=(0, 1), method="bounded", options={"xatol": 1e-12})
        # A bounded interior search never visits the endpoint where an alternative
        # has zero nominal mass. Evaluate that case without log(0) multiplication.
        used = p > 0
        endpoint = -np.inf
        if (sign[used] < 1).all():
            endpoint = p[used] @ np.log1p(-sign[used]) - np.log1p(-margin)
        prices.append(max(-cost.fun, endpoint, 0.0))
    assert abs(threshold(p, (k,), margin)[0] - min(prices)) <= 1e-10


@pytest.mark.parametrize("seed", range(60))
def test_construct_exact_violator(seed):
    rng = np.random.default_rng(seed)
    p = softmax(rng.normal(size=3))
    a, b = max(p[0], p[1]), min(p[0], p[1])
    r = rng.uniform(0, 0.999)
    # Construct the nearest alternative over three groups directly on the simplex.
    x = np.array([a, b, 1 - a - b])
    res = minimize_scalar(
        lambda h: rel_entr(x, [h, h + r, 1 - 2 * h - r]).sum(),
        bounds=(0, (1 - r) / 2),
        method="bounded",
        options={"xatol": 1e-13},
    )
    assert abs(flip_price(a, b, r) - res.fun) < 1e-9


def test_ties_and_boundary():
    assert not decide([0.5, 0.5], 0, (1,))[0]
    assert decide([0.5, 0.5], 0, (1,), regret=0.1)[0]
    assert abs(flip_price(1, 0, 0) - np.log(2)) < 1e-12
    assert abs(flip_price(1, 0, 0.75) - np.log(8)) < 1e-12
    assert abs(flip_price(0, 0, 0.25) + np.log(0.75)) < 1e-12
    assert np.allclose(solve([[1], [1]], [3, 1], [2]).p, [0.75, 0.25])


def test_invalid():
    with pytest.raises(ValueError):
        solve([[1], [0]], [1, 1], [1])
    with pytest.raises(ValueError):
        solve([[1]], [1, 1], [1])
    with pytest.raises(ValueError):
        solve([[1]], [1], [1], temp=0)
    with pytest.raises(ValueError):
        threshold([0.3], [1])
    with pytest.raises(ValueError):
        threshold([1], [2])
    with pytest.raises(ValueError):
        checked_partial([[1]], [1, 1], [True, False], [[1], [1]], [1])
    with pytest.raises(ValueError):
        decide([1], -0.5)
    with pytest.raises(ValueError):
        flip_price(0.7, 0.6, 0.1)
