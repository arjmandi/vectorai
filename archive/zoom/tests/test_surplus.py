from itertools import product

import numpy as np
import pytest

from src.surplus import CUTS, OPTIONS, area, gains, lines, price, ratio, resolve, tune


def test_regret_exact_including_boundaries():
    cases = np.array(
        list(
            product(
                np.arange(-10, 11) / 10, [0.5, 1, 3, 7, 10], [-0.3, 0, 0.001, 0.02, 0.05, 0.1, 0.4]
            )
        )
    )
    z, c, h = cases.T
    truth = z / c
    u = np.clip(truth, 0, 0.05)
    t = np.clip(h, 0, 0.05)
    expected = c / 2 * ((t - truth) ** 2 - (u - truth) ** 2) / 0.05
    np.testing.assert_allclose(area(z, c, h), expected, atol=2e-14)
    direct = []
    for b, f, s in cases:
        knots = sorted(set([0.0, 0.05, np.clip(b / f, 0, 0.05), np.clip(s, 0, 0.05)]))
        total = 0.0
        for x, y in zip(knots, knots[1:], strict=False):
            p = (x + y) / 2
            total += (max(b - p * f, 0) - (b - p * f) * (s > p)) * (y - x)
        direct.append(total / 0.05)
    np.testing.assert_allclose(area(z, c, h), direct, atol=1e-14)
    with pytest.raises(ValueError):
        area(1, 0, 1)


def test_weighted_fit_minimizes_integrated_loss():
    z = np.array([0.03, 0.1, -0.04, 0.02])
    t = np.array([0.3, 5.0, 0.75, 2.0])
    opt = ratio(z.mean(), t.mean())
    naive = (z / t).mean()
    assert opt != naive
    possible = np.linspace(0, 0.05, 401)[:, None]
    actual = area(z, t, possible).mean(1)
    assert np.min(actual) >= area(z, t, opt).mean() - 1e-14
    assert area(z, t, naive).mean() > area(z, t, opt).mean()


@pytest.mark.parametrize("seed", range(19))
def test_all_opening_targets(seed):
    g = np.random.default_rng(seed)
    n = 36
    h = g.uniform(-0.01, 0.07, n)
    fee = g.uniform(0.1, 10, (n, 3))
    scores = g.integers(0, 5, (n, 3)) * 0.25
    truth = g.uniform(0, 1, (n, 3))
    u = lines(gains(scores, truth), fee, h)
    for k in range(OPTIONS):
        seen = np.ones((n, 3), bool)
        seen[:, 1] = k >= 2
        seen[:, 2] = k in (1, 3) if k < 4 else h > CUTS[k - 4]
        j = resolve(scores, seen)
        np.testing.assert_allclose(u[:, k, 0], truth[np.arange(n), j] - truth[:, 0], atol=1e-13)
        np.testing.assert_allclose(u[:, k, 1], (fee * seen).sum(1) - fee[:, 0], atol=1e-13)
    for p in (0.0, 0.001, 0.05, 0.20):
        threshold, follow = tune(scores[:, 0], u, p)
        values = u[:, :, 0] - p * u[:, :, 1]
        achieved = np.where(scores[:, 0] < threshold, values[:, follow], 0).sum()
        oracle = max(
            (values[scores[:, 0] <= a, b]).sum() for a in [-1, *scores[:, 0]] for b in range(4)
        )
        np.testing.assert_allclose(achieved, oracle, atol=1e-12)


def test_prices_are_monotone_for_fixed_menu():
    g = np.random.default_rng(501)
    x = g.uniform(size=(188, OPTIONS, 2))
    x[:, 0] = 0
    z = np.arange(len(x))
    for mode in ("option", "commit"):
        cost = np.stack([x[z, price(x, p, mode), 1] for p in np.linspace(0, 8, 121)])
        assert np.all(np.diff(cost, axis=0) <= 0)
    # A posted price uses the lower neighboring cutoff on a midpoint.
    v = x * 0
    v[:, 6:, 0] = 1
    assert (price(v, 0.002, "posted") == 0).all()
    assert (price(v, 0.003, "posted") == 6).all()
