import itertools
import numpy as np
import pytest

from src.role_policy import CAPS, METHODS, Posterior, displaced, loss
from src.role_math import objective, mixture, total, marginals
from src.reading_budget import log_wait


def inputs(n=11, p=9):
    rng = np.random.default_rng(430)
    s = rng.normal(size=(n, p))
    v = rng.normal(size=(n, p, 4))
    hist = np.tril(rng.random((5, 5)))
    hist[0, 0] = 0
    cost = rng.integers(30, 550, size=(n, p), dtype="i")
    return s, v, hist, cost


@pytest.mark.parametrize("beta", [0.0, 0.75, 2.0])
def test_gradient_and_upper(beta):
    s, v, h, cost = inputs(2, 7)
    a = Posterior(s, v, 1.3, beta, h)
    f, c = mixture(h)
    for i, w in enumerate(a.w):
        z = total(w)
        m = marginals(w)
        np.testing.assert_allclose(z, a.z[i])
        np.testing.assert_allclose(f / z, a.factors[i])
        np.testing.assert_allclose(m @ c, a.partial[i], atol=2e-15)
        np.testing.assert_allclose(m[:, 1:] @ (f[1:] / np.arange(1, 5)), a.share[i], atol=2e-15)
        for t in itertools.product((False, True), repeat=len(w)):
            use = np.array(t)
            p, part = objective(w, use, h)
            assert p <= a.share[i][use].sum() + 1.0e-12
            assert part == pytest.approx(a.partial[i][use].sum())


@pytest.mark.parametrize("mode", CAPS)
@pytest.mark.parametrize("rule", METHODS)
def test_display(mode, rule):
    s, v, h, cost = inputs(2, 11)
    a = Posterior(s, v, 1.1, 1.5, h)
    b = a.allocate(cost, mode, rule, 0.85)
    if mode == "rank":
        cost = np.ones_like(cost)
    for i, levels in enumerate(b.lists()):
        chosen = np.zeros(s.shape[1], bool)
        series = []
        for j, (items, cap) in enumerate(zip(levels, CAPS[mode], strict=True)):
            while True:
                available = (~chosen) & (cost[i] <= cap - cost[i, chosen].sum())
                if not available.any():
                    break
                fee = 0.85 * log_wait(cost[i], 1024)
                p, g = objective(a.w[i], chosen, h)
                if rule == "dynamic":

                    def change(k):
                        u = chosen.copy()
                        u[k] = True
                        x, y = objective(a.w[i], u, h)
                        return x - p + 0.5 * (y - g)

                    priority = np.array([change(k) for k in range(len(chosen))]) * np.exp(-fee)
                elif rule == "plain":
                    priority = s[i] - fee
                elif rule == "share":
                    priority = (a.share[i] + 0.5 * a.partial[i]) * np.exp(-fee)
                else:
                    priority = a.partial[i] * np.exp(-fee)
                idx = np.argmax(np.where(available, priority, -np.inf))
                chosen[idx] = True
                series.append(idx)
            np.testing.assert_array_equal(items, series)
            p, g = objective(a.w[i], chosen, h)
            assert p == pytest.approx(b.success[i, j]) and g == pytest.approx(b.fraction[i, j])


def test_likelihoods():
    s, v, h, cost = inputs(5, 13)
    a = Posterior(s, v, 1.4, 0.75, h)
    keys = np.full((5, 4), -1, "i")
    for j in range(5):
        keys[j, :j] = np.arange(j)
    expected = [-np.log(total(w[:j])[j] / total(w)[j]) for j, w in enumerate(a.w)]
    np.testing.assert_allclose(loss(a.w, keys), expected, atol=1.0e-10)
    keys[-1, -1] = 2
    with pytest.raises(ValueError):
        loss(a.w, keys)


def test_nested_empty_and_ties():
    x, y, h, cost = inputs(1, 8)
    a = Posterior(x * 0, y, 1.0, 0.0, h)
    z = a.allocate(cost * 0 + 400, "nested", "plain", 1.0)
    np.testing.assert_array_equal(z.count, [[0, 1, 2, 3]])
    np.testing.assert_array_equal(z.order[0, :3], [0, 1, 2])
    np.testing.assert_array_equal(
        displaced(np.arange(20)[None, :]), displaced(np.arange(20)[None, ::-1])[:, ::-1]
    )
    with pytest.raises(ValueError):
        a.allocate(cost * 0, "nested", "plain", 1.0)
