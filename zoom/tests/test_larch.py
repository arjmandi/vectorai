from functools import lru_cache

import numpy as np
import pytest

from src.alder_read import acquire
from src.larch import (
    FAMILIES,
    FEATURES,
    FEES,
    LOOKUP,
    MAX,
    MODES,
    RULES,
    TOL,
    WIDTHS,
    Field,
    Planner,
    Rule,
    balance,
    best_batch,
    features,
    fit_kernel,
    simulate,
    surface,
    train,
)
from src.sparse_budget import Budget


def sample(n, seed, width=32):
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(n, width))
    t = s + rng.normal(size=s.shape) * 2
    b = Budget(s, t, np.ones_like(s, dtype=int))
    y = rng.integers(0, 4, size=(n, MAX + 1))
    return s, t, b, y


@pytest.mark.parametrize("scale", WIDTHS)
@pytest.mark.parametrize("mode", MODES)
def test_kernel(scale, mode):
    x = np.arange(60).reshape(15, 4) ** 2
    x[-1] = x[-2]
    x[:, 2] = 4
    kernel, it, w = fit_kernel(x, scale, mode)
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-14)
    if mode == "balanced":
        np.testing.assert_allclose(w.sum(0), 1, atol=1e-10)
        np.testing.assert_allclose(w, w.T, atol=1e-10)
    if scale == 0:
        assert it == 0 and np.all(w == 1 / len(x))
    elif mode == "raw":
        assert it == 0 and np.max(np.abs(w.sum(0) - 1)) > 0.01
    if scale:
        z = np.clip((x - kernel.mean) / kernel.scale, -4, 4)
        weight = np.exp(kernel.log_weight)
        for i in [0, 3, -2]:
            r = weight * np.exp(-np.mean((z - z[i]) ** 2, axis=1) / (2 * scale**2))
            np.testing.assert_allclose(w[i], r / r.sum())
    assert np.isfinite(kernel.at(x * 1e8)).all()


def test_scaling_invalid():
    for x in [
        np.array([[1, 0.5], [1, 1]]),
        np.zeros((2, 2)),
        np.eye(1) * np.nan,
        np.array([[1, -0.5], [-0.5, 1]]),
    ]:
        with pytest.raises(ValueError):
            balance(x)


def test_ties():
    gains = np.array([[0, 0.5, 1], [1, 2, 3], [1, 1 + TOL / 3, 1 + 2 * TOL], [-1, -2, -3]])
    prices = np.array([0, 0.5, 1])
    for first in (False, True):
        answer = best_batch(gains, prices, first)
        for i, g in enumerate(gains):
            for j, p in enumerate(prices):
                value = [r - p * n for n, r in enumerate([0, *g])]
                expected = next(
                    n
                    for n, v in enumerate(value)
                    if n >= first and v >= max(value[int(first) :]) - TOL
                )
                assert answer[i, j] == expected


@pytest.mark.parametrize("width", WIDTHS)
@pytest.mark.parametrize("name", FEATURES)
def test_conservation_and_direct_tree(width, name):
    s, t, b, y = sample(5, 3)
    field = Field("held", name, "balanced", width)
    layers, log = train(field, b.s, b.t, y)
    assert max(abs(z["drift"]) for z in log) < 1e-9
    probs = [layer.kernel.at(features(name, b.s, b.t[:, :k])) for k, layer in enumerate(layers)]
    for j in [0, 8, 24]:

        @lru_cache(None)
        def rec(k, i, j=j):
            if k == MAX:
                return 0
            return max(
                0,
                sum(p * (y[r, k + 1] - y[r, k] + rec(k + 1, r)) for r, p in enumerate(probs[k][i]))
                - FEES[j],
            )

        for k, layer in enumerate(layers):
            calc = np.maximum(0, probs[k] @ layer.targets[:, j] - FEES[j])
            np.testing.assert_allclose(calc, [rec(k, i) for i in range(len(s))], atol=1e-12)
    estimate = surface(field, layers, b.s, b.t)
    for k, item in enumerate(estimate):
        pred = item[:, len(FEES) + 1 :].mean(0)
        np.testing.assert_allclose(pred, (y[:, k + 1 :] - y[:, k : k + 1]).mean(0), atol=1e-9)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("first", (False, True))
@pytest.mark.parametrize("name", FEATURES)
def test_causal(family, first, name):
    _, _, base, counts = sample(39, 2)
    field = Field("held", name, "balanced", 0.5)
    layers, _ = train(field, base.s, base.t, counts)
    s, t, b, _ = sample(40, 100)
    output = surface(field, layers, b.s, b.t)
    n, r = simulate(family, first, output)
    for j in [0, 3, 7, 13, 16, 22, 25, -1]:
        rule = Rule(field, family, first, FEES[j])
        plan = Planner(rule, layers)
        buy = acquire(s, lambda i, j: t[i, j], plan)
        assert np.array_equal(n[:, j], buy.counts)
        assert np.array_equal(r[:, j], buy.turns.max(1))
        hidden = t.copy()
        hidden[~buy.seen] = np.nan
        repeat = acquire(s, lambda i, j, hidden=hidden: hidden[i, j], plan)
        assert np.array_equal(buy.turns, repeat.turns)
        assert np.array_equal(buy.score, repeat.score)
        assert (n[:, j] >= int(first)).all()
        if family in ("batch", "twice"):
            assert r[:, j].max() <= (1 if family == "batch" else 2)


def test_price_names_and_constant():
    assert len(RULES) == len(LOOKUP) == 32 * 6 * 2 * 28
    s = np.ones((4, 32))
    y = np.zeros((4, 9))
    f = Field("held", "context", "balanced", 0.25)
    net, rows = train(f, s, s, y)
    assert len(rows) == 8
    for layer in net:
        assert (layer.kernel.scale == 1).all()
    for family in FAMILIES:
        free, _ = simulate(family, False, surface(f, net, s, s))
        if family != "error":
            assert not free.any()
