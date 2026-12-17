"""Independent finite experiments, numerical limits and disclosure boundaries."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from src.cedar import (
    BASE,
    CREDITS,
    FAMILIES,
    MAX,
    PRICES,
    RESOLUTIONS,
    SIGNALS,
    Rule,
    State,
    acquire,
    choose,
    experiment,
    normal,
    prefixes,
    settle,
    state,
    trace,
)


def discrete(p, known, credit, s, q):
    # Enumerate latent truth directly under the actual conditional laws.
    n = len(p)
    val = 0.0
    for outcomes in product(range(len(q)), repeat=len(s)):
        weights = []
        for i in range(-1, n):
            v = known if i < 0 else p[i] * (1 if i in s else credit)
            for k, b in zip(s, outcomes, strict=True):
                v *= q[-b - 1] if i == k else q[b]
            weights.append(v)
        val += max(weights)
    return val


@pytest.mark.parametrize("signal", SIGNALS)
@pytest.mark.parametrize("bins", [1, 2, 4, 8])
@pytest.mark.parametrize("credit", [0.0, 0.9, 1.0])
def test_direct_discrete(signal, bins, credit):
    # Include ties, unused latent locations, empty competitors and zero weights.
    q, _ = experiment(signal, bins)
    p = np.array(
        [[0.4, 0.2, 0.1, 0.02], [0.2, 0.2, 0.2, 0.2], [0.5, 0.5, 0.0, 0.0], [0.6, 0.12, 0.1, 0.08]]
    )
    b = np.array([0.22, 0.19, 0.0, 0.0])
    v = State(p, b).evaluate(signal, credit, bins)
    for i, x in enumerate(p):
        for k, r in enumerate(v[i]):
            expected = discrete(x, b[i], credit, tuple(range(k)), q)
            assert abs(expected - r) < 1e-13
            if bins <= 4:
                for s in combinations(range(len(x)), k):
                    assert discrete(x, b[i], credit, s, q) <= r + 1e-13


@pytest.mark.parametrize("signal", SIGNALS)
def test_gaussian_and_loss(signal):
    x = np.linspace(0.00001, 0.99999, 257)
    y = 1 - x
    v = State(np.column_stack((x, np.zeros(len(x)))), y)
    exact = np.array([normal(a, b, signal) for a, b in zip(x, y, strict=True)])
    old = np.maximum(x, y)
    for m in (*RESOLUTIONS, 256):
        z = v.evaluate(signal, 1.0, m)[:, 1]
        q, err = experiment(signal, m)
        assert np.all(z >= old - 1e-13)
        assert np.all(exact >= z - 1e-13)
        assert np.all(z + x * err >= exact - 1e-13)
        # Worst-case threshold occurs at a bin likelihood ratio.
        r = q[::-1] / q
        val = np.array([normal(1, t, signal) - np.maximum(r, t) @ q for t in r])
        assert abs(val.max() - err) < 1e-11
        if m > 1:
            assert np.allclose(q.reshape(-1, 2).sum(1), experiment(signal, m // 2)[0])
        old = z
    delta = 1e-5
    k = (normal(0.3, 0.55, signal + delta) - normal(0.3, 0.55, signal - delta)) / (2 * delta)
    assert (
        abs(
            k
            - 0.3
            * np.exp(-0.5 * (signal / 2 + np.log(0.3 / 0.55) / signal) ** 2)
            / np.sqrt(2 * np.pi)
        )
        < 1e-9
    )
    assert normal(0.0, 1.0, signal) == 1
    assert normal(0.25, 0.0, signal) == 0.25


@pytest.mark.parametrize("signal", SIGNALS)
def test_independent_null(signal):
    # Construct the indicated alternate normal from the pair of endpoints.
    for m in RESOLUTIONS:
        p, _ = experiment(signal, m)
        t = ndtri(np.arange(m + 1) / m)
        assert np.allclose(p, np.diff(ndtr(t + signal / 2)))
        assert np.allclose(p[::-1], np.diff(ndtr(t - signal / 2)))


@pytest.mark.parametrize("credit", CREDITS)
@pytest.mark.parametrize("signal", SIGNALS)
def test_interval_and_stopping(signal, credit):
    scores = np.random.default_rng(59).normal(size=(41, 12))
    x = state(np.column_stack((scores[:, :2], np.sort(scores[:, 2:])[:, ::-1])), 2, 0.67, MAX)
    v = x.evaluate(signal, credit, 128)
    old = x.evaluate(signal, credit, 1)
    for m in RESOLUTIONS:
        u = x.evaluate(signal, credit, m)
        assert np.all(u >= old - 1e-12)
        assert np.all(u + x.mass * experiment(signal, m)[1] + 1e-12 >= v)
        old = u
    for p in (0.0, 0.001, 0.02, 0.1, 0.6):
        actual, levels, cost = settle(x, signal, credit, p, RESOLUTIONS[1:])
        assert np.array_equal(actual, choose(v, p))
        assert np.array_equal(cost, (2 * levels - 2) * MAX)
        approx, depth, proxy = settle(x, signal, credit, p, RESOLUTIONS[1:], True)
        assert np.array_equal(proxy, (2 * depth - 2) * MAX)
        assert np.all((approx >= 0) & (approx <= MAX)) and depth.min() >= 4


@pytest.mark.parametrize("family", FAMILIES)
def test_prices_are_causal(family):
    rng = np.random.default_rng(81)
    s = rng.normal(size=(22, 32))
    s[0] = 0
    s[1, :] = np.arange(32) * 20
    t = rng.normal(size=s.shape) * 3
    states = [x for _, x in prefixes(s, t)]
    table, rounds = trace(Rule(family, 1.0, 2.0, 0.975, 0.01), states, BASE)
    for j, price in enumerate(PRICES):
        rule = Rule(family, 1.0, 2.0, 0.975, price)
        charged = np.zeros_like(t, dtype=int)
        batches = []

        def ask(i, k, charged=charged, batches=batches):
            assert not charged[i, k].any()
            batches.append(len(i))
            charged[i, k] += 1
            return t[i, k]

        buy = acquire(rule, s, ask)
        assert charged.max() <= 1 and np.array_equal(buy.seen, charged > 0)
        assert np.array_equal(buy.counts, table[:, j])
        assert np.array_equal(buy.turns.max(1), rounds[:, j])
        assert len(batches) == rounds[:, j].max()
        assert np.array_equal(
            np.take_along_axis(buy.seen, buy.order, axis=1),
            np.arange(32)[None, :] < buy.counts[:, None],
        )
        other = np.where(charged, t, np.nan)
        check = acquire(rule, s, lambda i, k, other=other: other[i, k])
        assert np.array_equal(check.turns, buy.turns)
        assert np.array_equal(check.score, buy.score)


def test_no_information():
    s = np.zeros((3, 32))

    def fail(i, j):
        raise AssertionError("Expected no paid calls")

    for family in FAMILIES:
        rule = Rule(family, 1.0, 2.0, 1.0, 0.001)
        assert not acquire(rule, s, fail, 1).seen.any()
    with pytest.raises(ValueError):
        state(np.arange(16)[None], 0, 1.0, 2)
    with pytest.raises(ValueError):
        experiment(1.0, 3)
    with pytest.raises(ValueError):
        State(np.array([[0.6, 0.4, 0.3]]), np.array([0.2])).evaluate(1.0, 1.0, 2)
    with pytest.raises(ValueError):
        State(np.array([[0.1, 0.4, 0.3]]), np.array([0.0])).evaluate(1.0, 1.0, 2)
    with pytest.raises(ValueError):
        State(np.array([[0.2, np.nan]]), np.array([0.0])).evaluate(1.0, 1.0, 2)
    with pytest.raises(ValueError):
        Rule("oracle", 1.0, 2.0, 1.0, 0.0)
