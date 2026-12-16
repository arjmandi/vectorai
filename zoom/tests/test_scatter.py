from itertools import permutations, product

import numpy as np
import pytest

from src.scatter import gauss, gradient, inputs, prices, solo
from src.scatter_fit import LEVEL, PRIMARY, Distribution, Ledger, bins, cheap, initial, reports
from src.scatter_policy import (
    ALLOWANCE,
    BASIC,
    CHARGES,
    COUPLED,
    GAINS,
    KINDS,
    NAMES,
    allocate,
    buy,
    choose,
    displaced,
    pick,
    prefix,
)


def brute(keep, skip, paid, mass, frozen, t):
    """Enumerate all realized values and random retained sets."""
    m = len(keep)
    choices = []
    for j in range(m):
        q = keep[j]
        if frozen[j]:
            choices.append([(0, 1 - q), (skip[j], q)])
            continue
        choices.append(
            [(0, 1 - q), (skip[j], q * (1 - t[j]))]
            + [(x, q * t[j] * p) for x, p in zip(paid[j], mass[j], strict=True)]
        )
    return sum(max(x for x, _ in row) * np.prod([w for _, w in row]) for row in product(*choices))


@pytest.mark.parametrize("seed", range(12))
def test_derivative(seed):
    rng = np.random.default_rng(seed)
    m = 1 + seed % 4
    q = rng.uniform(0.001, 0.9, m)
    p = rng.dirichlet([1, 2], m)
    v = rng.integers(0, 6, size=(m, 2)).astype(float)
    a = (v * p).sum(1)
    fixed = rng.random(m) < 0.15
    if seed % 3 == 2:
        q[0] = 0.0
    x, w = gauss((m + 1) // 2)
    t = np.r_[0.0, x, 1.0]
    V, G = gradient(q[None], a[None], v[None], p[None], fixed[None], t)
    for k, u in enumerate(t):
        theta = np.full(m, u)
        assert V[0, k] == pytest.approx(brute(q, a, v, p, fixed, theta), abs=1e-12)
        for i in range(m):
            one, zero = theta.copy(), theta.copy()
            one[i] = 1.0
            zero[i] = 0.0
            ref = brute(q, a, v, p, fixed, one) - brute(q, a, v, p, fixed, zero)
            assert G[0, k, i] == pytest.approx(ref, abs=1e-12)
    assert np.min(G) >= -1e-12
    np.testing.assert_array_equal(G[0, :, fixed], 0.0)
    assert (w @ G[0, 1:-1]).sum() == pytest.approx(V[0, -1] - V[0, 0], abs=1e-12)


@pytest.mark.parametrize("seed", range(8))
def test_lengths(seed):
    rng = np.random.default_rng(seed)
    m = 2 + seed % 5
    p = rng.dirichlet(np.ones(4), m)
    v = rng.random((m, 4))
    a = (p * v).sum(1)
    w = rng.integers(1, 1024, size=m)
    law = Distribution(p[None], v[None], a[None])
    fixed = rng.uniform(size=(1, m)) < 0.2
    params = inputs(w[None], a[None], law, fixed)

    def value(perm):
        return np.sum(a[list(perm)] * np.exp(-np.cumsum(w[list(perm)]) / 1024))

    opt = max(value(t) for t in permutations(range(m)))
    E, D = gradient(*params, [0.0])
    assert E[0, 0] == pytest.approx(opt, abs=1e-12)
    np.testing.assert_allclose(prices(w[None], a[None], law, fixed, 0), D[:, 0], atol=1e-13)
    for r in (0, 1, 3, 8):
        out = prices(w[None], a[None], law, fixed, r)
        assert np.all(out <= solo(law, w[None]) + 1e-12)


def test_underflow_and_deterministic_ties():
    n = 4096
    q = np.full((1, n), 0.5)
    v = np.ones((1, n, 2))
    v[:, :, 1] = 3
    p = np.full_like(v, 0.5)
    frozen = np.zeros_like(q, bool)
    skip = 2 * np.ones_like(q)
    E, D = gradient(q, skip, v, p, frozen, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(E, [[2.0, 3.0, 3.0]], atol=1e-10)
    np.testing.assert_allclose(D[0, 0], 0.25, atol=1e-10)
    np.testing.assert_allclose(D[0, 1:], 0.0, atol=1e-10)
    for bad in (p * 1.1, p * np.nan, p * -1.0):
        with pytest.raises(ValueError):
            gradient(q, skip, v, bad, frozen, [0.0])
    with pytest.raises(ValueError):
        gradient(q, skip, v, p, frozen, [1.1])


def sample(n, seed=712):
    rng = np.random.default_rng(seed)
    s = rng.normal(-6, 2, (n, 512))
    price = rng.integers(32, 385, s.shape)
    w = rng.integers(10, 1100, s.shape)
    z = rng.normal(3.4, 1.3, s.shape)
    p = rng.dirichlet(np.ones(len(LEVEL)), s.shape)
    delta = rng.normal(0, 2.0, p.shape)
    m = initial(s)
    delta[m] = 0
    d = Distribution.from_scores(s, p, delta, 0.75)
    return s, price, w, z, d


def test_observation():
    s, price, w, z, d = sample(3)
    led = Ledger(z)
    paid = initial(s)
    assert paid.sum() == 24
    answers = led.pay(paid)
    copy = answers.copy()
    answers[:] = 0.0
    np.testing.assert_array_equal(led.record()[1], copy)
    assert not np.shares_memory(led.record()[0], led.record()[0])
    with pytest.raises(ValueError):
        led.pay(paid)
    with pytest.raises(ValueError):
        led.pay(~paid[:1])
    data = {
        PRIMARY: s,
        "words": w,
        "ids": np.broadcast_to(np.arange(512), s.shape),
        "role_faces": np.ones((*s.shape, 4)),
    }
    x = cheap(data, price, paid, copy)
    assert x.shape == (3, 512, 34)
    assert reports(x[paid], copy).shape == (24, 45)
    np.testing.assert_array_equal(
        bins(np.array([0.4999, 0.5, 1.49, 1.5, 3.55, 12.0, 100.0])), [0, 1, 1, 2, 4, 12, 12]
    )
    with pytest.raises(ValueError):
        cheap(data, price, ~paid, copy)
    with pytest.raises(ValueError):
        d.revise(paid, z)
    updated = d.revise(paid, copy)
    np.testing.assert_array_equal(updated[~paid], d.mean[~paid])


@pytest.mark.parametrize("method", (*BASIC, *COUPLED))
def test_no_hidden_access(method):
    s, price, w, z, d = sample(3)
    mask = initial(s)

    def run(y):
        led = Ledger(y)
        led.pay(mask)
        budget = allocate(method, 64, s, w, price, d, led)
        spent, seen = led.record()
        if method == "prefix":
            np.testing.assert_array_equal(spent, prefix(s, 64))
        else:
            assert not (spent & ~mask & (w > 1024)).any()
        assert budget == price[prefix(s, 64)].sum()
        assert price[spent].sum() <= budget
        return d.logits(spent, seen), spent, led.receipts

    choice, spend, bill = run(z)
    other, repeat, trace = run(np.where(spend, z, np.nan))
    np.testing.assert_array_equal(choice, other)
    np.testing.assert_array_equal(spend, repeat)
    np.testing.assert_array_equal(bill, trace)


@pytest.mark.parametrize("seed", range(19))
def test_scan(seed):
    rng = np.random.default_rng(seed)
    w = rng.integers(1, 31, (7, 4))
    score = rng.integers(1, 12, w.shape)
    mask = rng.integers(2, size=w.shape).astype(bool)
    budget = 17 * seed
    purchase = buy(score, mask, w, budget)
    expected = np.zeros_like(mask)
    for j in np.argsort(-score.ravel(), kind="stable"):
        if mask.flat[j] and w.flat[j] <= budget:
            budget -= w.flat[j]
            expected.flat[j] = True
    np.testing.assert_array_equal(purchase, expected)
    rolled = displaced(score, mask)
    np.testing.assert_array_equal(np.sort(rolled[mask]), np.sort(score[mask]))


def test_frozen_choices():
    table = [
        dict(kind=k, method=m, fee=f, gain=g, reward=1.0)
        for k, m, f, g in product(KINDS, NAMES, CHARGES, GAINS)
    ]
    assert all(t["gain"] == 0.5 and t["fee"] == 0.5 and t["method"] == "blend" for t in pick(table))
    with pytest.raises(ValueError):
        pick(table[1:])
    options = [
        dict(method=m, depth=d, reward=1.0, tokens=int(m != "solo"))
        for m, d in product(BASIC, ALLOWANCE)
    ]
    assert all(t["method"] == "solo" for t in choose(options))
    with pytest.raises(ValueError):
        choose(options + options[:1])
