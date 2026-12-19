from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from src.beacon import locate, strength
from src.beacon_field import BITS, PRICES, SIZE
from src.ceiling import ONE, ZERO, Q, bayes, bits, subset_sums
from src.ceiling_cases import random_case
from src.lantern import CELL, categories
from src.opportunity import Distribution
from src.separator import Line, Test, minimize
from src.trail import Access, history
from src.verdict import FAMILIES, Forecast, depth, forecast, play
from tests.test_beacon import example


def rational(sites, paid, z):
    # Enumerate every subset of outcomes eligible for a second read at each site.
    t = Test(sites, 1, paid, z)
    a = t.a
    one = []
    two = []
    for i, site in enumerate(sites):
        rest = [k for k in range(len(sites)) if k != i]
        choices = []
        for (p, w), d in zip(site.law, site.delta, strict=True):
            current = max([paid, w] + [a[k] for k in rest])
            best = current
            for k in rest:
                other = max([paid, w] + [a[j] for j in rest if j != k])
                best = max(best, sum(q * max(other, v) for q, v in sites[k].law))
            choices.append((p * current, p * best, p * (z + d)))
        one.append((sum(row[0] for row in choices) - t.hi) / z)
        two.append(
            max(
                (sum(row[flag] for row, flag in zip(choices, use, strict=True)) - t.hi)
                / (z + sum(row[2] * flag for row, flag in zip(choices, use, strict=True)))
                for use in product((0, 1), repeat=len(choices))
            )
        )

    def oracle(u):
        costs = subset_sums(t.charges(u))
        group = max(range(1, len(costs)), key=lambda j: costs[j] / t.f[j])
        slope = sum(k == t.j for k in bits(group)) - sum(
            p for k in bits(group) for p, y in sites[k].law if y >= u
        )
        return Line(u, group, slope / t.f[group], costs[group] / t.f[group])

    return [max(one), max(two), minimize(t.lo, t.hi, oracle).y, oracle(t.hi).value], (one, two)


def tiny(sites, paid=ZERO, z=ONE, seed=1):
    m = len(sites[0].events)
    a = np.zeros((1, 8))
    y = np.zeros((1, 8, m))
    n = np.zeros_like(y)
    d = np.zeros_like(y)
    addr = np.sort(np.random.default_rng(seed).permutation(8)[: len(sites)])
    for i, s in zip(addr, sites, strict=True):
        a[0, i] = s.prior * s.before
        n[0, i], y[0, i] = zip(*s.law, strict=True)
        d[0, i] = s.delta
    model = Forecast(a, y, n, d, None, None)
    values = model.quote(
        np.array([sum(1 << j for j in addr)], np.uint8),
        np.array([float(z)]),
        np.array([float(paid)]),
        np.array([0]),
    )
    return addr, values


@pytest.mark.parametrize("seed", range(140))
def test_exact_prices(seed):
    sites = random_case(341 + seed, 1 + (seed % 5), 1 + (seed // 5) % 4, True)
    paid = Q(0) if seed % 3 == 0 else Q(seed % 19, 32)
    z = ONE + Q(seed % 4, 8)
    addr, v = tiny(sites, paid, z, seed)
    exact, orders = rational(sites, paid, z)
    assert exact == sorted(exact)
    assert 0 <= v.gap[0] < 1e-10
    assert 1 <= v.probes[0] < 128
    np.testing.assert_allclose(v.price[0], np.array(exact, float), rtol=0, atol=2e-12)
    for k, j in enumerate(v.order[0]):
        assert orders[k][addr.tolist().index(j)] == exact[k]


@pytest.mark.parametrize("seed", range(24))
def test_true_posterior(seed):
    sites = random_case(1771 + seed, 2 + seed % 2, 3, True)
    p, _ = rational(sites, ZERO, ONE)
    base = max(s.prior * s.before for s in sites)
    assert bayes(sites, p[2]).value == base
    if p[1] > 0:
        assert bayes(sites, p[1] - min(p[1], Q(1, 10**7))).value > base


def sample(seed, n=13):
    y, raw = example(seed, n)
    rng = np.random.default_rng(seed)
    raw[:, :, 2] += rng.normal(8, 7, (n, 8))
    law = Distribution.from_logits(
        rng.normal(size=(n, 9)), rng.normal(size=(n, 8)), rng.normal(size=(n, 8, 4, 60))
    ).verify()
    return y, raw, law


@pytest.mark.parametrize("key", list(FAMILIES))
def test_adapted_replay(key):
    y, raw, law = sample(15)
    policy, rule, length, prior = FAMILIES[key]
    model = forecast(y, law, 2, 8, length, prior, np.full((len(raw), 8), 1.0 / 8))
    gate = Access(raw)
    full = play(y, model, gate, policy, count=8, audit=True)
    gate.match(full.action)
    assert (np.diff(full.price, axis=2) >= -1e-10).all()
    assert np.max(full.gap) < 2e-10
    paths = history(full.action.trace)
    rank = full.order[:, :, 0 if policy == "one" else 1]
    np.testing.assert_array_equal(paths, rank)
    i = np.arange(len(raw))
    prices = PRICES[::5]
    counts = depth(full.price, policy, prices)
    assert np.all(np.diff(counts, axis=0) <= 0)
    for fee, v in zip(prices, counts, strict=True):
        gate = Access(raw)
        live = play(y, model, gate, policy, fee)
        gate.match(live.action)
        mask = live.action.mask
        np.testing.assert_array_equal(SIZE[mask], v)
        np.testing.assert_array_equal(
            history(live.action.trace), np.where(np.arange(8) < v[:, None], paths, -1)
        )
        np.testing.assert_array_equal(
            live.choice(rule), full.answer[i, v, ("utility", "plain", "fixed").index(rule)]
        )
        seen = BITS[mask]
        j = 2 * np.where(seen, strength(y, raw), -np.inf).argmax(1) + 1
        np.testing.assert_array_equal(live.choice("fixed"), np.where(v == 0, 2 * locate(y), j))
        mark = CELL[length][categories(y, raw)]
        at = i[:, None], np.arange(8), mark
        scores = np.where(seen, model.pay[at], model.base)
        for tag, w in (("utility", 1), ("plain", model.weight)):
            chosen = np.argmax(scores / w, axis=1)
            np.testing.assert_array_equal(
                live.choice(tag), 2 * chosen + (model.revise[at] & seen)[i, chosen]
            )
        if policy == "force":
            assert np.min(v) >= 1


@pytest.mark.parametrize("seed", range(12))
def test_no_undisclosed_influence(seed):
    y, raw, law = sample(552 + seed)
    model = forecast(y, law, 2, 2)
    a = play(y, model, Access(raw), fee=0.083)
    unseen = ~BITS[a.action.mask]
    other = raw.copy()
    other[:, :, 2][unseen] += 100
    b = play(y, model, Access(other), fee=0.083)
    for x, z in zip(
        (a.answer, a.price, a.order, a.action.trace),
        (b.answer, b.price, b.order, b.action.trace),
        strict=True,
    ):
        np.testing.assert_array_equal(x, z)


def test_checks():
    y, raw, law = sample(42)
    model = forecast(y, law, 0, 0)
    for key in ("wrong", "binary"):
        with pytest.raises(ValueError):
            play(y, model, Access(raw), key)
    for count in (-1, 10, True):
        with pytest.raises(ValueError):
            play(y, model, Access(raw), count=count)
    with pytest.raises(ValueError):
        play(y, model, lambda i, j: raw[i, j] + 1, count=1)
    with pytest.raises(ValueError):
        forecast(y, law, 2, 0)
    with pytest.raises(ValueError):
        forecast(y, law, 0, 0, prior="tree")
    with pytest.raises(ValueError):
        play(y, replace(model, null=model.null * 0.7), Access(raw))
    with pytest.raises(ValueError):
        play(y, model, Access(raw), count=5, rank=np.zeros_like(raw[:, :, 1], int))
