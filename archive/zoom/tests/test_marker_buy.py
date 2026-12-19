from itertools import product

import numpy as np
import pytest

from src.marker_buy import Channel, Windows


def choices(n, cap):
    all_bits = np.array(list(product((False, True), repeat=n)), bool)
    return all_bits[all_bits.sum(1) <= cap]


@pytest.mark.parametrize("seed", range(240))
def test_overlaps(seed):
    g = np.random.default_rng(seed + 617)
    n = seed % 10 + 1
    cap = g.integers(0, n + 1)
    count = int(g.integers(1, 48))
    a = g.integers(n, size=count)
    b = g.integers(a + 1, n + 1)
    work = Windows(n, a, b)
    rewards = g.integers(-5, 9, count) * 0.125
    plans = choices(n, cap)
    active = np.column_stack([plans[:, i:j].all(1) for i, j in zip(a, b, strict=True)])
    credit = active @ rewards
    winner = work.assign(rewards, cap)
    seen = work.ready(winner)
    assert np.isclose(rewards @ seen, credit.max())
    assert winner.sum() == plans[credit == credit.max()].sum(1).min()
    assert np.isclose(work.shares(rewards).sum(), rewards.sum())
    for i in np.flatnonzero(active.any(1))[:4]:
        assert np.array_equal(work.ready(plans[i]), active[i])


def oracle(c, buy, cap):
    # For each purchase, collect all locally observable responses as disjoint atoms.
    # A direct fraction optimizer sorts the atoms by conditional precision.
    # For tiny instances cross-check by trying every possible local output, including censoring.
    best = 0.0
    for plan in choices(buy.n, cap):
        observed = buy.ready(plan)
        numer = np.r_[c.true[observed].ravel(), c.prior[~observed]]
        mass = np.r_[c.mass[observed].ravel(), np.ones((~observed).sum())]
        ok = mass > 0
        numer, mass = numer[ok], mass[ok]
        order = np.argsort(-numer / mass)
        ratios = 2 * numer[order].cumsum() / (c.positives + mass[order].cumsum())
        if len(numer) <= 9:
            x = choices(len(numer), len(numer))
            brute = 2 * (x @ numer) / (c.positives + x @ mass)
            assert max(brute) == pytest.approx(ratios.max())
        best = max(best, ratios.max())
    return best


@pytest.mark.parametrize("seed", range(180))
def test_fraction(seed):
    g = np.random.default_rng(1203 + seed)
    n, m, k = 1 + seed % 6, 1 + seed % 12, 1 + seed % 7
    a = g.integers(n, size=m)
    b = g.integers(a + 1, n + 1)
    cap = int(g.integers(0, n + 1))
    w = Windows(n, a, b)
    data = g.integers(0, 5, (2, m, k))
    data[0, :, 0] += 1
    t, f = data / data.sum((0, 2))[None, :, None]
    c = Channel(t, f)
    best = oracle(c, w, cap)
    z = c.plan(w, cap)
    assert z.lower == pytest.approx(best)
    assert z.upper == pytest.approx(best)
    assert (np.diff(np.array(z.curve)[:, 0]) >= -1e-10).all()
    assert (np.diff(np.array(z.curve)[:, 2]) <= 1e-10).all()
    for cut in (1, 2):
        x = c.plan(w, cap, limit=cut)
        assert x.lower <= best + 1e-9 and x.upper >= best - 1.0e-9
    for price in (0.0, 0.2, 0.39, 0.5, 0.75, 1.0):
        v = c.value(price)
        assert np.all(v >= 0)
        perfect = np.minimum(c.prior * (1 - price), (1 - c.prior) * price)
        assert np.all(v <= (perfect + 1e-10))


def test_a_partial_response_does_not_count():
    w = Windows(3, [0, 0, 1], [1, 2, 3])
    x = w.assign([0.25, 0.25, 1.0], 2)
    assert x.tolist() == [False, True, True]
    assert w.ready(x).tolist() == [False, False, True]
    assert w.assign([0.0, 0.0, 1.0], 1).sum() == 0
    assert Windows(0, [], []).assign([], 0).size == 0


def test_repeated_payments_change_the_best_action():
    w = Windows(3, [0, 0, 2], [2, 1, 3])
    credit = np.array([1.0, 0.4, 0.51])
    assert w.assign(credit, 2).tolist() == [True, True, False]
    fractional = np.argsort(-w.shares(credit))[:2]
    assert set(fractional) == {0, 2}


@pytest.mark.parametrize(
    "start,end", [([-1], [1]), ([0], [3]), ([1], [1]), ([0.5], [1]), ([0, 1], [1])]
)
def test_bad_keys(start, end):
    with pytest.raises(ValueError):
        Windows(2, start, end)


def test_checks():
    w = Windows(1, [0], [1])
    with pytest.raises(ValueError):
        w.ready([1])
    with pytest.raises(ValueError):
        w.assign([1], 2)
    with pytest.raises(ValueError):
        w.assign([np.inf], 1)
    with pytest.raises(ValueError):
        Channel([[0.0]], [[0.5]])
    with pytest.raises(ValueError):
        Channel([[0.0]], [[1.0]]).plan(w, 1)
    with pytest.raises(ValueError):
        Channel([[0.4]], [[0.6]]).value(-1)
