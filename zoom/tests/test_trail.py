from functools import lru_cache
from itertools import permutations

import numpy as np
import pytest

from src.beacon_field import SIZE, Benefit
from src.lantern import CELL, Channel, categories
from src.lantern_stage import calculate
from src.trail import (
    ALWAYS,
    EXACT,
    IMMEDIATE,
    METHODS,
    PERFECT,
    PRIOR,
    WEIGHT,
    Access,
    sequential,
    solve,
    verify_trace,
)
from tests.test_lantern import channel
from tests.test_lantern_stage import example


def small(seed):
    rng = np.random.default_rng(seed)
    d = seed % 3 + 2
    p = np.zeros(8)
    p[:d] = rng.dirichlet(np.ones(d + 1))[:d]
    v = p * rng.uniform(0.1, 2.4, 8)
    a = rng.dirichlet(np.ones(2), 8)
    b = rng.dirichlet(np.ones(2), 8)
    t = rng.random() * 0.65
    base = min(v.max(), rng.random() * 0.35)
    return d, Channel(p[None], a[None], b[None]), Benefit(v[None], np.array([base])), float(t)


def posterior_value(d, law, field, price, method, forced):
    """Use the ordinary posterior and all labeled histories. No density transform."""
    p = law.prior[0]
    v = field.weights[0]
    alpha = law.yes[0]
    beta = law.no[0]
    prior = np.r_[p[:d], 1 - p.sum()]
    reward = v[:d] / p[:d]

    @lru_cache(None)
    def recurse(hist):
        posterior = prior.copy()
        remaining = []
        for i, k in enumerate(hist):
            if k == -1:
                remaining.append(i)
                continue
            for j in range(d + 1):
                posterior[j] *= alpha[i, k] if i == j else beta[i, k]
        posterior /= posterior.sum()
        start = len(remaining) == d
        base = field.fallback[0] if start else 0.0
        best = (-np.inf if start and forced else base, 0.0)
        if not remaining:
            return best
        if method != EXACT:
            key = p if method == PRIOR else v
            remaining = [max(remaining, key=lambda a: key[a])]
        for j in remaining:
            val = posterior[j] * reward[j] - price
            count = 1.0
            for k in (0, 1):
                chance = posterior[j] * alpha[j, k] + (1 - posterior[j]) * beta[j, k]
                b, c = recurse(hist[:j] + (k,) + hist[j + 1 :])
                val += chance * b
                count += chance * c
            if val > best[0]:
                best = val, count
        return best

    return recurse((-1,) * d)


@pytest.mark.parametrize("seed", range(47))
def test_exact(seed):
    d, law, field, fee = small(118 + seed)
    for mode in (EXACT, PRIOR, WEIGHT):
        for force in (False, True):
            x = solve(law, field, [fee], mode, force)
            value, num = posterior_value(d, law, field, fee, mode, force)
            assert np.isclose(x.value[0, 0], value, atol=1e-12)
            assert np.isclose(x.expected[0, 0], num, atol=1e-12)
            assert 0 <= x.reference[0, 0] <= 8.00000000001
    oracle = solve(law, field, [fee], PERFECT)
    best = field.fallback[0]
    for k in range(1, d + 1):
        for order in permutations(range(d), k):
            score = 0
            remaining = 1
            for j in order:
                score += field.weights[0, j] - fee * remaining
                remaining -= law.prior[0, j]
            best = max(best, score)
    assert np.isclose(oracle.value[0, 0], best)
    assert oracle.value[0, 0] >= solve(law, field, [fee]).value[0, 0] - 1e-10


@pytest.mark.parametrize("seed", range(16))
def test_bounds_and_slopes(seed):
    r, forecast = channel(seed, n=10)
    law = forecast.reduce(2)
    field = Benefit(law.prior * r.uniform(1, 10, (10, 8)), r.random(10))
    prices = [0, 0.008, 0.04, 0.2, 0.8, 1.2, 2.0, 4.0, 8.0, 12.0]
    full = solve(law, field, prices)
    perfect = solve(law, field, prices, PERFECT)
    two = calculate(law, field, prices)[0]
    assert np.all(full.value + 1e-11 >= two)
    assert np.all(full.value <= perfect.value + 1e-11)
    assert np.all(full.visits <= 6561)
    assert np.all(np.diff(full.expected, axis=0) < 1e-10)
    assert np.all(np.diff(full.value, axis=0) < 1e-10)
    for mode in (PRIOR, WEIGHT):
        assert np.all(solve(law, field, prices, mode).value <= full.value + 1e-11)
    step = 0.000001
    u = solve(law, field, [0.3 - step, 0.3, 0.3 + step])
    assert np.all((u.value[0] - u.value[1]) / step >= u.expected[1] - 1e-8)
    assert np.all((u.value[1] - u.value[2]) / step <= u.expected[1] + 1e-8)
    left, mid, right = [
        solve(law, field, [0.3], density=np.full(10, z)).value[0]
        for z in [1.01 - step, 1.01, 1.01 + step]
    ]
    test = solve(law, field, [0.3], density=np.full(10, 1.01))
    assert np.all((left - mid) / step >= 0.3 * test.reference[0] - 1e-8)
    assert np.all((mid - right) / step <= 0.3 * test.reference[0] + 1e-8)


@pytest.mark.parametrize("seed", range(8))
def test_sequential(seed):
    y, z, tables, est, ledger = example(seed + 17, 30)
    r, prior = channel(55 + seed, 30)
    truth = np.arange(8) == r.integers(10, size=30)[:, None]
    field = Benefit(prior.prior * r.uniform(1, 6, (30, 8)), r.random(30))
    for mode in METHODS:
        for h in (2, 5, 15) if mode in (IMMEDIATE, ALWAYS) else (2,):
            law = prior.reduce(h)
            mandatory = mode == ALWAYS or bool(seed % 2)
            events = CELL[h][categories(y, z)] if mode != PERFECT else truth
            oracle = (lambda i, j: truth[i, j]) if mode == PERFECT else None
            tap = Access(z)
            trace = sequential(y, law, field, 0.22, mode, mandatory, tap, oracle)
            tap.match(trace)
            batch = solve(law, field, [0.22], mode, mandatory, observations=events.astype(np.uint8))
            assert np.array_equal(trace.mask, batch.mask[0])
            assert np.array_equal(trace.trace, batch.trace[0])
            assert np.array_equal(trace.visits, batch.visits[0])
            hst = verify_trace(trace.trace, trace.mask)
            if mandatory:
                assert np.all(hst[:, 0] >= 0)
            altered = z.copy()
            hidden = (trace.mask[:, None] & (1 << np.arange(8))) == 0
            altered[hidden] = np.nan
            replay = sequential(y, law, field, 0.22, mode, mandatory, Access(altered), oracle)
            assert np.array_equal(replay.trace, trace.trace)
            assert np.array_equal(trace.billed, ledger.choose(trace.mask)["tokens"])
            assert np.array_equal(SIZE[trace.mask], (hst >= 0).sum(1))


def test_bad_calls():
    _, z, *_ = example(3)
    access = Access(z)
    i = np.arange(4)
    access(i, i)
    with pytest.raises(ValueError):
        access(i, i)
    with pytest.raises(ValueError):
        access(np.array([7]), np.array([4]))
    _, law, field, _ = small(128)
    with pytest.raises(ValueError):
        solve(law, field, [0.3], 3, False, remaining=np.zeros(1, np.uint8))
    with pytest.raises(ValueError):
        solve(law, field, [-1])
    with pytest.raises(ValueError):
        solve(law, field, [0.2], observations=np.array([0], np.uint8))
    with pytest.raises(ValueError):
        verify_trace(np.array([0x11], np.uint32), np.array([1], np.uint8))
