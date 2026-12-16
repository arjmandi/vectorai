from dataclasses import replace
from functools import lru_cache

import numpy as np
import pytest

from src.beacon_field import Benefit
from src.lantern import CELL, Channel, categories
from src.native import extension
from src.prism import (
    CHECK,
    END,
    GRIDS,
    ROOT,
    Reader,
    combine,
    compare,
    conceal,
    execute,
    information_check,
    replay,
    usage,
)
from src.trail import solve
from tests.test_lantern import channel
from tests.test_lantern_stage import example


def sample(seed, h, d=3):
    r = np.random.default_rng(seed)
    p = np.zeros(8)
    p[:d] = r.dirichlet(np.ones(d + 1))[:d]
    a = r.dirichlet(np.ones(h), 8)
    b = r.dirichlet(np.ones(h), 8)
    v = p * r.uniform(0.5, 2.4, 8)
    base = min(v.max(), r.uniform(0, 0.12))
    return p, v, base, a, b, r.uniform(0.04, 0.3)


def posterior(p, v, base, a, b, price, d=3):
    """Exact Bayes decision in the probability simplex, without any scalar reduction."""
    m = np.r_[p[:d], 1 - p.sum()]
    rewards = v[:d] / p[:d]

    @lru_cache(None)
    def value(history):
        q = m.copy()
        for i, t in enumerate(history):
            if t >= 0:
                q *= np.where(np.arange(d + 1) == i, a[i, t], b[i, t])
        q /= q.sum()
        gains = [base if history == (-1,) * d else 0]
        for j in range(d):
            if history[j] >= 0:
                continue
            gain = q[j] * rewards[j] - price
            for y in range(a.shape[1]):
                prob = q[j] * a[j, y] + (1 - q[j]) * b[j, y]
                gain += prob * value(history[:j] + (y,) + history[j + 1 :])
            gains.append(gain)
        return max(gains)

    return value((-1,) * d)


def evaluate(plan, root, p, v, base, a, b, fee, d=3):
    """Play the actual knot transitions for each possible future under every winner."""

    def follow(winner, subset, knot, action):
        if action == END:
            return (base if subset == ROOT else 0), 0
        assert 0 <= action < d and subset & (1 << action)
        row = a[action] if winner == action else b[action]
        val = (v[action] / p[action] if winner == action else 0) - fee
        reads = 1.0
        for y, prob in enumerate(row):
            tail = plan.reply(subset, knot, y)
            assert tail[0] == subset ^ (1 << action)
            z, c = follow(winner, *tail)
            val += prob * z
            reads += prob * c
        return val, reads

    mass = np.r_[p[:d], 1 - p.sum()]
    vv = np.array([follow(j, ROOT, 0, root) for j in range(d + 1)])
    return (*tuple(mass @ vv), vv[-1, 1])


@pytest.mark.parametrize("h", (2, 5, 15))
@pytest.mark.parametrize("seed", range(14))
def test_execution(seed, h):
    args = sample(15 + seed, h)
    correct = posterior(*args)
    for n in (2, 9, 64):
        solver = extension("prism").Plan(n, h, bool(seed % 2), args[-1])
        lo, hi, cost, count, margin, action, edge, *rest = solver.fit(*args[:-1])
        assert lo - 1e-11 <= correct <= hi + 1e-11
        np.testing.assert_allclose(
            (lo, cost, count), evaluate(solver, action, *args), atol=1e-11, rtol=0
        )
        assert hi - lo <= args[-1] * 7 * edge * 2 / n + 1e-11
        assert rest[0] >= 1


@pytest.mark.parametrize("seed", range(12))
def test_full_binary(seed):
    r, law = channel(seed + 83, n=5)
    field = Benefit(law.prior * r.uniform(1, 8, (5, 8)), r.random(5))
    signals = r.integers(15, size=(5, 8))
    bit = law.reduce(2)
    for price in (0.008, 0.165, 0.46, 1.4, 9.0):
        exact = solve(bit, field, [price], observations=CELL[2][signals].astype("B"))
        for curved in (True, False):
            for n in (1, 8, 63):
                out = execute(bit, field, price, replay(signals), (n,), curved)
                out.binary(exact)
                assert np.all(out.gap <= out.apriori(price, curved) + CHECK)
                if price == 9:
                    assert not out.mask.any() and not out.edge.any() and not out.gap.any()
    fake = replace(exact, value=exact.value + 10)
    with pytest.raises(ValueError):
        out.binary(fake)
    with pytest.raises(ValueError):
        out.binary(replace(exact, first=exact.first * 0))
    with pytest.raises(ValueError):
        replace(out, lower=out.upper + 0.01).checked(9, False)


@pytest.mark.parametrize("seed", range(6))
def test_visible(seed):
    y, raw, tables, est, ledger = example(seed + 35, 21)
    r, law = channel(seed + 67, 21)
    field = Benefit(law.prior * r.uniform(0.3, 5, (21, 8)), r.random(21))
    marks = categories(y, raw)
    previous = None
    for h in (2, 5, 15):
        current = law.reduce(h)
        fee = 0.5
        observed = Reader(y, raw)
        live = execute(current, field, fee, observed)
        observed.verify(live)
        assert np.array_equal(observed.bill, ledger.choose(live.mask)["tokens"])
        frozen = [execute(current, field, fee, replay(marks), (g,)) for g in GRIDS]
        result = combine(frozen, fee)
        compare(live, result)
        limited = conceal(marks, result.mask)
        compare(live, execute(current, field, fee, replay(limited)))
        redacted = raw.copy()
        redacted[limited > 14] = np.nan
        compare(live, execute(current, field, fee, Reader(y, redacted)))
        if previous is not None:
            information_check(previous, live)
        previous = live
        with pytest.raises(ValueError):
            information_check(replace(live, lower=live.upper + 1), live)
        assert np.all(usage(live) <= 8)
        with pytest.raises(ValueError):
            compare(result, replace(result, trace=result.trace + 1))


def test_invalid():
    p, v, base, a, b, price = sample(9, 5)
    plan = extension("prism").Plan
    with pytest.raises(ValueError):
        plan(50000, 5, False, price)
    with pytest.raises(ValueError):
        plan(16, 5, True, 0)
    solver = plan(16, 5, True, price)
    with pytest.raises(ValueError):
        solver.reply(255, 0, 1)
    solver.fit(p, v, base, a, b)
    for key in [(0, 0, 0), (255, -1, 0), (257, 0, 1), (255, 0, 9)]:
        with pytest.raises(ValueError):
            solver.reply(*key)
    for record in [(p * 20, v, base, a, b), (p, v, base, a, b * 0), (p, v, base, a, b[:5])]:
        with pytest.raises(ValueError):
            solver.fit(*record)
    with pytest.raises(ValueError):
        solver.reply(255, 0, 1)
    law = Channel(p[None], a[None], b[None])
    field = Benefit(v[None], np.zeros(1))
    with pytest.raises(ValueError):
        execute(law, field, 0.001, replay(np.full((1, 8), 15)))


def test_ties_and_disclosure():
    p = np.zeros((1, 8))
    p[0, :2] = 0.5
    a = np.broadcast_to([0.0, 1.0], (1, 8, 2)).copy()
    b = np.broadcast_to([0.99999, 0.00001], (1, 8, 2)).copy()
    s = np.zeros((1, 8), int)
    law = Channel(p, a, b)
    field = Benefit(p, np.zeros(1))
    coarse = execute(law, field, 0.6, replay(s), (2,))
    assert coarse.first[0] == 0 and coarse.margin[0] <= CHECK
    assert usage(coarse)[0] == 2 and coarse.lower[0] > 0.09
    s[0, 0] = 14
    fine = execute(law, field, 0.6, replay(s), (128,))
    assert fine.mask[0] == 1
    fine.binary(solve(law, field, [0.6]))
    tie = execute(law, field, 0.5, replay(s), (32,))
    tie.binary(solve(law, field, [0.5]))
    assert tie.margin[0] <= CHECK
