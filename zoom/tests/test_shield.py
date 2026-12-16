from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
from math import factorial

import numpy as np
import pytest

from src.sentry_coin import D, certify
from src.sentry_flow import expected, offers
from src.sentry_study import Path
from src.sentry_value import Plan
from src.shield_flow import Service, project, replay
from src.shield_law import DELTA, GRID, LEVELS, OFF, Guard, allowance, choices, clock, rate


@pytest.mark.parametrize("j", LEVELS)
def test_rational_exponential(j):
    k, prob, upper = clock(j)
    with localcontext() as ctx:
        ctx.prec = 120
        t = Decimal(k) / GRID
        total = sum(t**i / factorial(i) for i in range(j))
        assert Fraction(total / t.exp() - Decimal("1e-107")) <= prob <= DELTA
        assert Fraction(t.exp() - Decimal("1e-107")) < upper
        for m in (0, 1, 2, 3, 7, 9, 10, 31, 61, 169, 601):
            r = rate(j, m)
            limit = Decimal(1) - (-t / (m + 1)).exp()
            assert Decimal(r - 1) / D < limit <= Decimal(r) / D
            assert (D - r) ** (m + 1) * upper <= D ** (m + 1)


@pytest.mark.parametrize("percent", [1, 2, 5, 10])
def test_allowance(percent):
    for c, u in product(range(250), range(40)):
        assert (u > allowance(c, percent)) == (100 * u > percent * (c + u))


def enumerate_stream(mark, proposals, law):
    n = len(mark)
    k, j = law.k, law.overall.stages
    full = 2
    ans = np.zeros((n, 3))
    breach = 0.0
    final = {}

    def step(i, a, g, c, total, hard, ever, mass):
        nonlocal breach
        if not mass:
            return
        if i == n:
            if ever or total > law.overall.allow:
                breach += mass
            final[a, g, c] = final.get((a, g, c), 0.0) + mass
            return
        t = law.member_rate(c)
        y = int(mark[i])
        if g == k or a == j or t == OFF or proposals[i, a] == full:
            ans[i, full] += mass
            step(i + 1, a, g, c + y, total, hard, ever, mass)
            return
        u = law.overall.rates[a]
        edges = sorted({0, D, t, u})
        for lft, rgt in zip(edges[:-1], edges[1:], strict=True):
            part = mass * (rgt - lft) / D
            wrong = int(proposals[i, a])
            if lft < max(t, u):
                ans[i, full] += part
                step(
                    i + 1,
                    a + wrong * (lft < u),
                    g + y * wrong * (lft < t),
                    c + y,
                    total,
                    hard,
                    ever,
                    part,
                )
            else:
                ans[i, wrong] += part
                miss = hard + y * wrong
                fail = 100 * miss > law.percent * sum(mark[: i + 1])
                step(i + 1, a, g, c, total + wrong, miss, ever or fail, part)

    step(0, 0, 0, 0, 0, 0, False, 1.0)
    return ans, breach, final


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize(
    "rule", ["immediate", "warm", "fixed", "gate", "known", "original", "tight"]
)
def test_enumerated_sequence(seed, rule):
    rng = np.random.default_rng(seed)
    n = 8
    law = certify(2, 2, 0)
    late = rng.random(n) < 0.65
    a = next(x for x in choices(law, int(late.sum())) if x.rule == rule)
    prop = rng.integers(0, 3, size=(n, 2))
    ans, risk, end = enumerate_stream(late, prop, a)
    bad = np.tile(np.array([False, True]), (n, 1))
    exp = project(prop, bad, late, a)
    np.testing.assert_allclose(ans, exp.weights, atol=1e-12)
    total = sum(p for (b, g, c), p in end.items() if b == law.stages or g == a.k)
    assert total == pytest.approx(exp.expected["exhaust"], abs=1e-13)
    assert risk <= 0.05 + 1e-10


@pytest.mark.parametrize("seed", range(21))
def test_rollout(seed):
    rng = np.random.default_rng(seed)
    n = 471
    law = certify(4, 2, n // 100)
    score = rng.random((n, 4))
    votes = rng.integers(0, 4, (n, 5))
    late = rng.random(n) < 0.7
    path = Path(score, votes, np.tile(np.arange(5), (n, 1)))
    cuts = rng.random((n, 4))
    picked = offers(score, cuts)[:, :4]
    for g in choices(law, int(late.sum())):
        dist = project(picked, path.bad, late, g)
        ids, actual = replay(path, cuts, late, g, seed)
        assert np.all(dist.weights[np.arange(n), ids] > 0)
        if g.rule == "original":
            z = expected(score, path.bad, Plan(law, cuts, 0.0, 0.0))
            np.testing.assert_allclose(z.released, dist.weights, atol=1e-13)
        assert (ids < 4).sum() == actual["offers"] - actual["audits"]


def test_visible_inputs():
    def no(*args):
        raise AssertionError

    s = Service(Guard(certify(2, 2, 1, delta=DELTA), "warm"), 100)
    for _ in range(19):
        assert s.run(no, lambda: (2, True), no) == 2
    assert s.run(lambda a: 3, no, lambda n: n - 1) == 3
    assert s.verified == 19 and s.overall == s.group == 0
    assert s.run(lambda a: 3, lambda: (2, True), lambda _: 0) == 2
    assert s.verified == 20 and s.overall == s.group == 1


@pytest.mark.parametrize("j", LEVELS)
def test_warm_and_exact_rate(j):
    guard = Guard(certify(2, 2, 1, delta=DELTA), "warm", 5, j)
    assert guard.member_rate(18) == OFF and guard.member_rate(19) <= D
    assert np.all(np.diff(guard.table(300)) <= 0)


def test_wrong_settings():
    with pytest.raises(ValueError):
        Guard(certify(1, 1, 5), "known")
    with pytest.raises(ValueError):
        Guard(certify(1, 1, 5), "warm", known_count=8)
    with pytest.raises(ArithmeticError):
        Guard(certify(1, 1, 5), "warm")
    with pytest.raises(ValueError):
        rate(3, 10)
