from fractions import Fraction

import numpy as np
import pytest

from src.resume_flow import Service, project, replay
from src.resume_law import BASE, Policy, Rule, choices, floors
from src.sentry_coin import D, certify
from src.sentry_flow import offers
from src.sentry_study import Path
from src.shield_law import DELTA


@pytest.mark.parametrize("rule", choices())
def test_rational_budget(rule):
    table = rule.table(3040)
    assert np.all(np.diff(table[:, 0]) >= 0)
    assert np.all(np.diff(table[:, 1]) <= 0)
    b = rule.base
    r = rule.charge
    prev = 100
    for s in range(1, 162):
        c = rule.certificate(19 * (s - 1))
        z = Fraction(c.multiplier, D)
        assert prev >= z
        prev = z
        p = Fraction(c.check, D)
        assert p * b**-r + (1 - p) * z <= 1
        assert (p - 1 / Fraction(D)) * b**-r + (1 - p + 1 / Fraction(D)) * z > 1
        if not rule.constant:
            assert (z - Fraction(1, D)) ** s * DELTA < b**s <= z**s * DELTA
        assert c.limit < 0 or z**s * DELTA >= b ** (r * c.limit)
        assert z**s * DELTA < b ** (r * (c.limit + 1))


def law(rule, n, j=2):
    return Policy(rule, certify(j, 2 if j > 1 else 1, n // 100, delta=DELTA))


def brute(picks, flags, policy):
    n = len(flags)
    h = np.cumsum(flags)
    k = picks.shape[1]
    result = np.zeros((n, 3))
    stats = dict(risk=0.0, exhaust=0.0, reopened=0.0, paused=0.0, paused_after_error=0.0)

    def step(i, a, g, c, wrong, miss, ever, probability):
        if not probability:
            return
        if i == n:
            stats["risk"] += probability * (ever or wrong > n // 100)
            stats["exhaust"] += probability * (a == k)
            return
        late = int(flags[i])
        rate = policy.group.certificate(c)
        if a == k or g > rate.limit or picks[i, a] == 2:
            result[i, 2] += probability
            if a < k and g > rate.limit:
                stats["paused"] += probability
                if g <= policy.group.certificate(c + late).limit:
                    stats["reopened"] += probability
            step(i + 1, a, g, c + late, wrong, miss, ever, probability)
            return
        u = policy.overall.rates[a]
        t = rate.check
        y = int(picks[i, a])
        edges = sorted({0, D, t, u})
        for lo, hg in zip(edges[:-1], edges[1:], strict=True):
            part = probability * (hg - lo) / D
            if lo < max(t, u):
                result[i, 2] += part
                aa, gg = a + y * (lo < u), g + y * late * (lo < t)
                if aa < k and gg > policy.group.certificate(c + late).limit:
                    stats["paused_after_error"] += part
                step(i + 1, aa, gg, c + late, wrong, miss, ever, part)
            else:
                result[i, y] += part
                m = miss + y * late
                step(i + 1, a, g, c, wrong + y, m, ever or 20 * m > h[i], part)

    step(0, 0, 0, 0, 0, 0, False, 1.0)
    return result, stats


@pytest.mark.parametrize("rule", choices())
@pytest.mark.parametrize("seed", range(20))
def test_enum(rule, seed):
    rng = np.random.default_rng(seed)
    n = (8, 28, 66, 103, 145)[seed % 5]
    flags = np.ones(n, bool)
    ids = np.sort(rng.choice(n, 6, replace=False))
    flags[ids] = rng.random(6) < 0.7
    p = law(rule, n)
    picks = np.full((n, 2), 2)
    picks[ids] = rng.integers(0, 2, (6, 2))
    ans, stats = brute(picks, flags, p)
    calc = project(picks, np.tile([False, True], (n, 1)), flags, p)
    np.testing.assert_allclose(ans, calc.weights, atol=1e-12)
    assert stats.pop("risk") <= 0.05 + 1e-12
    for k, v in stats.items():
        assert calc.expected[k] == pytest.approx(v, abs=1e-12)


@pytest.mark.parametrize("seed", range(13))
def test_paths(seed):
    rng = np.random.default_rng(seed)
    n = 413
    x = Path(rng.random((n, 4)), rng.integers(0, 5, (n, 5)), np.tile(np.arange(5), (n, 1)))
    cuts = rng.random((n, 4))
    flags = rng.random(n) < 0.7
    proposals = offers(x.score, cuts)[:, :4]
    for g in choices():
        p = law(g, n, 4)
        ids, info = replay(x, cuts, flags, p, seed)
        result = project(proposals, x.bad, flags, p)
        assert np.all(result.weights[np.arange(n), ids] > 0)
        assert info["offers"] - info["audits"] == (ids < 4).sum()


def test_pause_can_end():
    def no(*args):
        raise AssertionError

    s = Service(law(Rule(), 102), 102)
    assert s.run(lambda a: 2, lambda: (3, True), lambda _: 0) == 3
    assert (s.completed, s.group) == (1, 1)
    for _ in range(18):
        assert s.run(no, lambda: (2, True), no) == 2
    assert s.reopened == 1
    assert s.run(lambda a: 3, no, lambda n: n - 1) == 3
    assert s.paused == 18 and s.overall == 1


@pytest.mark.parametrize("seed", range(20))
def test_floors(seed):
    rng = np.random.default_rng(seed)
    n = 120
    x = Path(rng.integers(0, 10, (n, 4)), rng.integers(0, 2, (n, 5)), np.tile(np.arange(5), (n, 1)))
    g = rng.random(n) < 0.8
    for f in floors([x], [g]):
        candidates = []
        for cut in [np.inf, *np.unique(x.score)]:
            j = offers(x.score, np.full((n, 1), cut))[:, 0]
            m = int((g & (x.decisions[np.arange(n), j] != x.decisions[:, -1])).sum())
            if m <= f["allowed"]:
                candidates.append(((4 - j).sum(), -m, cut))
        assert max(candidates) == (f["saved"], -f["errors"], f["first"])


def test_errors():
    for tup in [(1, 2), (BASE, 3), (Fraction(1, 2), 2)]:
        with pytest.raises(ValueError):
            Rule(*tup)
    with pytest.raises(ValueError):
        Rule(BASE, 1, True)
    with pytest.raises(ValueError):
        Service(law(Rule(), 10), 100)
    for invalid in [-1, 0.0, D]:
        s = Service(law(Rule(), 10), 10)
        with pytest.raises(ValueError):
            s.run(lambda a: 1, lambda: (2, False), lambda n, v=invalid: v)
    with pytest.raises(ValueError):
        floors([], [])
