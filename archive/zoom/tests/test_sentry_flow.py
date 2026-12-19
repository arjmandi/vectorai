from itertools import product

import numpy as np
import pytest

from src.sentry_coin import OPTIONS, certify
from src.sentry_flow import expected, offers, replay, tail
from src.sentry_value import Plan


def sample(seed):
    rng = np.random.default_rng(seed)
    n = 8
    law = certify(3, 2, 2)
    d = 4
    x = rng.random((n, d))
    a = rng.integers(0, 4, (n, d + 1))
    cuts = rng.random((n, law.stages))
    return x, a, Plan(law, cuts, 0.0, 0.0)


@pytest.mark.parametrize("seed", range(19))
def test_exact_law(seed):
    x, a, plan = sample(seed)
    n, d = x.shape
    p = plan.law.probs
    out = expected(x, a[:, :-1] != a[:, [-1]], plan)
    probability = np.zeros_like(out.released)
    overflow = 0.0
    end = np.zeros(len(p) + 1)
    for check in product((False, True), repeat=n):
        stage = miss = 0
        weight = 1.0
        chosen = []
        for i, k in enumerate(check):
            j = next((b for b in range(d) if stage < len(p) and x[i, b] >= plan.cuts[i, stage]), d)
            rate = 0.0 if j == d else p[stage]
            weight *= rate if k else 1 - rate
            if a[i, j] != a[i, d]:
                stage += int(k)
                miss += int(not k)
            chosen.append(d if k else j)
        probability[np.arange(n), chosen] += weight
        end[stage] += weight
        overflow += weight * int(miss > plan.law.allow)
    np.testing.assert_allclose(out.released, probability, atol=1e-14)
    np.testing.assert_allclose(out.end, end, atol=1e-14)
    assert overflow == pytest.approx(out.failure, abs=1e-14)


@pytest.mark.parametrize("j,b", OPTIONS)
@pytest.mark.parametrize("m", [0, 1, 2, 7, 30])
def test_sharp_all_wrong(j, b, m):
    r = certify(j, b, m)
    n = m + j
    z = np.ones((n, j), bool)
    assert tail(z, np.asarray(r.probs), m) == pytest.approx(float(r.failure), abs=1e-12)
    z[:] = False
    assert tail(z, np.asarray(r.probs), m) == 0.0


@pytest.mark.parametrize("seed", range(81))
def test_replay(seed):
    s, a, plan = sample(seed)
    law = plan.law
    draws = np.random.default_rng(seed + 5).integers(law.denominator, size=len(s))
    out = replay(s, a, plan, seed + 5)
    raw = offers(s, plan.cuts)
    k = 0
    audits = 0
    end = s.shape[1]
    for i, r in enumerate(draws):
        j = raw[i, k]
        assert out.offered[i] == j
        if j < end and r < law.rates[k]:
            audits += 1
            if a[i, j] != a[i, -1]:
                k += 1
            j = end
        assert out.completed[i] == j
    assert k == out.catches and audits == out.audits


def test_reject():
    x, a, p = sample(1)
    with pytest.raises(ValueError):
        expected(x, a, p)
    with pytest.raises(ValueError):
        replay(x, a[:, :-1], p, 1)
    with pytest.raises(ValueError):
        offers(x[:-1], p.cuts)
