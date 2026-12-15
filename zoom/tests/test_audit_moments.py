from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from src.audit_moments import moments
from src.audit_order import deadlines, overlaps, schedule
from src.finite_audit import plan


@pytest.mark.parametrize("seed", range(200))
def test_moments(seed):
    g = np.random.default_rng(seed)
    n, m = 4, 3
    k = 1 + int(seed % 2)
    same = bool((seed // 2) % 2)
    values = g.integers(-2, 3, (n, m))
    slopes = g.integers(-3, 4, (n, m))
    path = overlaps(values, slopes)
    step = schedule(g.integers(-3, 4, (n, m)), g.integers(0, m, n), k, same)
    req = deadlines(path, step, k)
    cost = g.integers(1, 385, (n, m))
    limit = seed // 4 % 4
    for how in ["question", "exact", "conservative"]:
        pairs = how != "question"
        last = getattr(req, how)
        if pairs:
            last = last[step > 0]
        rule = plan(len(last), limit, 0, Fraction(seed % 8 + 1, 9))
        x = moments(last, req.question, step, cost, rule, pairs)
        price = []
        omit = []
        for ids in combinations(range(rule.n), rule.audit):
            mask = np.zeros(rule.n, bool)
            mask[list(ids)] = True
            paid = np.zeros_like(step, dtype=bool)
            if pairs:
                paid[step > 0] = mask
            else:
                paid[mask] = True
            paid |= step <= last[mask].max()
            omit.append(np.any(req.target & ~paid, axis=1).sum())
            price.append(cost[paid].sum())
        np.testing.assert_allclose(
            [x.mean, x.sd, x.risk_mean, x.risk_sd],
            [np.mean(price), np.std(price), np.mean(omit), np.std(omit)],
            rtol=1e-9,
            atol=2e-7,
        )
