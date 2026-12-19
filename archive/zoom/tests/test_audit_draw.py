from fractions import Fraction
from itertools import combinations

import numpy as np
import pytest

from src.audit_draw import residual, simulate
from src.audit_order import deadlines, overlaps, schedule
from src.finite_audit import plan


@pytest.mark.parametrize("seed", range(96))
def test_direct_assignments(seed):
    g = np.random.default_rng(seed)
    n, m = 4, 3
    k = 1 + int(seed % 2)
    same = bool((seed // 2) % 2)
    values = g.integers(-3, 4, (n, m))
    slopes = g.integers(-2, 3, (n, m))
    path = overlaps(values, slopes)
    step = schedule(g.integers(-3, 4, (n, m)), g.integers(0, m, n), k, same)
    req = deadlines(path, step, k)
    cost = g.integers(5, 72, (n, m))
    limit = seed // 4 % 4
    for how in ["question", "exact", "conservative"]:
        pairs = how != "question"
        last = getattr(req, how)
        if pairs:
            last = last[step > 0]
        rule = plan(len(last), limit, 0, Fraction(1, 2))

        def actual(ids, rule=rule, pairs=pairs, last=last):
            mask = np.zeros(rule.n, bool)
            mask[list(ids)] = True
            paid = np.zeros_like(step, dtype=bool)
            if pairs:
                paid[step > 0] = mask
            else:
                paid[mask] = True
            cut = last[mask].max()
            paid |= step <= cut
            missed = np.any(req.target & ~paid, axis=1)
            return missed, (cut, paid.sum(), cost[paid].sum(), missed.sum())

        errors = np.array([actual(ids)[0] for ids in combinations(range(rule.n), rule.audit)])
        missing, prob = residual(last, req.question, rule)
        np.testing.assert_allclose(missing, errors.mean(0), atol=1e-14)
        np.testing.assert_allclose(prob, (errors.sum(1) > limit).mean(), atol=1e-14)
        d = simulate(last, req.question, step, cost, rule, seed, 18, pairs)
        h = np.random.default_rng(seed)
        v = np.asarray([actual(h.choice(rule.n, rule.audit, replace=False))[1] for _ in range(18)])
        np.testing.assert_array_equal(
            v, np.column_stack([d[k] for k in ("cuts", "reads", "price", "omit")])
        )
