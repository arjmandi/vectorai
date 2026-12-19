from itertools import product

import numpy as np
import pytest

from src.occlusion_decide import cost_model, optimize, projected_score, top, weighted


def exact(p, ptr, ok, costs, cap):
    # Independent randomization is allowed in the ratio of expectations. For a fixed
    # prediction vector, a fractional optimum has at most one fractionally bought row.
    group = np.repeat(np.arange(len(ok)), np.diff(ptr))
    best = 0.0
    upper = 0.0
    for reads in product([False, True], repeat=len(ok)):
        r = np.asarray(reads)
        used = costs[r].sum()
        if used > cap or (r & ~ok).any():
            continue
        xs = [r.astype("d")]
        for j in np.flatnonzero(ok & ~r):
            x = r.astype("d")
            x[j] = min((cap - used) / costs[j], 1)
            xs.append(x)
        for choice in product([False, True], repeat=len(p)):
            y = np.asarray(choice, bool)
            best = max(best, projected_score(p, y, r[group]))
            for x in xs:
                w = x[group]
                a = w * p + (1 - w) * y
                t = w * p + (1 - w) * y * p
                den = p.sum() + a.sum()
                upper = max(upper, 2 * t.sum() / den if den else 0.0)
    return best, upper


@pytest.mark.parametrize("seed", range(40))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    ptr = np.r_[0, np.cumsum(rng.integers(0, 3, 3))]
    ok = (np.diff(ptr) > 0) | (rng.random(3) > 0.5)
    costs = rng.integers(1, 10, len(ok))
    frac = rng.choice([0, 0.35, 0.50, 0.67, 1.0])
    p = rng.random(ptr[-1]) if seed % 2 else rng.choice([0, 0.5, 1], size=ptr[-1])
    plan = optimize(p, ptr, ok, frac)
    expected, _ = exact(p, ptr, ok, np.ones_like(costs), int(ok.sum() * frac))
    assert plan.value == pytest.approx(expected, abs=1e-11)
    assert plan.reads.sum() == int(ok.sum() * frac)
    assert not plan.reads[~ok].any()
    assert plan.residual < 1e-10
    q = weighted(p, ptr, ok, frac, costs)
    opt, bound = exact(p, ptr, ok, costs, frac * costs[ok].sum())
    assert q.value <= opt + 1e-11
    assert q.upper == pytest.approx(bound, abs=1e-11)
    assert q.upper + 1e-11 >= q.value
    assert q.spent <= q.capacity


def test_stable_and_invalid():
    mask = np.array([False, True, True])
    assert top(np.ones(3), mask, 1).tolist() == [False, True, False]
    with pytest.raises(ValueError):
        top(np.ones(3), mask, 3)
    with pytest.raises(ValueError):
        optimize([1.5], np.array([0, 0, 1, 1]), mask, 0.5)
    with pytest.raises(ValueError):
        optimize([0.3], np.array([0, 1, 1, 1]), mask, 0.5)
    with pytest.raises(ValueError):
        optimize([0.3], np.array([0, 0, 1, 1]), mask, 0.5, "invalid")
    with pytest.raises(ValueError):
        weighted([0.3], np.array([0, 0, 1, 1]), mask, 0.5, np.zeros(3))
    with pytest.raises(ValueError):
        cost_model(0, 1)


def test_wrong_proxy():
    # A likely flip need not be uncertain. Buy the ambiguous intervention.
    ptr = np.arange(3)
    valid = np.ones(2, bool)
    p = [0.98, 0.49]
    assert optimize(p, ptr, valid, 0.5).reads.tolist() == [False, True]
    assert optimize(p, ptr, valid, 0.5, "copy").reads.tolist() == [True, False]
    assert optimize(p, ptr, valid, 0.5, "error").reads.tolist() == [False, True]
    assert cost_model(100, 1, 12) > cost_model(100, 1, 6) > cost_model(100, 1, 0)
