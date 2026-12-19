from itertools import combinations

import numpy as np
import pytest

from src.finish_estimates import Titles, interval, mix, within


@pytest.mark.parametrize("seed", range(121))
def test_title_weighted_auroc_and_means(seed):
    g = np.random.default_rng(seed)
    n = 20
    groups = g.integers(1, 7, n)
    x = g.normal(size=(n, 3))
    events = g.random(n) > 0.6
    scores = g.integers(0, 7, n)
    plan = Titles(groups, 17, seed)
    assert np.array_equal(plan.mass[0:1], [n])
    assert np.all(plan.draws.sum(1) == len(set(groups)))
    actual = plan.auc(scores, events)
    means = plan.means(x)
    for i, counts in enumerate(plan.draws):
        ids = np.repeat(np.arange(n), counts[plan.group])
        np.testing.assert_allclose(means[i], x[ids].mean(0), atol=1e-14)
        z = scores[ids][events[ids]]
        r = scores[ids][~events[ids]]
        if not len(z) or not len(r):
            assert np.isnan(actual[i])
        else:
            d = z[:, None] - r[None]
            assert actual[i] == pytest.approx((d > 0).mean() + 0.5 * (d == 0).mean())


@pytest.mark.parametrize("seed", range(81))
def test_lottery_reselects_winners_with_a_hard_mean_cap(seed):
    g = np.random.default_rng(seed)
    x = g.integers(1, 8, (12, 6))
    v = g.integers(0, 10, x.shape)
    caps = g.integers(0, 10, len(x))
    actual, (a, b, f) = mix(x, v, caps)
    for i, cap in enumerate(caps):
        candidates = [u for j, u in enumerate(v[i]) if x[i, j] <= cap]
        if not candidates:
            assert np.isnan(actual[i])
            if not i:
                assert a == b == -1 and np.isnan(f)
            continue
        for first, second in combinations(range(x.shape[1]), 2):
            lo, hi = sorted([first, second], key=x[i].__getitem__)
            l0, l1 = x[i, lo], x[i, hi]
            if l0 < cap < l1:
                r = (cap - l0) / (l1 - l0)
                candidates.append(v[i, lo] * (1 - r) + v[i, hi] * r)
        assert actual[i] == pytest.approx(max(candidates))
        if not i:
            assert (1 - f) * x[i, a] + f * x[i, b] <= cap + 1e-10
            assert (1 - f) * v[i, a] + f * v[i, b] == pytest.approx(actual[i])


def test_guard_against_reporting_a_lottery_when_some_draws_are_infeasible():
    q = interval([0, 2, 3, 4, np.nan, 6, 7], 12)
    assert q["draws"] == 6 and q["feasible"] == 5
    assert np.isnan(q["adjusted_low"]) and np.isnan(q["high"])
    v = interval(np.arange(1001.0), 12)
    assert v["estimate"] == 0 and v["low"] > v["adjusted_low"]
    assert v["high"] < v["adjusted_high"]
    with pytest.raises(ValueError):
        Titles([])
    with pytest.raises(ValueError):
        Titles([1, 1]).auc([1, 2], [0, 1])


def test_multiple_quality_requirements_have_to_hold_together():
    x = [[0.38, 0.30], [0.20, 0.50], [0.31, 0.32], [0.30, 0.34]]
    assert within(x, [3, 1, 7, 5], [0.30, 0.31]) == 3
    assert within(x, [3, 1, 7, 5], [0.38, 0.31]) is None
    with pytest.raises(ValueError):
        within(x, [1, 2, 3, 4], [0.01])
