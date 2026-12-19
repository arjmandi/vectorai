from types import SimpleNamespace

import numpy as np
import pytest

from experiments.recovery_times import Panel, amounts, check_answers, sample, trace


def fixture(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(6, 40)
    v = rng.random((n, 4, 8))
    # Retain exactly one group for late, omit hard altogether.
    v[1:, :, 2] = np.nan
    v[:, :, 3] = np.nan
    clock = 0.1 + rng.random((8, 4))
    return Panel("task", list("abcd"), np.arange(4), clock, v, np.arange(n) % 5, [], None)


@pytest.mark.parametrize("seed", range(31))
def test_pooled(seed):
    p, q = fixture(seed), fixture(seed + 1)
    rates, times, counts = sample([p, q], trials=64)
    all_questions = np.concatenate([p.values, q.values])
    assert rates.shape == (65, 4, 8)
    np.testing.assert_allclose(rates[0, :, :3], np.nanmean(all_questions[:, :, :3], 0))
    assert np.isnan(rates[:, :, 3]).all()
    np.testing.assert_allclose(times[0], p.fixed + q.fixed + p.clock.sum(0) + q.clock.sum(0))
    np.testing.assert_array_equal(counts, np.isfinite(all_questions[:, 0]).sum(0))
    assert np.all(times >= p.fixed + q.fixed)
    x, y = sample([p, q], trials=64)[:2]
    np.testing.assert_array_equal(rates, x)
    np.testing.assert_array_equal(times, y)


def test_paired():
    p = fixture(6)
    p.values[:, 1] = p.values[:, 0]
    p.clock[:, 1] = p.clock[:, 0]
    w, t, _ = sample([p], 1000)
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    np.testing.assert_allclose(t[:, 0] + 1, t[:, 1])
    p.values[0, 0, 1] = np.nan
    with pytest.raises(ValueError):
        amounts(p.values, p.cluster)


def test_check():
    data = SimpleNamespace(labels=np.array([1, 0, 10]), docs=["two words", "abc"], refs=[["abc"]])
    a = np.array([[0, 1, 0, 3, 1, 1, 1, 1, 1, 25, 1, 0, 0]], float)
    check_answers(a, data, np.array([0]), {})
    for j in (0, 1, 2, 3, 4, 5, 6, 7):
        wrong = a.copy()
        wrong[0, j] += 1
        with pytest.raises(ValueError):
            check_answers(wrong, data, np.array([0]), {})
    data.docs = [""] * 11
    t = np.zeros((3, 2, 8), int)
    t[:, 0] = np.array([3, 5, 6, 0, 1, 4, 2, 8])
    t[:, 1] = np.array([4, 1, 2, 6, 3, 7, 5, 0])
    ltr, hard = trace("demo", data, np.arange(3), t)
    np.testing.assert_array_equal(ltr, [True, True, False])
    np.testing.assert_array_equal(hard, [False, True, False])
    t[0, 1, 0] = t[0, 1, 1]
    with pytest.raises(ValueError):
        trace("demo", data, np.arange(3), t)
