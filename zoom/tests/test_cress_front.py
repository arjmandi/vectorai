import numpy as np
import pytest

from src.cress_front import EPS, aggregate, frontier, linear_oracle


def test_each_market_and_continuous_budget_against_enumeration():
    rng = np.random.default_rng(905)
    for it in range(9):
        x = rng.random((5, 42, 8)) * 100
        cost = rng.integers(1, 63, (len(x), x.shape[1]))
        mask = rng.random((42, 5)) < 0.5
        mask[:4, 4] = True
        if it % 3 == 0:
            x = x.round(-1)
            cost[:, :8] = 31
        if it % 4 == 0:
            mask[20:35, 0] = False
            mask[:2, 0] = False
            cost[:, :2] = 0
        budget = rng.integers(3, 60, len(x))
        marks = [0, 1, 2, 3]
        y, ids, v, z, cheaper = frontier(x, cost, mask, marks, budget)
        fixed, cap, direct, nested, real = mask.T
        for r, (a, c) in enumerate(zip(x, cost, strict=True)):
            for idx in range(3):
                paid = c <= c[idx]
                tests = (
                    paid & fixed,
                    None,
                    paid & (fixed | cap),
                    paid & direct,
                    paid & nested & direct,
                    (c <= budget[r]) & direct,
                    direct,
                    real,
                )
                for k, eligible in enumerate(tests):
                    got = y[r, idx, k]
                    who = ids[r, idx, k]
                    if k == 1:
                        expect = linear_oracle(a, c, fixed & real, c[idx])
                        np.testing.assert_allclose(got, expect, atol=2.0e-12)
                        if (who >= 0).all():
                            right = v[r, idx]
                            alpha = z[r, idx]
                            j = np.arange(8)
                            both = (1 - alpha) * c[who] + alpha * c[right]
                            assert (both <= c[idx] + 1.0e-10).all()
                            np.testing.assert_allclose(
                                got, (1 - alpha) * a[who, j] + alpha * a[right, j]
                            )
                    else:
                        ok = eligible & real
                        if ok.any():
                            np.testing.assert_allclose(got, a[ok].max(0))
                            assert ok[who].all()
                        else:
                            assert np.isnan(got).all()
            for h in range(4):
                for eps in (0, 1):
                    eligible = real & (a[:, :6] >= a[h, :6] - EPS - eps).all(1)
                    for k, available in enumerate((fixed, direct, fixed | direct)):
                        ok = np.flatnonzero(eligible & available)
                        best = ok[c[ok].argmin()] if len(ok) else -1
                        assert cheaper[r, h, eps, k] == best


def test_guard_and_aggregation():
    v = np.full((2, 7, 3, 2), 1.0)
    v[0, 0, :, 0] = [0.0, 0.5, 1.0]
    s = aggregate(np.array([[1.0, 2.0]]), np.array([2, 4]), v)
    np.testing.assert_allclose(s[0, 0], [20, 30, 25, 30, 30, 30, 25, 30])
    with pytest.raises(ValueError):
        frontier(s, np.ones((1, 7)), np.ones((7, 5)), [0, 1, 2, 7], np.array([6]))
    with pytest.raises(ValueError):
        frontier(s, np.ones((2, 7)), np.ones((7, 5)), [0, 1, 2, 4], np.array([6]))
    with pytest.raises(ValueError):
        frontier(s * np.nan, np.ones((1, 7)), np.ones((7, 5)), [0, 1, 2, 4], np.array([6]))
