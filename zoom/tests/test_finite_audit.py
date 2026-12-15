"""Enumerate every possible audit of small populations with and without ties."""

from fractions import Fraction
from itertools import combinations
from math import comb

import numpy as np
import pytest

from src.finite_audit import cover, cumulative, plan, position, prefix, tail


@pytest.mark.parametrize("seed", range(196))
def test_exhaustion(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 12))
    count = int(rng.integers(1, 5))
    ranks = rng.permutation(n * count).reshape(n, count) + 1
    who = np.broadcast_to(np.arange(n)[:, None], ranks.shape)
    for r in sorted(set([0, n // 3, n - 1])):
        for d in sorted(set([0, n // 4, n // 2])):
            p = plan(n, r, d, Fraction(1, 4))
            if r + d < n:
                assert tail(n, p.audit - 1, r + d + 1, d) > Fraction(1, 4)
            assert p.bound <= Fraction(1, 4)
            for last in [ranks[:, 0], rng.integers(0, n + 1, n), np.zeros(n, int)]:
                estimate = cover(last, ranks, who, p)
                spent = np.zeros_like(ranks, float)
                misses = np.zeros(n)
                violations = 0
                for pick in combinations(range(n), p.audit):
                    active = np.zeros(n, bool)
                    active[list(pick)] = True
                    cutoff = prefix(last[active], d)
                    assert (last[active] > cutoff).sum() <= d
                    assert cutoff == 0 or (last[active] >= cutoff).sum() > d
                    spent += (ranks <= cutoff) | active[:, None]
                    missed = (last > cutoff) & ~active
                    misses += missed
                    violations += int(missed.sum() > r)
                denom = comb(n, p.audit)
                assert Fraction(violations, denom) <= p.bound
                np.testing.assert_allclose(spent / denom, estimate.paid, atol=2e-14)
                np.testing.assert_allclose(misses / denom, estimate.missing, atol=2e-14)
                assert abs(estimate.failure - violations / denom) < 1e-14
                if len(np.unique(last)) == n and min(last) > 0:
                    assert Fraction(violations, denom) == p.bound


@pytest.mark.parametrize("n", range(1, 22))
def test_position(n):
    for s in range(1, n + 1):
        for d in range(s):
            exact = np.zeros(n + 1)
            for h in range(d + 1, n - s + d + 2):
                exact[h] = comb(h - 1, d) * comb(n - h, s - d - 1) / comb(n, s)
            np.testing.assert_allclose(exact, position(n, s, d), atol=1e-14)
            c = cumulative(n, s, d)
            assert abs(c[-1] - 1) < 1e-14
            assert abs(c[n // 2] + float(tail(n, s, n // 2, d)) - 1) < 1e-14


@pytest.mark.parametrize("n", [1, 2, 100, 672, 1024, 10000, 10570, 65536])
def test_contract(n):
    for d in (0, 1, 2, 4, 8):
        if d >= n:
            continue
        for r in sorted(set([0, n // 100, n // 50, n // 20])):
            p = plan(n, r, d)
            assert p.bound <= Fraction(1, 20)
            assert n - p.audit >= 0
            if r + d < n:
                assert tail(n, p.audit - 1, r + d + 1, d) > Fraction(1, 20)
                out = position(n, p.audit, d)
                assert abs(out[r + d + 2 :].sum() - float(p.bound)) < 1e-10


def test_invalid():
    for args in [(0, 0), (1, -1), (8, 8), (2, 0, 2), (4, 1, -1), (8, 2, 0, 0)]:
        with pytest.raises(ValueError):
            plan(*args)
    for v in [[], [1, -1], [2, 1.3]]:
        with pytest.raises(ValueError):
            prefix(v)
    with pytest.raises(ValueError):
        cover([1, 1], [1, 1], [0, 2], plan(2, 0))
