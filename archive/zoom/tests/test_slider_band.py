from fractions import Fraction
from itertools import combinations
from math import comb

import numpy as np
import pytest

from src.finite_audit import tail
from src.slider_band import Band, _tails, first_hit, forward_check, menu


@pytest.mark.parametrize("seed", range(270))
def test_exact_on_all_assignments(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 13))
    s = int(g.integers(1, n + 1))
    limits = tuple(sorted(g.integers(0, n - s, size=s).tolist())) if n > s else ()
    band = Band(n, s, limits)
    # Positive groups are sets of identical last deadlines. Zero never fails.
    z = g.integers(0, max(2, n // 2), size=n)
    if seed % 5 == 0:
        z = np.arange(1, n + 1)
    if seed % 11 == 0:
        z[:] = 0
    z = np.sort(z)[::-1]
    groups = list(reversed(np.unique(z[z > 0], return_counts=True)[1].tolist()))
    bad = 0
    for audit in combinations(range(n), s):
        flags = np.zeros(n, bool)
        flags[list(audit)] = True
        failures = np.cumsum(flags)
        at = np.cumsum(groups).astype(int)
        bad += int(any(j - failures[j - 1] > band.upper(int(failures[j - 1])) for j in at))
    assert band.risk(groups, verify=True) == Fraction(bad, comb(n, s))
    assert band.risk(groups) <= band.risk(verify=True)
    for cap in range(n + 1):
        possible = [-1] + [e for e in range(s + 1) if band.upper(e) <= cap]
        assert band.exceptions(cap) == max(possible)


@pytest.mark.parametrize("seed", range(146))
def test_balancing(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(2, 132))
    lo = int(g.integers(n))
    hi = int(g.integers(lo, n))
    alpha = Fraction(int(g.integers(1, 10)), 20)
    bands = menu(n, lo=lo, hi=hi, alpha=alpha)
    exact = bands["exact"]
    s = exact.audit
    if n - s > lo:
        rows = _tails(n, s, lo, min(hi, n - s - 1), alpha)
        for d, row in enumerate(rows):
            for r, count in enumerate(row, start=lo):
                assert -count == tail(n, s, r + d + 1, d) * comb(n, s)
    for name, band in bands.items():
        prob = band.risk(verify=True)
        if name != "isolated":
            assert prob <= alpha
        for r in range(lo, hi + 1):
            d = band.exceptions(r)
            if r < n - s and d >= 0:
                assert tail(n, s, r + d + 1, d) <= alpha
            if name in ("balanced", "allocated", "strict"):
                assert exact.exceptions(r) >= d >= 0
            if name == "isolated":
                assert d >= exact.exceptions(r)
    if n - s > lo:
        for i in range(1, min(len(exact.limits) + 1, s)):
            values = list(exact.limits)
            if i == len(values):
                values.append(min(hi + 1, n - s))
            if values[i] > values[i - 1]:
                values[i] -= 1
                assert Band(n, s, tuple(values)).risk() > alpha


def test_counterexample():
    b = menu(646)
    assert b["exact"].audit == 264
    assert b["isolated"].risk() > Fraction(14, 100)
    assert b["exact"].risk(verify=True) <= Fraction(1, 20)
    # Two positive singleton groups on three questions, survey one and allow one miss.
    assert Band(3, 1, (1,)).risk([1, 1]) == Fraction(1, 3)


def test_disallowed():
    for args in [(3, 0, (1,)), (3, 1, (2,)), (4, 2, (1, 0)), (4, 2, (0, 0, 1))]:
        with pytest.raises(ValueError):
            Band(*args)
    for f in (forward_check, first_hit):
        with pytest.raises(ValueError):
            f(9, 3, (5, 2))
    b = Band(9, 3, (1, 2))
    for f, x in [(b.corners, [7, 9]), (b.upper, -1), (b.exceptions, 10)]:
        with pytest.raises(ValueError):
            f(x)
    for kwargs in (dict(n=0), dict(n=99, s=1), dict(n=9, lo=8), dict(n=31, alpha=1)):
        with pytest.raises(ValueError):
            menu(**kwargs)
