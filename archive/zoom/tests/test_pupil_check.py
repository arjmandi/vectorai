from itertools import product

import numpy as np
import pytest

from src.enumeration import Request
from src.membership import prices
from src.pupil_check import assessment, binary, radius, reverse


@pytest.mark.parametrize("p", (0.05, 0.4, 0.7, 0.95, 1.0))
def test_best_rival(p):
    rows = np.linspace(0, p, 110)[:-1]
    result = np.array([reverse(p, r) for r in rows])
    assert np.all(np.diff(result) <= 0.0)
    for r, v in zip(rows, result, strict=True):
        w = max(0, p + r - 1.0)
        u = p - w
        t = max(0, r - w)
        h = np.array([u, t, w, max(0, 1 - p - r + w)])
        y = h.copy()
        y[:2] = h[:2].mean()
        pos = h > 0
        assert np.isclose(v, h[pos] @ np.log(h[pos] / y[pos]))
        assert v >= 0.5 * (p - r) ** 2 - 1.0e-10
        assert v + 1e-10 >= min(binary(r, (r + p) / 2), binary(p, (r + p) / 2))


@pytest.mark.parametrize("seed", range(19))
def test_probability_guarantee(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 5
    support = np.array(list(product([0, 1], repeat=n))[1:])
    x = rng.random(len(support))
    x /= x.sum()
    p = x @ support
    for noise in (0.002, 0.02, 0.1, 0.5, 2.0):
        y = x * np.exp(noise * rng.normal(size=len(x)))
        y /= y.sum()
        d = x @ np.log(x / y)
        v = y @ support
        for t in (0.2, 0.5, 0.75, 0.9):
            accepted = radius(p, t, 0.0)
            if (accepted > d + 1.0e-10).any():
                assert set(prices(p, 0.0).choose(t)) == set(prices(v, 0.0).choose(t))
            assert accepted[0] <= accepted[1] + 1.0e-10
            assert accepted[1] <= accepted[2] + 1.0e-10


def test_challenger_or_tie():
    assert not radius(np.array([0.21, 0.21]), 0.35, 0.2).any()
    assert not radius(np.array([0.19]), 0.35, 0.2).any()
    assert not radius(np.array([0.64, 0.35]), 0.35, 0.2).any()
    with pytest.raises(ValueError):
        radius(np.zeros(0), 0.35, 0.2)
    with pytest.raises(ValueError):
        reverse(0.5, 0.6)


@pytest.mark.parametrize("n", (1, 2, 3, 7, 9, 16))
def test_legal_names(n):
    q = Request(("who",), tuple(("the", "old", "boy", "and", "boy")[i % 5] for i in range(n)))
    rng = np.random.default_rng(1284 + n)
    x = rng.normal(size=(n, 2))
    h = rng.normal(size=4)
    for noise in (0.0, 0.001, 0.2, 1.0, 10.0):
        s, v = assessment(q, (x, h), x + noise * rng.normal(size=(n, 2)))
        assert v.shape == (3 * min(3, n), 10)
        assert np.all(v[:, 2] >= v[:, 3])
        assert all(np.all(v[:, 2] >= v[:, j]) for j in (4, 5, 6))
        assert np.all(v[:, 4] <= v[:, 5]) and np.all(v[:, 5] <= v[:, 6])
        assert s[0] >= s[1] - 1.0e-9
        if not noise:
            assert abs(s[0]) < 1.0e-8 and s[2] == 1 and s[3] == 1
