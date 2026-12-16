from itertools import combinations

import numpy as np
import pytest

from src.enumeration import Example, Request
from src.referral_bound import envelope
from src.referral_grade import blend
from src.referral_ties import allocations, diagnosis, digest_order, extremes, gains


@pytest.mark.parametrize("seed", range(47))
def test_exact_tie_range(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 7
    g = rng.integers(1, 6, n)

    def reader():
        r = rng.integers(1, 7, n)
        return np.column_stack([rng.integers(0, np.minimum(g, r) + 1), r, g])

    a, b = reader(), reader()
    values = rng.integers(0, 3, n).astype(float)
    key = rng.permutation(n)
    for k in range(n + 1):
        best = sum(sorted(values, reverse=True)[:k])
        w = np.array(
            [
                np.isin(np.arange(n), c)
                for c in combinations(range(n), k)
                if sum(values[list(c)]) == best
            ]
        )
        full = np.array([blend(a, b, p).sum(0) for p in w])
        f = 2 * full[:, 0] / full[:, 1:].sum(1)
        ext = extremes(a, b, values, k)
        assert ext["low"] == f.min() and ext["high"] == f.max()
        plans = allocations(values, k, key)
        assert np.allclose(plans["expected"], w.mean(0))
        assert any(np.array_equal(z, plans["digest"]) for z in w)
        assert any(np.array_equal(z, plans["index"]) for z in w)
    env = envelope(a, b)
    h, d = env.hits[-1], env.denominator[-1]
    adv = gains(a, b, h, d)
    assert np.sum(adv > 0) <= n
    for p in plans.values():
        u = diagnosis(a, b, adv, p, np.ones(n, bool), (h, d))
        assert np.isclose(u["gap"], 2 * (u["spent"] + u["missed"]) / (d * u["total_d"]))


def test_order():
    data = [Example(str(i), Request(("why",), ("xx", str(i))), ()) for i in range(10)]
    assert np.array_equal(digest_order(data), digest_order(data[::-1])[::-1])
    with pytest.raises(ValueError):
        digest_order(data + [data[0]])
    with pytest.raises(ValueError):
        allocations(np.ones(4), 5, np.arange(4))
