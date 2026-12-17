import numpy as np
import pytest

from src.defer import Policy, acquire
from src.sparse_budget import POLICIES, Budget


@pytest.mark.parametrize("kind", ["tie", "zero", "noise", "boundary"])
def test_causal_counts(kind):
    rng = np.random.default_rng(515)
    s = rng.normal(size=(11, 32))
    y = rng.normal(size=(11, 32)) * 3
    if kind == "tie":
        s = np.round(s * 2) / 2
        y = np.round(y * 2) / 2
    if kind == "zero":
        s *= 0
        y *= 0
    if kind == "boundary":
        s = np.tile(np.linspace(2, -5.75, 32), (len(s), 1))
        s[2:5] = np.nextafter(s[2:5], np.inf)
        y[:] = s
    w = rng.integers(1, 300, size=s.shape)
    b = Budget(s, y, w)
    for p in [*POLICIES, Policy("next", 4, 4, 0), Policy("second", 2, 2, 3)]:
        k, r, c = b.trace(p)
        actual = acquire(p, s, lambda i, j: y[i, j])
        assert np.array_equal(actual.counts, k)
        assert np.array_equal(actual.turns.max(1), r)
        assert np.array_equal((actual.seen * w).sum(1), c)
        # Replacing every future observation must leave the count unchanged.
        y2 = np.where(actual.seen, y, 1e3)
        assert np.array_equal(Budget(s, y2, w).evaluate(p)[0], k)
