import numpy as np
import pytest

from src.gallery import charge
from src.gallery_bound import requirements


@pytest.mark.parametrize("seed", range(240))
def test_all_locations(seed):
    r = np.random.default_rng(seed)
    n = int(r.integers(1, 10))
    b = np.r_[0, r.integers(1, 6, n).cumsum()]
    g = [
        list(r.choice(n, r.integers(0, min(n + 1, 4)), replace=False))
        for _ in range(r.integers(1, 7))
    ]
    fees = np.array([0, 2, 6, 9, 500])
    z = requirements(b, g, fees, 4)
    masks = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1).astype(bool)
    hits = sum(masks[:, s].any(1).astype(int) for s in g)
    assert hits.max() == z.maximum
    costs = np.stack([charge(b, masks, h)[2] for h in fees], axis=0)
    words, runs, _ = charge(b, masks, 0)
    big = np.iinfo(np.int64).max
    for needed in range(len(g) + 1):
        sel = hits >= needed
        assert masks[sel].sum(1).min(initial=big) == z.minimum[needed]
        for k in range(4):
            assert words[sel & (runs <= k + 1)].min(initial=big) == z.reserve[needed, k]
        assert np.array_equal(costs[:, sel].min(axis=1, initial=big), z.jumps[needed])
    w = np.arange(b[-1] + 1)
    for i, a in enumerate(z.scores(w)):
        table = (z.reserve, z.jumps)[i]
        assert np.array_equal(a[:, -1], np.full(len(a), z.maximum))
        for t in range(1, len(g) + 1):
            assert np.array_equal(a >= t, table[t, :, None] <= w)


def test_diagnostics():
    with pytest.raises(ValueError):
        requirements([0, 2, 3], [[2]], [4], 2)
    with pytest.raises(ValueError):
        requirements(range(20), [range(18)], [1], 3)
    with pytest.raises(ValueError):
        requirements([0, 2, 3], [[1]], [-1], 2)
