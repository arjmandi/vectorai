from itertools import product

import numpy as np
import pytest

from src.duet import Rule, complete, minimum, resolve


@pytest.mark.parametrize("seed", range(47))
def test_spot_checks(seed):
    rng = np.random.default_rng(seed)
    n = 72
    k = 1 + seed % 9
    f = Rule(seed % 5, 1, 1, 2 + seed % 6, 0, 0.5, -(seed % 3), 1 + seed % 2)
    a = rng.integers(-7, 9, (n, k)).astype(float)
    m = rng.integers(1, k + 1, n)
    x = rng.integers(-6, 4, (n, k))
    z = rng.integers(-12, 13, (n, k, 2))
    t = rng.integers(1, 8, x.shape)
    v = rng.integers(1, 12, z.shape)
    truth = complete(a, m, x, z, f)
    bound = minimum(a, m, x, z, t, v, f)
    for reverse in [True, False]:
        out = resolve(a, m, lambda i, j: x[i, j], lambda i, j, d: z[i, j, d], f, reverse)
        assert np.array_equal(out.selected, truth)
        assert np.all(out.rounds <= k * (1 + f.directions))
        assert np.all((out.small * t).sum(1) + (out.big * v).sum((1, 2)) >= bound)
        assert not out.small[np.arange(k)[None, :] >= m[:, None]].any()
        assert not out.big[np.arange(k)[None, :] >= m[:, None]].any()
        assert not (out.big[:, :, 1] & ~out.big[:, :, 0]).any()
        for high in [True, False]:
            # Change every unknown observation adversarially.
            val = np.where(np.arange(k)[None, :] == truth[:, None], -200, 200)
            xn = np.where(out.small, x, val if high else -val)
            zn = np.where(out.big, z, val[:, :, None] if high else -val[:, :, None])
            assert np.array_equal(truth, complete(a, m, xn, zn, f))


@pytest.mark.parametrize("seed", range(20))
def test_offline_exact(seed):
    rng = np.random.default_rng(42 + seed)
    k = 2
    f = Rule(2, 1, 0.5, 3, 2, 1.5, -1, 1 + seed % 2)
    a = rng.integers(-2, 6, (1, k))
    m = np.array([k])
    x = rng.integers(-2, 3, (1, k))
    z = rng.integers(-3, 4, (1, k, 2))
    t = rng.integers(1, 5, x.shape)
    v = rng.integers(1, 8, z.shape)
    truth = complete(a, m, x, z, f)
    bound = minimum(a, m, x, z, t, v, f)
    best = np.inf
    val = np.where(np.arange(k)[None, :] == truth[:, None], -200, 200)
    for code in product([0, 1], repeat=k * 3):
        small = np.array(code[:k], bool)[None, :]
        big = np.array(code[k:], bool).reshape(1, k, 2)
        xn = np.where(small, x, val)
        zn = np.where(big, z, val[:, :, None])
        if np.array_equal(complete(a, m, xn, zn, f), truth):
            best = min(best, (t * small).sum() + (v * big).sum())
    assert bound.item() == best


def test_ties():
    a = np.array([[2.0, 2.0, 3.0]])
    f = Rule(0, 0, 1.0, 2.0, 1.0, 1.0, 2.0)
    out = resolve(a, [3], None, lambda i, j, d: np.array([1.0, 0.0, 0.0])[j], f)
    assert out.selected.item() == 0
    assert out.rounds.item() == 2
    with pytest.raises(ValueError):
        Rule(-1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
