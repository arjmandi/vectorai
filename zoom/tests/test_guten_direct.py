import numpy as np
import pytest

from src.guten import center
from src.guten_direct import common, values
from src.guten_windows import solve


def test_common_center():
    rng = np.random.default_rng(26574)
    different = 0
    for _ in range(500):
        n = int(rng.integers(1, 151))
        w = np.unique(rng.integers(1, n + 1, 5))
        a = np.sort(rng.integers(0, n, (rng.integers(0, 100), 2)), axis=1)
        a[:, 1] += 1
        m = rng.integers(0, 100, len(a))
        s, g, p = common(a, m, n, w)
        x = center(np.arange(n), n, w)
        f = values(a, m, x, w)
        assert np.array_equal(s, x[p]) and np.array_equal(g, f[p])
        assert p == f.sum(-1).argmax()
        opt = solve(a, m, n, w)
        assert opt.total()[0] >= g.sum()
        different += int(opt.total()[0] > g.sum())
    assert different > 30


def test_center_at_limits():
    for n in (256, 99999893):
        a, b, c = common([[0, 1], [n - 1, n]], [2, 1], n)
        assert a.tolist() == [0, 0, 0] and b.tolist() == [2, 2, 2] and c == 0
        a, b, c = common([[0, 1], [n - 1, n]], [1, 2], n)
        assert a.tolist() == [n - 48, n - 112, n - 224] and b.tolist() == [2, 2, 2] and c == n - 25
        a, b, c = common([[1, n - 1]], [1], n)
        assert c == 0 and b.sum() == 0


def test_bad_entry():
    for s, m in (
        ([[2, 1]], [1]),
        ([[2, 3]], [-5]),
        ([[2, 3]], [1 << 61]),
        ([[-1, 3]], [2]),
        ([[1, 400]], [2]),
    ):
        with pytest.raises(ValueError):
            common(s, m, 384)
