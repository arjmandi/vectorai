import numpy as np
import pytest

from src.reveal import Session
from src.reveal_grid import corrected


@pytest.mark.parametrize("seed", range(121))
def test_grid(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 41
    u, g = [rng.normal(size=(k, 4)) for k in (n, n - 1)]
    if seed % 3 == 0:
        u, g = u.round(), g.round()
    if seed % 2:
        g = abs(g)
    a, b = rng.random((2, n - 1)) < 0.32
    s = Session([0, 0.33, 0.74, 1], u, g, a, b)
    exact = s.solve()
    for grid in (s.refine(4), np.array([0.0, 0.1, 0.4, 0.7, 1.0]), np.array([0.0, 1.0])):
        base = s.grid(grid)
        v, groups, start = corrected(s, grid)
        assert 1 + np.sum(np.diff(base.release) != 0) == groups
        assert np.isclose(start, base.utility)
        assert base.utility - 1e-10 <= v.utility <= exact.utility + 1e-10
        assert abs(v.utility - s.value(v.release)) < 1e-10
        # Independently try several alternative feasible positions for each group.
        idx = np.r_[0, np.flatnonzero(np.diff(base.release) != 0) + 1, n]
        for j, k in zip(idx[:-1], idx[1:], strict=True):
            assert np.all(v.release[j:k] == v.release[j])
            source = base.release[j]
            i = np.searchsorted(grid, source)
            left = 0 if i == 0 else 0.5 * (grid[i - 1] + source)
            right = 1 if i + 1 == len(grid) else 0.5 * (grid[i + 1] + source)
            assert left <= v.release[j] <= right
            for t in (left, right, (left + right) * 0.5):
                x = v.release.copy()
                x[j:k] = t
                assert s.value(x) <= v.utility + 1e-10


def test_recover_quadratic():
    s = Session([0, 1], [[-1.0, 2.0]])
    out, count, initial = corrected(s, [0, 1])
    assert count == 1
    assert out.release[0] == pytest.approx(1 / 3)
    assert out.utility - initial == pytest.approx(1 / 6)
