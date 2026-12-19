import numpy as np
import pytest
from scipy.linalg import expm

from src.book_heat import Heat, evolve


@pytest.mark.parametrize("seed", range(56))
def test_projections(seed):
    r = np.random.default_rng(seed)
    n, p = int(r.integers(3, 28)), int(r.integers(4, 26))
    d = r.normal(size=(n, p))
    d[-1] = d[0]
    q = r.normal(size=(4, p))
    field = Heat.from_rows(d)
    f = field.score(d, q)
    z = field.score_fast(d, q)
    y = q @ d.T
    a = d @ d.T / field.scale
    np.testing.assert_allclose(f["static"], y, atol=2.0e-12)
    np.testing.assert_allclose(f["step"], y - y @ a, atol=2.0e-12)
    for k in f:
        np.testing.assert_allclose(f[k], z[k], atol=5.0e-6, rtol=3.0e-6)
    u = field.score(d, q, (0.0, 1.0, 9.0, 40.0))
    before = np.sum(y * (y @ a), axis=1)
    for t in (0.0, 1.0, 9.0, 40.0):
        b = u[f"heat{t:g}"]
        np.testing.assert_allclose(b, y @ expm(-t * a), atol=3.0e-12, rtol=1.0e-10)
        after = np.sum(b * (b @ a), axis=1)
        assert np.all(after <= before + 1.0e-11)
        before = after
    v = field.score(d, q, (2.0,))["heat2"]
    a1 = evolve(d, q, 2.0, 8)
    a2 = evolve(d, q, 2.0, 64)
    assert np.linalg.norm(a2 - v) < np.linalg.norm(a1 - v)
    assert np.linalg.norm(a1 - v) <= np.linalg.norm(y) / 8 + 1.0e-10
    for reg in (0.01, 0.1):
        m = np.linalg.solve(d.T @ d / field.scale + reg * np.eye(p), q.T)
        np.testing.assert_allclose(f[f"inverse{reg:g}"], reg * (d @ m).T, atol=2.0e-12)


def test_invalid():
    for m in (np.ones(5), np.zeros((2, 3)), np.full((2, 3), np.nan)):
        with pytest.raises(ValueError):
            Heat.from_rows(m)
    f = Heat.from_rows(np.eye(3))
    with pytest.raises(ValueError):
        f.score(np.eye(3), np.ones((2, 2)))
    with pytest.raises(ValueError):
        f.filters((-1.0,))
    with pytest.raises(ValueError):
        evolve(np.eye(2), np.eye(2), 2.0, 1)
