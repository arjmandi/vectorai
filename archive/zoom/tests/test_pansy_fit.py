import numpy as np

from src.pansy_fit import calibrate, compute, error, folds, offset


def test_directional_derivative():
    r = np.random.default_rng(882)
    x = r.normal(size=(127, 13))
    y = r.uniform(size=len(x))
    p = offset(r.choice([0, 0.01, 0.4, 0.7, 1], size=len(x)))
    b = r.normal(size=14)
    v, g = error(b, x, y, p)
    for delta in np.eye(14):
        s, t = error(b + delta * 1e-5, x, y, p)[0], error(b - delta * 1e-5, x, y, p)[0]
        assert abs(g @ delta - (s - t) / 2e-5) < 1e-9
    first, _ = calibrate(x, y, p)
    assert error(first, x, y, p)[0] < v


def test_separated_and_independent():
    c = np.arange(48).repeat(3)
    a = folds(c)
    assert all(len(set(a[c == j])) == 1 for j in set(c))
    assert np.unique(a, return_counts=True)[1].tolist() == [24] * 6
    x = np.arange(len(c) * 3).reshape(len(c), 3)
    y = np.sin(c) * 0.4 + 0.5
    b = np.clip(y - 0.2, 0, 1)
    for kind in ("plain", "prior"):
        p, r = compute(x, y, b, x[:17], b[:17], kind)
        assert np.isfinite(p).all() and r["isolated_error"] < 1e-10
