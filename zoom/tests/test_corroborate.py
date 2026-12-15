import numpy as np
import pytest

from src.corroborate import coded, moving, profile, relax
from src.support_kernel import kernel


@pytest.mark.parametrize("seed", range(30))
def test_line(seed):
    rng = np.random.default_rng(seed)
    n = seed + 1
    x = rng.random((n, 7))
    A = np.diff(np.eye(n), axis=0)
    for r in (0, 1, 6, 16):
        z = relax(x, r * r)
        assert np.allclose(z, np.linalg.solve(np.eye(n) + r * r * A.T @ A, x))
        assert np.allclose(x.sum(0), z.sum(0))
        assert (z >= 0).all() and (z <= 1).all()
        assert np.allclose(
            moving(x, r), np.vstack([x[max(i - r, 0) : i + r + 1].mean(0) for i in range(n)])
        )


@pytest.mark.parametrize("seed", range(25))
def test_nearest(seed):
    rng = np.random.default_rng(seed)
    n = 16 + seed
    seq = rng.integers(0, 6, n)
    sub = rng.integers(0, 9, 14)
    width = 4
    idx = [np.flatnonzero(seq == x) for x in sub]
    out = kernel().profile(seq, sub, width)
    freq = np.array([np.clip(np.log((1 + n) / len(a)) - 3, 0.1, 5) if len(a) else 0 for a in idx])
    for j, row in enumerate(out):
        assert row[0] == bool(len(idx[j]))
        vals = []
        for p in idx[j]:
            y = 0.0
            for k in range(max(j - width, 0), min(j + width + 1, len(sub))):
                if j == k or not len(idx[k]):
                    continue
                gap = min((abs(b - p) for b in idx[k] if b != p), default=1000000000)
                y += freq[k] / (1 + 0.15 * abs(j - k)) / (1.0 + gap / 4.0)
            vals.append(y)
        assert row[16] == pytest.approx(max(vals, default=0.0), abs=1e-6)


def test_empty():
    a, b = coded([], ["x"])
    assert not kernel().profile(a, b, 1).any()
    assert all(np.isfinite(v).all() for v in profile("原文。", "", "zh").values())
    with pytest.raises(ValueError):
        kernel().profile([6], [0], 1)
    with pytest.raises(ValueError):
        kernel().profile([0], [1], 0)
    with pytest.raises(ValueError):
        relax(np.ones((4, 2)), -1.0)
