import numpy as np
import pytest

from src.fragment_rank import marks, sample, supplement


def test_retain_misses():
    x = np.arange(60).reshape(5, 12)
    meta = {
        "target": [[0, 1], [2, 3], [4], [5], [6]],
        "aligned": [[8], [0], [16], [4], [72], [], [55, 61]],
    }
    r, h, k = marks(meta, x)
    assert r.tolist() == [0, 1, 2] and k.tolist() == [2, 2, 1]
    assert np.nonzero(h)[1].tolist() == [0, 8, 4]
    assert h.sum(axis=1).tolist() == [2, 1, 0]
    with pytest.raises(ValueError):
        marks({"target": [[0, 0]], "aligned": [[1]]}, x[:1])


@pytest.mark.parametrize("seed", range(80))
def test_weights(seed):
    rng = np.random.default_rng(seed)
    hit = rng.random((8, 64)) < 0.07
    r, c, w = sample(hit, seed, 10, 9)
    assert len(set(zip(r, c, strict=True))) == len(r)
    mask = np.zeros_like(hit)
    mask[r, c] = True
    assert np.all(mask[hit]) and mask[:, :10].all()
    assert np.all(w[(c < 10) | hit[r, c]] == 1)
    assert np.all(w[(c >= 10) & ~hit[r, c]] == 6)
    assert np.all((mask.sum(1) >= 19) & (mask.sum(1) <= 19 + hit.sum(1)))


def test_weighted_risk():
    h = np.tile([1, 0, 1, 0, 0, 0, 0, 0], (12500, 1)).astype(bool)
    r, c, w = sample(h, 42, 1, 2)
    raw = np.arange(8, dtype=float) ** 2
    assert abs((raw[c] @ w / len(h)) / raw.sum() - 1) < 0.02


def test_observation():
    x = np.arange(24).reshape(3, 8)
    q = np.zeros((3, 4))
    z = np.random.default_rng(42).standard_normal((3, 4, 6))
    v = supplement(q, x, z)
    assert v.shape == (3, 8, 7)
    np.testing.assert_array_equal(v[:, :4, 0], 1)
    np.testing.assert_allclose(v[:, :4, 1:], z, rtol=1e-6)
    np.testing.assert_array_equal(v[:, 4:], 0)
    with pytest.raises(ValueError):
        supplement(q, x[:2], z)
    z[0, 1, 2] = np.nan
    with pytest.raises(ValueError):
        supplement(q, x, z)
    with pytest.raises(ValueError):
        sample(x, 0, 4, 1)
