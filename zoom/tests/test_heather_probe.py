import numpy as np

from src.heather_probe import cast, discrepancy, reference


def test_causal_mask_stays_on_earlier_tokens():
    x = np.arange(12, dtype=float).reshape(2, 3, 2) / 12
    y = np.zeros((2, 6, 2))
    p = reference(x, y, 1.0, 3, 2, 1, 3)
    assert np.allclose(p[0, :, :2], 0.5 * (1 / 4 + 1 / 5))
    assert np.allclose(p[1, :, :2], 1 / 6)
    y[:, 5] = 100
    z = reference(x, y, 1.0, 3, 2, 1, 3)
    assert np.array_equal(p[0], z[0]) and z[1, 0, -1] > 0.99


def test_monotone_storage_comparison_with_zeros():
    z = np.r_[0, np.geomspace(1e-8, 20, 401)]
    for v in cast(z).values():
        assert not v[0] and np.all(v[1:] >= v[:-1])
        assert discrepancy(z, v)["relative"] < 0.07
