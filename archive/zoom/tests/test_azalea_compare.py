import numpy as np
import pytest

from src.azalea_compare import compare, maxima, rivals, weights


def test_reselect_top_per_scale():
    a = np.array([[[1, 2, 2], [0, 2, 3]], [[1, 1, 7], [4, 4, 5]]])
    w = np.array([[1, 1], [2, 0], [0, 2]])
    r = maxima(w, a, 1)
    for j, u in enumerate(w):
        raw = (a * u[:, None, None]).sum(0)
        np.testing.assert_array_equal(r[j, :3], raw.max(0))
        assert np.isclose(r[j, 3], raw.max(0).mean())
        assert np.isclose(r[j, 4], raw.mean(1).max())
    assert np.any(r[:, 3] > r[:, 4])


def test_pairing_and_alignment():
    x = [("2", "x", [1, 1, 2]), ("1", "x", [2, 3, 7])]
    a = rivals([1, 2], ["x"], x)
    w = weights(2)
    d = compare(w, "trial", "a", a[:, 0], ["x"], a)
    assert all(r["lo"] == r["hi"] == r["sim_lo"] == r["sim_hi"] == 0 for r in d)
    assert d[3]["mine"] == 16 and d[3]["n"] == 180
    with pytest.raises(ValueError):
        rivals([1, 2], ["x"], x + [x[0]])
    with pytest.raises(ValueError):
        rivals([1, 2], ["x"], x[:1])
    with pytest.raises(ValueError):
        weights(60, 40)
