import numpy as np
import pytest

from src.sundew import Panel, costs, price, verify


def test_primal_and_inverse_have_explicit_solutions():
    # A two-call choice needs no tolerance. The free one misses by 0.1.
    d = np.array([[[-0.1, 0.0, 0.0, 0.0], [0, 0, 0, 0]]])
    c = np.array([0.0, 2.0])
    cap = np.array([[0, 0.01, 1.0, 1.4, 1.9]])
    v, _, _ = price(d, c, 1, cap, (0,))
    np.testing.assert_allclose(v[0, :, 19], [2.0, 1.8, 0.05, 0.03, 0.005])
    v[0, 2, 12] += 1e-4
    with pytest.raises(ValueError):
        verify(d, c, cap, v)


def test_random_collinear_and_degenerate_panels_match_full_solver():
    rng = np.random.default_rng(44)
    n = 48
    gap = rng.integers(-16, 7, size=(30, n, 4)) / 80.0
    gap[:, 3] = 0.0
    gap[:10, :, 2:] = 0.0
    gap[5:10, :, 1] = gap[5:10, :, 0]
    gap[10:20, 16:30] = gap[10:20, :14]
    gap[20:25, 4] = 0.5
    gap[25:, :, :] = 0.0
    c = rng.integers(1, 9, n).astype(float)
    c[0] = 0
    c[3] = 8
    c[4] = 0
    cap = costs(np.full((len(gap), 4), 2048, dtype=int))
    v, r, checks = price(gap, c, 3, cap, range(len(gap)))
    assert np.max(np.abs(r)) < 1e-9 and len(checks) == 150
    assert np.all(v[20:, :, 19] == 0.0)
    assert np.all(v[:, 0, 19] + 1e-9 >= v[:, 1, 19])
    assert np.all(np.diff(v[:, 2:, 19], axis=1) <= 1e-10)
    for i in range(len(gap)):
        for j in range(2, 5):
            if v[i, j, 19] > 0.01 + 1e-8:
                assert v[i, 1, 19] > cap[i, j]
            elif v[i, j, 19] < 0.01 - 1e-8:
                assert v[i, 1, 19] < cap[i, j]


def test_merge_keeps_different_depths_and_different_articles():
    b = np.zeros((6, 2, 7))
    n = np.array([[10, 2, 1], [9, 1, 1]])
    b[:, :, 6] = np.array([0, 2, 2, 2, 8, 8])[:, None] * n[:, 0]
    b[3, :, 0] = [0.0, 1.0]
    b[[1, 2], :, 0] = [1.0, 0.0]
    p = Panel.from_all(b, n, 4)
    np.testing.assert_array_equal(p.keep, [0, 1, 3, 4])
    w = np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    s = p.run(w, w @ n[:, [0, 0, 1, 2]])
    assert s["valid"].all() and s["programs"].shape == (3, 5, 24)
