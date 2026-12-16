import numpy as np
import pytest

from src.halo import FIELDS, REWARDS, TIMES, enumerate_pairs, solve


def data(n, cap, seed=90):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3)) * 5
    i = int(rng.integers(0, n))
    j = min(i + int(rng.integers(1, cap + 1)), n)
    return x, np.array([0, n]), np.array([[i, j]])


@pytest.mark.parametrize("cap", [1, 2, 7, 30, 100])
@pytest.mark.parametrize("n", [1, 2, 7, 30, 61, 97, 1025])
def test_exact(n, cap):
    g = data(n, cap, n * cap)
    a = solve(*g, cap=cap)
    b = solve(*g, cap=cap, compact=False)
    direct = np.vstack([enumerate_pairs(g[0], *g[2][0], t, cap) for t in TIMES])
    np.testing.assert_allclose(a.pair[0], direct, atol=3e-10, rtol=1e-10)
    np.testing.assert_allclose(a.pair, b.pair, atol=3e-10, rtol=1e-10)
    for k in range(3):
        q = a.side[0, k * 8 : k * 8 + 8]
        assert q[4:7].sum() == pytest.approx(1.0)
        assert q[2] >= q[3] >= 0.0
        assert q[1] >= -1e-12
    np.testing.assert_allclose(a.feature("unit"), a.pair[:, 1, : -len(REWARDS)])


def test_tangent():
    x, p, span = data(51, 30)
    e = 1e-5
    left, mid, right = solve(x, p, span, times=[1 - e, 1, 1 + e]).pair[0]
    deriv = (right - left) / (2 * e)
    np.testing.assert_allclose(deriv[:2], mid[1:3], atol=1e-8)
    np.testing.assert_allclose(deriv[3], -mid[2], atol=1e-8)
    np.testing.assert_allclose(deriv[5:13], mid[13:], atol=1e-8)


def test_ragged_segments_and_extreme_ranges():
    x = np.array(
        [
            [128, 128, 128],
            [-128, -128, -128],
            [128, 128, -128],
            [-128, -128, 128],
            [-128, -128, -128],
        ],
        float,
    )
    v = solve(x, [0, 3, 5], [[0, 3], [0, 2]])
    for r, (lo, hi) in enumerate([(0, 3), (3, 5)]):
        for j, t in enumerate(TIMES):
            ref = enumerate_pairs(x[lo:hi], 0, hi - lo, t, 30)
            np.testing.assert_allclose(v.pair[r, j], ref, atol=1e-9)
    assert v.pair.shape == (2, 3, len(FIELDS))
    np.testing.assert_array_equal(v.feature("rates"), v.pair.reshape(2, -1))


def test_identical_peak_gap_different_separation():
    x = np.zeros((4, 3))
    x[:, 1] = [3, 2, -1, -1]
    y = x.copy()
    y[:, 1] = [3, -1, -1, 2]
    # With one-token answers the same four energies give identical overlap.
    a = solve(x, [0, 4], [[0, 1]], cap=1)
    b = solve(y, [0, 4], [[0, 1]], cap=1)
    np.testing.assert_allclose(a.pair, b.pair, atol=1e-12)
    # Double the interval limit. Two maxima of identical score gaps need not
    # express the same uncertainty about the leading quotation's location.
    v = solve(x, [0, 4], [[0, 1]], cap=2)
    u = solve(y, [0, 4], [[0, 1]], cap=2)
    assert np.all(v.pair[0, :, FIELDS.index("dice")] > u.pair[0, :, FIELDS.index("dice")])


@pytest.mark.parametrize(
    "kw",
    [
        dict(times=[]),
        dict(times=[-1]),
        dict(times=[2.5]),
        dict(times=[np.nan]),
        dict(cap=0),
        dict(cap=5.1),
        dict(ptr=[0, 5]),
        dict(ptr=[0, 2, 1, 3]),
        dict(spans=[[0, 0]]),
        dict(spans=[[1, 4]]),
        dict(spans=[[0.1, 2]]),
        dict(spans=[[-1, 3]]),
        dict(x=np.full((3, 3), 129.0)),
        dict(x=np.full((3, 3), np.nan)),
        dict(x=np.ones((3, 1))),
    ],
)
def test_fail_closed(kw):
    d = dict(x=np.zeros((3, 3)), ptr=[0, 3], spans=[[1, 3]])
    d.update(kw)
    with pytest.raises(ValueError):
        solve(**d)
