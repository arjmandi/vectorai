import numpy as np
from scipy.special import expit

from src.gardenia_model import estimates, nearby, target, top_features


def sample():
    p = np.array([(0, 2), (1, 3), (1, 2), (0, 1), (2, 3), (0, 3), (3, 4)])
    return p, p * 5, np.array([0] * 6 + [1])


def test_point_event_not_word_overlap():
    p, x, _ = sample()
    c, q = target(p, x, [(3, 9, 0)])
    assert np.array_equal(c, [1, 0, 0, 0, 0, 1, 0]) and np.array_equal(q, [1, 0, 0, 0, 0, 0, 0])
    c, q = target(p, x, [(0, 1, 0), (12, 15, 0), (16, 19, 1)])
    assert np.array_equal(c, [1, 1, 0, 1, 1, 1, 1]) and np.array_equal(q, [0, 0, 0, 1, 1, 0, 1])
    c, q = target(p, x, [(12, 16, 0)])
    assert not c.any() and not q.any()


def test_neighbors_and_permutations():
    p, _, page = sample()
    u = np.array([0.5, -0.35, 1.0, 2.0, 3.0, 4.0, 5.0])
    f = top_features(p, u, page)
    assert f["versus_after"][3] == 1.0 and f["available_after"][4] == 0
    assert f["available_before"][6] == 0
    idx = np.array([2, 4, 0, 6, 3, 5, 1])
    g = top_features(p[idx], u[idx], page[idx])
    for k in f:
        assert np.allclose(f[k][idx], g[k])


def test_projected_utility():
    p, x, page = sample()
    y = expit(np.array([0.1, 0.2, -0.5, 0.9, 0.4, 0.7, -0.35]))
    v, (a, b) = estimates(p, y, y / 3.0, y)
    assert v.shape == (7, 7)
    assert np.allclose(a.p, v[:, -2]) and np.allclose(b.p, v[:, -1])
    adj = (x[:, 0, None] <= x[:, 0]) & (x[:, 1, None] >= x[:, 1])
    assert np.allclose(adj @ v[:, 3], y) and np.allclose(adj @ v[:, -2], a.u)
    assert v[:, 3].min() < 0 and v[:, 4:].min() >= 0 and np.all(v[:, 4:].sum(0) <= 1.0 + 1.0e-10)


def test_large_shelf_and_overlap():
    intervals = np.array([[1100000, 1100077], [1100000, 1100080], [700, 790]], "i4")
    x = np.array([1100001, 720, 820], "i4")
    y = np.array([1100079, 773, 825], "i4")
    j, h = nearby(x, y, np.array([1, 0, 0]), *intervals.T, np.array([1, 1, 0]))
    assert list(j) == [1, 2, 2] and list(h) == [True, True, False]
