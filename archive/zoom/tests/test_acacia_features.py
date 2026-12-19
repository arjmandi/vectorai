from types import SimpleNamespace

import numpy as np

from src.acacia_features import agreement, containment, overlap


def test_segments_and_disjoint_coverage():
    views = [(), ((0, 2),), ((0, 1), (3, 4)), ((2, 6),)]
    sets = [{k for a, b in d for k in range(a, b)} for d in views]
    common = overlap(views, np.array([len(s) for s in sets]))
    assert np.array_equal(common, [[len(a & b) for b in sets] for a in sets])
    bounds = np.array([(a, b) for a in range(6) for b in range(a + 1, 7)])
    r = containment(views, bounds, np.eye(len(bounds)))
    for i, indices in enumerate(sets):
        for j, (a, b) in enumerate(bounds):
            assert r[i, j] == (set(range(a, b)) <= indices)
            assert r[i, len(bounds) + j] == bool(set(range(a, b)) & indices)


def test_histograms_share_votes_but_do_not_create_mass():
    votes = np.tile(np.arange(3), (1200, 1))
    w = np.array([0, 24, 90])
    r = SimpleNamespace(views=range(3), votes=votes, shape=w[:, None])
    v = agreement(r, np.minimum(w[:, None], w[None, :]))
    assert v.shape == (3, 126)
    assert np.array_equal(v[:, :18], np.tile(np.eye(3), (1, 6)))
    assert np.array_equal(v[:, 18:21], np.minimum(w[:, None], w[None, :]))


def test_sparse_large_coordinates():
    shots = [((4100000, 4100001), (4200000, 4200011)), ((4200000, 4200012),)]
    assert np.array_equal(overlap(shots, np.array([12, 12])), [[12, 11], [11, 12]])
    v = containment(shots, np.array([[4100000, 4200001], [4200010, 4200012]]), np.eye(2))
    assert np.array_equal(v, [[0, 0, 1, 1], [0, 1, 1, 1]])
