from dataclasses import replace

import numpy as np
import pytest

from src.beacon import strength
from src.canopy_fit import OTHERS, TARGETS, Reader, before, design, fit, local, pairs
from tests.test_beacon_field import sample


@pytest.mark.parametrize("seed", range(19))
def test_comparisons(seed):
    y, z, scores, source, _ = sample(seed, 55)
    u = before(y, z)
    assert np.all((u.astype(int) + u.transpose(0, 2, 1)) == 1 - np.eye(8))
    # Original retrieval order always settles a score tie.
    z[:, :, 2:4] = 0
    y["prior"][:] = 0
    v = before(y, z)
    assert np.all(v == np.tri(8, k=-1))
    value = strength(y, z)
    assert not value.any()
    obs = list(design(y, z, scores, source))
    assert tuple(k for k, x, t, w in obs) == TARGETS
    i, j = np.nonzero(source)
    assert np.array_equal(obs[0][2], scores[i, j, 1])
    assert np.allclose(obs[2][3] + obs[4][3], 1)
    assert np.allclose(obs[3][3] + obs[5][3], 1)
    assert np.all(obs[3][2].reshape(-1, 7) == (OTHERS[j] < j[:, None]))
    assert np.all(obs[2][2] == (j > 0))


def test_pairs():
    y, z, *_ = sample(5, 70)
    x = local(y)
    i, j = np.indices((70, 8)).reshape(2, -1)
    data = pairs(y, i, j, x).reshape(70, 8, 7, -1)
    d = x.shape[2]
    for q, r in [(7, 3), (10, 0), (35, 7)]:
        assert np.all(data[q, r, :, :d] == x[q, r])
        assert np.array_equal(data[q, r, :, d : 2 * d], x[q, OTHERS[r]])
        assert np.allclose(data[q, r, :, 2 * d : 3 * d], x[q, OTHERS[r]] - x[q, r])


class Constant:
    def predict_proba(self, x, thread_count=1):
        p = np.full(len(x), 0.22)
        return np.stack((1 - p, p), axis=1)


def test_model(tmp_path):
    y, z, scores, source, _ = sample(16, 310)
    rows = fit(y, z, scores, source, tmp_path, iterations=3)
    assert len(rows) == 8
    take = Reader(Constant(), tmp_path)
    a = take(y, batch=64)
    b = take(y)
    for x, w in zip(a.arrays(), b.arrays(), strict=True):
        np.testing.assert_array_equal(x, w)
    assert np.allclose(a.source, 0.125)
    assert a.cut(slice(0, 4)).checked().any.shape == (4, 3, 8)
    with pytest.raises(ValueError):
        replace(a, source=np.ones((310, 8))).checked()
    with pytest.raises(ValueError):
        take(dict(y, answers=z))
    with pytest.raises(ValueError):
        take(y, 0)
    (tmp_path / "positive_pair.cbm").write_bytes(b"bad")
    with pytest.raises(ValueError):
        Reader(Constant(), tmp_path)
