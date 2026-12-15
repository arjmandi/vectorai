from itertools import product

import numpy as np
import pytest

from src.discount_curve import net_value
from src.review_discount import Forecast, bins, direct_observations, features, labels, ranks, spend


def make(rng, n):
    ids = np.stack([rng.permutation(600)[:32] for _ in range(n)])
    inputs = [np.stack([rng.permutation(600)[:512] for _ in range(n)]) for _ in range(4)]
    rank = ranks(ids, inputs)
    for i, row in enumerate(ids):
        for k, r in enumerate(inputs):
            assert [list(r[i]).index(v) + 1 if v in r[i] else 513 for v in row] == rank[
                i, :, k
            ].tolist()
    x = features(rank)
    z = rng.normal(6.0, 3.0, size=(n, 32))
    y = rng.random(z.shape) < 0.1
    count = y.sum(1) + 1
    return ids, x, z, labels(y, count)


@pytest.mark.parametrize("seed", range(14))
def test_spot(seed):
    rng = np.random.default_rng(seed)
    ids, x, z, y = make(rng, 5)
    assert np.all(y.sum(1) >= 1.0 - 1.0e-14)
    f = Forecast.fit(x, y, z)
    p = f.prior(x)
    w = np.array([4, 8, 16, 24, 32])
    exact = f.plan(p, z[:, :4], w)
    assert np.all(np.diff(exact, axis=1) >= -1.0e-12)
    start = f.revise(p, z[:, :4])
    np.testing.assert_allclose(exact[:, 0], net_value(start), atol=2.0e-14)
    assert direct_observations(x, z[:, :0]).shape[1] < direct_observations(x, z[:, :4]).shape[1]
    same = f.plan(p, z[:, :4], w, 1)
    np.testing.assert_allclose(same, np.broadcast_to(net_value(p)[:, None], same.shape))
    ranking = f.all_ranks(p, ids, z)
    assert ranking.shape == (5, 33, 32)
    assert np.all(ranking[:, :5] == f.all_ranks(p, ids, z[:, :4]))
    assert np.all(np.sort(ranking, axis=2) == np.arange(32)[None, None])
    assert np.all(np.isfinite(exact))


@pytest.mark.parametrize("seed", range(67))
def test_alloc(seed):
    rng = np.random.default_rng(seed)
    n = 1 + seed % 5
    w = np.array([4, 8, 16, 24, 32])
    v = rng.random((n, len(w)))
    h = 6 + seed % 17
    chosen = spend(v, w, h)
    m = np.searchsorted(w, chosen)
    combos = np.array(list(product(np.arange(len(w)), repeat=n)))
    valid = combos[w[combos].sum(1) <= n * h]
    upper = v[np.arange(n), valid].sum(1).max()
    assert v[np.arange(n), m].sum() >= upper - n / 2**20 - 1.0e-12


def test_invalid():
    with pytest.raises(ValueError):
        bins(np.ones(3), 6)
    with pytest.raises(ValueError):
        features(np.full((1, 32, 4), -1))
    with pytest.raises(ValueError):
        spend(np.ones((6, 2)), np.array([4, 8]), 3)
    with pytest.raises(ValueError):
        labels(np.ones((2, 32), bool), np.ones(2, "i"))
