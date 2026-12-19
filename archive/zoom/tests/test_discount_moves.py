from types import SimpleNamespace

import numpy as np
import pytest

from src.discount_moves import CHOICES, Estimate, transfer
from src.forum_zoom import Seen, improvements, menu


def batch(d, n, rng, repeat=False):
    ids = np.stack([rng.permutation(32) for i in range(n)])
    title = rng.normal(size=(n, d)) if not repeat else rng.integers(0, 6, size=(n, d)).astype("d")
    lengths = rng.integers(1, 385, size=(n, 32))
    rank = rng.integers(1, 514, size=(n, 32, 4))
    return Seen.first(ids, title, lengths, lengths, rank)


@pytest.mark.parametrize("seed", range(200))
def test_exact(seed):
    rng = np.random.default_rng(seed)
    n = 2
    d = int(rng.choice([4, 8, 16, 32]))
    b = batch(d, n, rng, bool(seed % 2))
    donors = 8
    change = (
        rng.normal(size=(donors, d))
        if seed % 3 == 0
        else rng.integers(-4, 5, size=(donors, d)).astype("d")
    )
    y = rng.random((donors, d))
    nearby = rng.integers(0, donors, size=(n, 6))
    v = transfer(b.title, b.ids, change, y, nearby, (6, 3, 1))
    independent = improvements(
        np.repeat(b.title[:, None, :], 6, 1),
        change[nearby],
        np.repeat(b.ids[:, None, :], 6, 1),
        y[nearby],
    )
    for i, k in enumerate([6, 3, 1]):
        np.testing.assert_allclose(v[:, i], independent[:, :k].mean(axis=1), rtol=0.0, atol=2.0e-15)
    assert not v[:, :, 0].any()


@pytest.mark.parametrize("d", [4, 8, 16, 32])
def test_direct(d):
    pytest.importorskip("catboost")
    rng = np.random.default_rng(1284)
    seen = batch(d, 140, rng)
    test = batch(d, 3, rng)
    delta = rng.normal(size=seen.title.shape)
    weight = rng.integers(0, 2, size=seen.title.shape)
    v = improvements(seen.title, delta, seen.ids, weight)
    model = Estimate(SimpleNamespace(seen=seen, delta=delta, weight=weight, gain=v))
    forecasts = model.predictions(test, CHOICES)
    for k, response in forecasts.items():
        assert response.shape == (3, len(menu(d)))
        np.testing.assert_allclose(response[:, 0], 0.0, atol=1.0e-12)
        np.testing.assert_allclose(model.predictions(test, [k])[k], response, atol=1.0e-12)
    for j in (32, 128):
        expected = (forecasts["original_" + str(j)] + forecasts["transfer_" + str(j)]) / 2.0
        np.testing.assert_array_equal(expected, forecasts["average_" + str(j)])


def test_errors():
    rng = np.random.default_rng(4)
    v = batch(4, 4, rng)
    with pytest.raises(ValueError):
        transfer(v.title, v.ids, v.title, v.title, np.full((4, 2), 5), [2])
    with pytest.raises(ValueError):
        transfer(-v.title, v.ids, v.title, v.title, np.full((4, 2), 1), [2])
