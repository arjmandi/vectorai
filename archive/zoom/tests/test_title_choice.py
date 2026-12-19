from itertools import combinations

import numpy as np
import pytest

from src.title_choice import Predictor, buy, describe, fit


@pytest.mark.parametrize("seed", range(36))
def test_best_quota(seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=9)
    if seed % 3 == 0:
        v = v.round()
    for b in range(10):
        take = buy(v, b)
        assert take.sum() == b
        assert np.isclose(v[take].sum(), max(sum(v[list(k)]) for k in combinations(range(9), b)))


def test_gain_is_learnt_without_labels_on_every_source():
    gen = np.random.default_rng(907)
    x = gen.normal(size=(90, 5))
    y = x[:, 2] * 0.08
    y[::3] = np.nan
    model, rows = fit(x, y, np.arange(90) % 5)
    assert rows[0]["change"] > 0.02
    assert np.corrcoef(model.predict(x), x[:, 2])[0, 1] > 0.99
    assert rows[0]["selected"] == 45
    assert np.isclose(model.predict(x[3]), model.predict(x)[3])


def test_small_and_empty():
    for length in (1, 9):
        z = np.zeros((length, 2, 4))
        for ids in ((), [0]):
            x = describe(["A"] * length, z, ids, ids)
            assert np.isfinite(x).all()
        with pytest.raises(ValueError):
            describe(["a"] * length, z, [0], [])
    for amount in (-1, 2, 1.3):
        with pytest.raises(ValueError):
            buy([1], amount)
    with pytest.raises(ValueError):
        Predictor.train(np.zeros((3, 4)), np.array([np.nan] * 3), 1)
