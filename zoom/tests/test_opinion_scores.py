from types import SimpleNamespace

import numpy as np
import pytest

from src.clause_data import Answers
from src.opinion_scores import columns, comparison, draws, expectation, pairs, point


@pytest.mark.parametrize("seed", range(60))
def test_payoff(seed):
    g = np.random.default_rng(seed)
    n, m, d = 7, 5, 4
    b = SimpleNamespace(
        words=g.integers(1, 9, n * m), cues=g.uniform(size=n * m) < 0.2, ptr=m * np.arange(n + 1)
    )
    mark = g.uniform(size=(n * m, d)) < 0.2
    tag = g.integers(1, 3, (n, d)) * mark.reshape(n, m, d).any(1)
    a = Answers(tag, mark)
    time = g.integers(0, 4, (n * m, d))
    shown = time <= np.arange(3)[:, None, None]
    c = columns(b, a, shown)
    guess = g.integers(0, 3, size=tag.shape)
    x, use = pairs(tag, guess, c)
    predicted = np.zeros((n, d))
    for i in range(n):
        for j in range(d):
            r = i * m + np.flatnonzero(mark[i * m : (i + 1) * m, j])
            predicted[i, j] = np.mean(
                [tag[i, j] == guess[i, j] and shown[k, r, j].all() for k in range(3)]
            )
    np.testing.assert_array_equal(x["inspection"], predicted)
    assert np.isclose(point(x, use)["signed"], predicted[tag > 0].mean())
    groups = [np.arange(4), np.arange(4, 7)]
    r = draws(groups, samples=60, seed=seed)
    assert np.all(r.sum(1) == 2)
    y, _ = pairs(tag, tag, c)
    z = expectation(x, y, 0.5)
    dif = list(comparison(groups, r, z, y, use))
    row = next(o for o in dif if o["metric"] == "inspection")
    assert row["high"] <= 1.0e-14
    assert np.isclose(row["diff"], (point(x, use)["inspection"] - point(y, use)["inspection"]) / 2)
    mark[0, 0] = False
    shown[:, 0, 0] = [1, 0, 1]
    with pytest.raises(ValueError):
        columns(b, a, shown)
