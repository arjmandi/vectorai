from itertools import product

import numpy as np
import pytest

from src.xp_stats import contrast, draw, validate_choices, weights, winners


def test_reselection_and_price_under_cluster_imbalance():
    # A true paired denominator shared by all methods. Replicating cluster one is not
    # equivalent to assigning each question an independent resampling weight.
    counts = np.array([[[1, 1, 1], [2, 1, 1], [1, 1, 2]], [[4, 4, 0], [0, 2, 2], [4, 2, 1]]])
    denom = np.array([2, 4])
    w = np.array([[1, 1], [0, 2], [2, 0], [1, 1]])
    x, b = draw(w, counts, denom)
    assert b.tolist() == [6, 8, 4, 6]
    single, i = winners(x, [1, 2], "single")
    assert single.tolist() == [[5, 3, 3], [8, 4, 2], [4, 2, 2], [5, 3, 3]]
    assert i.tolist() == [[2] * 3, [2] * 3, [1] * 3, [2] * 3]
    flex, j = winners(x, [1, 2], "level")
    assert flex.tolist() == [[5, 3, 3], [8, 4, 4], [4, 2, 4], [5, 3, 3]]
    assert j[0].tolist() == [2, 1, 1]
    result = contrast(
        x, b, ["our", "first", "second"], 0, [1, 2], "single", "scope", "groups", "audit"
    )
    assert result[0]["delta_pp"] == 0 and result[0]["negative"] == 1
    assert result[-1]["delta_pp"] == 0 and result[-1]["same_winner"] == 2
    assert result[-1]["n"] == 18


def test_interval_recalculation_on_every_draw():
    x = np.arange(3 * 5 * 3).reshape(3, 5, 3) % 5
    denom = np.array([5, 6, 7])
    w = np.array([[1] * 3, *[[p.count(i) for i in range(3)] for p in product(range(3), repeat=3)]])
    draws, d = draw(w, x, denom)
    pool = [1, 2, 3, 4]
    results = contrast(draws, d, list("ABCDE"), 0, pool, "level", "books", "hit", "controls")
    replicates = []
    for r in w[1:]:
        obs = sum(v * k for v, k in zip(x, r, strict=True))
        score = (obs[0] - obs[1:].max(0)) * 100.0 / np.dot(denom, r)
        replicates.append([*score, score.mean()])
    for k, row in enumerate(results):
        assert np.isclose(row["low"], np.quantile(np.asarray(replicates)[:, k], 0.025))
        assert np.isclose(row["high8"], np.quantile(np.asarray(replicates)[:, k], 1 - 0.025 / 8))
        assert row["positive"] + row["negative"] + row["tie"] == 27


def test_menus_and_draw_contracts():
    assert len(validate_choices("books", [2, 33])["nested"]) == 30
    assert len(validate_choices("scope", [1, 12])["independent"]) == 10
    with pytest.raises(ValueError):
        validate_choices("scope", [10, 12])
    w = weights("scope", 70, 213)
    assert w.shape == (214, 70)
    assert np.array_equal(w, weights("scope", 70, 213))
    assert not np.array_equal(w, weights("books", 70, 213))
    assert (w.sum(1) == 70).all()
