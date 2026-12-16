import numpy as np
import pytest

from src.rooted_score import COMP, annotations, compare, means


def cases():
    ids = np.tile(np.arange(7), (4, 1))
    meta = dict(
        target=[[0, 1], [0, 2, 3], [1], [2, 4, 0]],
        hops=[2, 3, 1, 3],
        aligned=[[1], [2, 4], [5], [], [9]],
    )
    return annotations(meta, ids, ids + 1, 36), ids


def test_repeated_annotation_and_missing_source():
    panel, ids = cases()
    np.testing.assert_array_equal(panel.state(), [6, 2, 4, 2])
    np.testing.assert_array_equal(panel.valid, [False, False, False, True])
    out = panel.metrics(ids, (3, 6, 7))
    np.testing.assert_array_equal(out["words"][0], [6, 21, 28])
    np.testing.assert_allclose(
        out["fraction"], [[1, 1, 1], [1 / 3, 2 / 3, 2 / 3], [1, 1, 1], [1 / 3, 2 / 3, 2 / 3]]
    )
    assert out["complete"].sum() == 6
    wrong = ids.copy()
    wrong[1, 2] = wrong[1, 3]
    with pytest.raises(ValueError):
        panel.metrics(wrong, (3, 6, 7))


@pytest.mark.parametrize("seed", range(8))
def test_pooled_edition_and_paired_draws(seed):
    book = np.array([35, 35, 36, 37, 37, 37, 38])
    use = np.full(len(book), True, dtype=bool)
    rng = np.random.default_rng(seed)
    scores = {name: rng.random(len(book)) for name in ("blind", "pairs", "start", "feedback")}
    mean = means(book, use, scores)
    assert mean["works"] == 3
    assert mean["n"] == 7
    f = scores["blind"]
    assert mean["blind"] == pytest.approx((f[[0, 1, 3, 4, 5]].mean() + f[2] + f[6]) / 3)
    v = compare(book, use, scores, COMP, True, draws=500)
    for result in v:
        assert result["diff"] == pytest.approx(mean[result["left"]] - mean[result["right"]])
        assert result["primary"]
        assert result["adjusted_low"] <= result["low"] <= result["high"] <= result["adjusted_high"]
