import numpy as np
import pytest

from experiments.bearings_grade import FIELDS, contrast, intervals, quality
from experiments.bearings_lists import validate_order
from experiments.bearings_select import hits
from experiments.hop_eval import Evidence
from src.bearings import DIRECT


def test_address_scores():
    docs = ["x"] * 48
    y = dict(
        hops=[1, 2, 4],
        target=[[0], [1, 2], [3, 4, 5, 6]],
        aligned=[[0], [2], [4], [1, 2], [6], [9], [47]],
    )
    y["strict"] = y["aligned"]
    m = Evidence(dict(docs=docs), y)
    order = np.tile(np.arange(32, dtype=np.uint16), (3, 1))
    result = quality(m, order)
    assert result.shape == (3, len(FIELDS))
    np.testing.assert_array_equal(
        result[:, :5], [[1, 1, 1, 1, 1], [0, 1, 1, 1, 1], [0, 1, 0, 0.5, 0]]
    )
    np.testing.assert_array_equal(result[:, 5:], np.tile([3, 8, 32], (3, 1)))
    np.testing.assert_array_equal(hits(order, [{10}, {0, 1}, {33}]), [11, 1, 999])
    order[2, -1] = 0
    with pytest.raises(ValueError):
        validate_order(order, 3, 48)


def test_same_question_scores():
    d = np.arange(60).reshape(10, 6) % 2
    z = intervals([4, 6], d, draws=425)
    np.testing.assert_allclose(z, np.broadcast_to(d[0, :, None], (6, 4)))
    with pytest.raises(ValueError):
        intervals([5, 6], d, draws=10)


def test_strata():
    z = intervals([2, 4, 2], np.array([[0, 1]] * 2 + [[1, 0]] * 4 + [[0, 1]] * 2), draws=750)
    np.testing.assert_allclose(z, 0.5)


def test_multiple():
    choices = {"native": "n", "expanded": "e", "tied": "t", "maximum": "m"}
    fixed = {k: np.ones((12, len(FIELDS))) for k in [*choices.values(), DIRECT, "pooled"]}
    fixed["m"][:] = 0
    fixed["pooled"][3:] = 0
    result = contrast(choices, fixed, [6, 6])
    assert len(result) == 8 and result[-1]["correction"] == 8
    assert result[0]["wins"] == 9 and result[4]["upper"] == 0 and result[-1]["lower"] == 1
