import numpy as np

from src.lobelia_grade import conflicts, pairs
from src.lobelia_grade import tests as comparisons


def test_separate_intersections_and_unsupported():
    y = np.array([0, 1, 1, 1, 0, 2, -1])
    keys = [3, 3, 3, 1, 0, 0, 1]
    units = {0: {0: 0, 2: 1}, 1: {0: 2, 2: 3}, 2: {0: 4, 1: 5, 3: 6}}
    assert conflicts(keys, y, units) == [3, 3, 2, 3, 2, 1, 1, 1]
    arms = ("ordinary", "grouped", "exchange", "localized", "moved")
    pool = comparisons(arms, 2264)
    assert len(pool[0][3]) == 2263 and all(i not in others for _, i, _, others, _ in pool)


def test_exchange_direction_is_necessary_but_insufficient():
    raw = [
        dict(
            PassageID=i // 2,
            QuestionID=i // 2,
            PassageEditID=2 * (i % 2),
            sentence2="Can this happen?",
            label=v,
        )
        for i, v in enumerate(["yes", "don't know", "yes", "no", "no", "other"])
    ]
    scores = np.array([[4, 0, 1], [1, 0, 4], [4, 0, 0], [2, 0, 0], [0, 2, 1], [2, 1, 0]], "f")
    d = pairs(raw, np.tile(scores[:, None, None, :], (1, 4, 1, 1)))
    assert np.array_equal(d["pop"].sum(0), [3, 1, 1, 1])
    assert d["pairs"].sum(0)[0, 0].tolist() == [[1, 2, 2], [1, 1, 1], [0, 1, 0], [0, 0, 1]]
