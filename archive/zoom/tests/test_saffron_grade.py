import numpy as np

from src.saffron_grade import retained
from src.saffron_stats import rows


def test_promises_are_by_identity():
    base = np.array([[[0, 5], [8, 12]], [[0, 6], [8, 13]], [[0, 13], [-1, -1]]])
    b = base.copy()
    b[0] = [[2, 7], [8, 12]]
    b[1] = [[1, 7], [8, 13]]
    answer = retained(base, np.stack([base, b]), [(0, 1), (6, 7), (9, 10), (0, 0)])
    np.testing.assert_array_equal(answer, [[1, 1, 1], [0, 0, 1]])


def test_comparator_can_switch_width_and_bootstrap_winner():
    n = np.ones(4, dtype="i")
    x = np.array(
        [
            [[1, 1, 1], [1, 0, 0], [0, 1, 0]],
            [[1, 1, 1], [1, 0, 0], [0, 1, 0]],
            [[0, 1, 1], [0, 1, 0], [1, 0, 0]],
            [[1, 1, 1], [0, 0, 1], [0, 0, 1]],
        ]
    )
    out = rows("val", n, ["ours", "A", "B"], 240, x, {"ours": 0}, {"rival": [1, 2]}, "text")
    assert out[0]["leader"] == "A" and out[1]["leader"] == "B"
    assert out[3]["rival"] > out[4]["rival"]
    assert out[0]["lo"] < out[0]["delta"] < out[0]["hi"]
