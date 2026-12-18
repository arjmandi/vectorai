import numpy as np

from src.jonquil_grade import CONFIGS, summarize, table2, visible
from src.lilac import Input


def test_identical_questions_with_different_answers_require_literal_difference():
    q = [
        Input("The sky was green. The tree fell.", "Did the tree fall?"),
        Input("The sky was green. The tree did not fall.", "Did the tree fall?"),
    ]
    codes = np.array([[[0, 1, 3, 3], [0, 2, 3, 3]], [[0, 1, 3, 3], [0, 1, 3, 3]]])
    assert visible(q, codes, ["yes", "no"]).tolist() == [
        [False, False, True, True],
        [False, True, True, True],
    ]
    assert visible(q, codes, ["yes", "yes"]).all()


def test_gaining_a_witness_is_distinct_from_changing_answer():
    assert table2(np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1])).tolist() == [0, 1, 2, 3]
    x = np.zeros((1, len(CONFIGS), 4, 4, 4), int)
    x[0, 3, 1, 1] = [3, 5, 4, 7]
    d = [
        r
        for r in summarize("demo", x)
        if r["display"] == "group"
        and r["reader"] == "joint"
        and r["evidence"] == "gained"
        and r["width"] == 48
    ]
    assert len(d) == 1 and (d[0]["earlier"], d[0]["now"], d[0]["net"], d[0]["n"]) == (11, 12, 1, 19)
