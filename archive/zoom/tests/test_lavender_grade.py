import numpy as np

from src.lavender_grade import changes, record


def test_a_switch_can_be_wrong_at_both_ends():
    d = [
        dict(
            PassageID=i,
            QuestionID=i,
            PassageEditID=j,
            sentence2=str(i),
            label=("no" if j == 2 else "yes"),
        )
        for i in range(5)
        for j in range(4)
    ]
    v = np.tile([1, 1, 0, 1], (5, 1)).reshape(20, 1, 1).repeat(4, axis=1)
    rows = changes(d, v, {"r": 0})
    name = [x for x in rows if x["width"] == 224 and x["edit"] == "scope" and x["should_change"]][0]
    assert name["changed"] == 5 and name["correct"] == 0 and name["right_change_only"] == 5


def test_new_rival_each_width_and_draw():
    x = np.array(
        [
            [[1.0, 0.0, 0.0], [8.0, 3.0, 5.0], [6.0, 5.0, 4.0], [1.0, 0.0, 1.0]],
            [[1.0, 1.0, 0.0], [6.0, 7.0, 6.0], [5.0, 0.0, 3.0], [4.0, 5.0, 9.0]],
            [[0.0, 0.0, 0.0], [4.0, 1.0, 0.0], [3.0, 5.0, 4.0], [3.0, 2.0, 1.0]],
        ]
    )
    best = x[:, :, 1:].max(2)
    rows = record(
        "m",
        "r",
        "g",
        list("mjp"),
        x,
        0,
        1 + x[0, :, 1:].argmax(1),
        best,
        [1, 2],
        np.ones(4),
        2,
        False,
    )
    assert rows[-1]["delta"] == 0 and rows[-2]["delta"] == 4 / 3
    assert np.isclose(rows[-1]["lo"], np.quantile([-5, -2], 0.025))
