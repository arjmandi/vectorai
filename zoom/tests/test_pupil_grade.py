import numpy as np

from experiments.pupil_grade import contrasts, fidelity


def test_repeated_passage():
    groups = np.array([0, 0, 1])
    x = np.arange(21.0).reshape(3, 7)
    v = {"guard": x, "posterior": x - 1, "hard": x / 2}
    rows = contrasts(v, groups, reps=1000)
    assert rows[0]["low"] == rows[0]["high"] == rows[0]["difference"] == 1.0
    assert rows[2]["passages"] == 2
    assert rows[2]["difference"] == 3.5
    assert rows[2]["low"] == 1.75
    assert rows[2]["high"] == 7.0
    assert fidelity(v, {"all": groups == 0})[0]["worst"] == 3.5
