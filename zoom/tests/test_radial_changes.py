import numpy as np

from experiments.radial_changes import compare


def test_tied_totals_are_not_tied_events():
    names = [("a", "before"), ("b", "next")]
    hits = np.array([[[[0, 1, 1], [0, 0, 1]]], [[[0, 0, 1], [0, 1, 1]]]], bool)
    res = compare(names, names[1], hits, np.array([[1, 1], [0, 2], [2, 0]]))
    assert len(res) == 8 and res[3]["gained"] == res[3]["lost"] == 1
    assert res[1]["points"] == 0 and res[1]["low"] < 0 < res[1]["high"]
    assert res[7]["lost"] == res[7]["gained"] == 0
