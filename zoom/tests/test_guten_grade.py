import numpy as np

from experiments.guten_grade import review
from experiments.guten_marks import Mark, positions
from src.guten import Shelf
from src.guten_subject import Subject


def test_physical_quotations():
    d = Shelf.build(["First " + "word " * 109 + "last.", "Next " + "token " * 249 + "end."])
    marks = [
        Mark("first word", 0),
        Mark("last. next", 0),
        Mark("token token", 1),
        Mark("token   end.", 1),
        Mark("word last.", -1),
        Mark("", -1),
    ]
    t = Subject(d.n, tuple(positions(d, m) for m in marks))
    starts = np.broadcast_to([[0, 0, 0], [90, 90, 90]], (len(marks), 2, 3))
    scores, rec = review(d, marks, t, starts)
    assert rec["unique"] == rec["widths"] == 6 * 2 * 3
    assert (rec["source"], rec["normalized"], rec["absent"], rec["multiple"]) == (2, 3, 3, 1)
    assert np.array_equal(
        scores["hits"][:, 0], [[1, 1, 1], [0, 0, 0], [0, 0, 1], [0, 0, 0], [0, 1, 1], [0, 0, 0]]
    )
    assert not scores["origin"][-1].any()
    assert scores["origin"][0, 0].all()
    assert scores["length"].tolist() == [2, -1, 2, -1, 2, -1]


def test_short_display_can_disappear_only_on_independent_track():
    d = Shelf.build(["target " + "word " * 299])
    marks = [Mark("target", 0)]
    task = Subject(d.n, tuple(positions(d, m) for m in marks))
    a, b = review(d, marks, task, np.array([[[0, 18, 18], [0, 0, 0], [0, 0, 0]]]))
    assert b["unique"] == 5 and b["widths"] == 9
    assert a["hits"][0, 0].tolist() == [True, False, False]
