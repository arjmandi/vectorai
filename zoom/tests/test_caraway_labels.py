import numpy as np

from src.caraway_labels import (
    Mark,
    Truth,
    accepted,
    annotation,
    ceilings,
    literal,
    quality,
    recalled,
    targets,
    visible_gold,
)
from src.caraway_scope import Scope, boundaries


def test_independent_threshold_and_no():
    blank = Mark(-1, None, None)
    a = Mark(0, (0, 4), None)
    b = Mark(1, (6, 10), 0)
    c = Mark(0, (0, 4), ((1, 2),))
    t = Truth.from_marks([a, b, blank, blank, blank], 2)
    assert t.long == ((0, 4), (6, 10)) and not t.short
    u = Truth.from_marks([b, c, blank, blank, blank], 2)
    assert accepted(0, u.short) == (1, 1, 1, 1)
    assert accepted(1, u.short) == (1, 1, 0, 0)
    assert accepted(None, ()) == (0, 0, 0, 1)
    assert accepted(None, u.short) == (1, 0, 0, 0)
    assert accepted(0, ()) == (0, 1, 0, 0)
    assert len(u.text) == 1 and u.eligible()["short_disagree"] == 1


def test_dont_mix_annotators():
    a = Mark(0, (1, 6), ((1, 2), (4, 6)))
    b = Mark(1, (8, 14), ((9, 10), (10, 11)))
    t = Truth.from_marks([a, b], 2)
    ids = np.arange(20)
    g = visible_gold(t, ids)
    assert not quality([(1, 2), (10, 11)], g)["text"]
    assert quality([(9, 11)], g)["text"]
    assert quality([(1, 6)], g)["both"]
    assert quality([(1, 3), (4, 6)], g)["context"] == 0.8
    cs = np.array([[1, 4, 0], [4, 6, 0], [1, 6, 1], [9, 11, 0], [8, 14, 1]])
    x, y = targets(t, cs, ids)
    assert x.tolist() == [False, False, True, False, True]
    assert y.tolist() == [False, False, True, True, True]
    v = np.array([[0, 1, 3, 4, -1], [2, 1, -1, -1, -1]])
    assert recalled(v, x, (1, 3, 5)).tolist() == [[False, False, True], [True, True, True]]
    assert recalled(v, y, (1, 3, 5)).tolist() == [[False, True, True], [True, True, True]]


def test_split_blank_and_ceiling():
    ids = np.array([1, 1, 3, 6])
    assert literal(ids, [(0, 1)]) is None
    assert literal(ids, [(0, 2)]) == ((1, 2),)
    t = Truth.from_marks([Mark(0, (0, 20), ((0, 1),))], 1)
    assert not quality([(0, 3)], visible_gold(t, ids))["text"]
    t = Truth.from_marks([Mark(0, (0, 50), ((1, 2), (46, 48)))], 1)
    ids = np.arange(60)
    s = Scope.make(boundaries(["not"] + ["never"] * 59, ids))
    c = ceilings(t, ids, s)
    assert c["text_raw_48"] and not c["text_cue_48"]
    assert not c["long_raw_48"] and c["both_cue_112"]


def test_canonical_set():
    ann = dict(
        long_answer=[dict(candidate_index=0, start_token=1, end_token=10)],
        yes_no_answer=[-1],
        short_answers=[dict(start_token=[5, 2, 2], end_token=[6, 3, 3])],
    )
    assert annotation(ann, 0, [(1, 10, 1)]) == Mark(0, (1, 10), ((2, 3), (5, 6)))
