from types import SimpleNamespace

import numpy as np

from src.caraway_scope import boundaries
from src.nutmeg import RULES, Structure
from src.nutmeg_grade import analyze, bounds, pack


def test_gain_from_an_adjacent_block_and_cluster_replay():
    words = ("only " + "same " * 210 + "row").split()
    ids = np.arange(len(words))
    p = SimpleNamespace(
        w=words,
        ids=ids,
        bits=boundaries(words, ids),
        a=np.array([0, 5]),
        b=np.array([5, len(ids)]),
        cs=np.array([[0, 5, 1], [5, len(ids), 1]]),
    )
    s = Structure.make(p)
    unit = (((21, 24),),)
    support = (((19, 32),),)
    y = bounds(s.guards, (unit, support, support, unit, unit, ()))
    assert y[1, 0].tolist() == [False, False, True] and y[5, 0].all()
    assert not y[:, -1].any()
    old = dict(
        head=np.ones((4, 4), "i"),
        flags=np.asarray([True, False, False, True]),
        groups=np.array([0, 0, 1, 2]),
    )
    d = pack("eval", old, np.stack([y, y, y, y]))
    table, contrasts = analyze(d, "eval", draws=31)
    (row,) = [
        r
        for r in contrasts
        if r["guard"] == RULES[5] and r["measure"] == "text" and r["width"] == "48"
    ]
    assert row["points"] == row["lo"] == 100 and row["titles"] == 3
    assert len(table) == 21 and len(contrasts) == 144
    assert len(d["familiar"]) == len(d["other"]) == 2
