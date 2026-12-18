import numpy as np
import pytest

from src.acacia_decision import names
from src.dogwood import MOVES, POLICY, READERS
from src.dogwood_pair import inspect, limits, paired, summary


def test_only_nested_hits_can_be_protected_and_all_questions_count():
    books = np.arange(2)
    span = (2, 30)
    p = dict(
        books=books,
        counts=np.ones((*span, 20), "i8"),
        sha=np.zeros((*span, 32), "u1"),
        choices=np.zeros((*span, 39, 3), "i"),
        words=np.zeros((*span, 39, 3), "i"),
        eligible=np.ones((*span, 20, 3), "i"),
        strict=np.ones((*span, 20, 3), "i"),
    )
    g = dict(
        books=books, hit=np.zeros((*span, 39, 3), bool), possible=np.ones((*span, 20, 3), bool)
    )
    primary = READERS.index(POLICY)
    g["hit"][1, 10, primary, 1:] = True
    assert len(limits(p, g)) == 60 and len(summary(p, g)) == 117
    assert all(r["n"] == 60 for r in summary(p, g))
    earlier = dict(
        books=books, hit=np.zeros((*span, 93, 3), bool), methods=np.array(names(11)), pick=11
    )
    past = (["x", "y.unprotected"], np.zeros((2, 2, 3), "i"))
    rows = paired(g, earlier, past)
    reg = [r for r in rows if r["against"] == "registered"]
    assert reg[1]["methods"] == 44 and reg[1]["mine"] == 1 and reg[1]["rival"] == 0
    assert sum(r["against"] == "own_anchor" for r in rows) == 5 * len(MOVES)
    g["hit"][0, 0, -1, :] = True
    with pytest.raises(ValueError):
        inspect(p, g)
