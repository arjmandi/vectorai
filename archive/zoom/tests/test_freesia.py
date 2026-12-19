from types import SimpleNamespace

import numpy as np
import pytest

from src.freesia import MAX_NEW, batches, cut, message, parts, prepare
from src.guten import Shelf


def test_reassembly_and_addresses():
    s = Shelf.build(["It is possible.", "Or is it?"])
    assert parts(s, ((1, 5),), 4) == ("is possible.", "Or is")
    assert message("Q?", parts(s, ((1, 5),), 4)).count("[...]") == 1
    with pytest.raises(ValueError):
        parts(s, ((1, 5),), 3)
    with pytest.raises(ValueError):
        parts(s, ((0, 2), (2, 3)), 4)


def test_same_question_only():
    s = Shelf.build(["It is possible.", "Or is it?"])
    v = np.zeros((30, 1, 3, 2), int)
    v[::2, :, :] = [1, 5]
    v[1::2, :, :] = [0, 2]
    frame = dict(names=np.array(["k"]), pieces=np.ones((30, 1, 3), int), coords=v.reshape(-1, 2))
    t = SimpleNamespace(
        encode=lambda x, add_special_tokens: SimpleNamespace(ids=[ord(a) for a in x])
    )
    p = prepare(s, ["question"] * 30, [("a", frame), ("b", frame)], "a.k", t)
    assert len(p.ids) == 90 and p.lookup.size == 360
    assert (p.lookup[:, 0] == p.lookup[:, 1]).all()
    assert p.pieces[0, 0, 0] == 2 and p.size[0, 0, 1] == 4 and p.size[0, -2, 2] == 2
    assert (p.size[:, -1] == 0).all()
    assert len(p.key()) == 64
    parts = list(batches(p.ids, 20, 400))
    assert sorted(j for u in parts for j in u) == list(range(90))
    assert all(len(u) * max(len(p.ids[k]) for k in u) <= 400 for u in parts)


def test_cut():
    assert cut([0, 5, 4, 0, 1, 0, 0]) == (5, 4, 0, 1)
    assert len(cut([0] + [5] * MAX_NEW)) == MAX_NEW
    for v in ([0], [0, 2], [0, 2, 1, 2], [5, 1]):
        with pytest.raises(ValueError):
            cut(v)
