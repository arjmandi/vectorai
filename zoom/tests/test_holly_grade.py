from types import SimpleNamespace

import numpy as np
import pytest

from src.acacia_grade import pack
from src.holly_books import METHODS
from src.holly_grade import credit, paired, summary, verify


def offer():
    views = ((), ((1, 3),), ((1, 5),), ((7, 13),))
    shape = np.zeros((4, 6), "i")
    shape[:, 0] = [0, 2, 4, 6]
    return SimpleNamespace(views=views, shape=shape)


def test_lost_words_and_local_nonmonotonic_hits_are_rejected():
    o = offer()
    v = np.tile([0, 1, 2], (len(METHODS), 1))
    h = np.array([0, 1, 1, 0], bool)
    good = credit(o, v, h)
    assert not good["lost"].any() and good["hit"].sum() == 2 * len(METHODS)
    with pytest.raises(ValueError):
        credit(o, v, ~h)
    v[-1, 2] = 3
    with pytest.raises(ValueError):
        credit(o, v, h)
    v[-1, 2] = 2
    o.shape[1, 4] = 1
    with pytest.raises(ValueError):
        credit(o, v, h)


def test_every_screen_and_duplicate_tie_counts():
    o = offer()
    ids = np.tile([0, 1, 2], (len(METHODS), 1))
    ids[-1] = 0
    z = credit(o, ids, np.array([False, True, True, False]))
    d = verify(dict(books=np.arange(16), names=np.asarray(METHODS), **pack([pack([z] * 30)] * 16)))
    t = summary(d)
    assert len(t) == len(METHODS) * 3 and t[-1]["empty"] == 480 and t[-1]["missed"] == 480
    a = paired(d, (["strong"], np.full((16, 1, 3), 30)))
    one = [r for r in a if r["against"] == "same_law"]
    assert len(one) == 5 and all(r["lo"] == r["hi"] == 0 for r in one)
    assert any(r["against"] == "registered" and r["delta"] == -100 for r in a)
    d["audit"][0, 0, 0, 0, 0] = 49
    with pytest.raises(ValueError):
        verify(d)
