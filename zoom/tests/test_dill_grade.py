from types import SimpleNamespace

import numpy as np

from src.dill import Source
from src.dill_grade import one, reply
from src.guten import Shelf


def test_repeated_types_and_controls():
    g = reply(list("mmmnt"), set("m"), list("mmtnnn"), 5, False, True)
    np.testing.assert_allclose(g, [8 / 11, 4 / 6, 0, 0, 5, 5, 0, 1, 2])
    assert not reply([], set(), [], 0, False, False)[2]


def test_visual_retention_is_separate_from_focus_movement():
    src = Source.make(Shelf.build(["No rain fell. Then we left."]), str.split)
    views = ((((0, 3),),), (((0, 6),),), (((3, 6),),))
    case = SimpleNamespace(graph=SimpleNamespace(levels=views, widths=(1, 1, 1)))
    loc = np.broadcast_to(np.array([[0, 3], [3, 6], [3, 6]])[:, None, :], (3, 72, 2))
    t, o, peak, extra = one(
        src, case, ["we"], ["No", "rain"], [(0, 2, 0)], loc, np.array([[0, 1, 2]])
    )
    assert t[1, 0, 3] == 0 and o[1, -1] == 1 and peak[1, -1] == 1
    assert (extra[0, 0, 0, :3] == [0, 1, 1]).all() and (extra[0, 1, 0] == 0).all()
