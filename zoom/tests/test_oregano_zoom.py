from types import SimpleNamespace

import numpy as np

from src.caraway_labels import Mark, Truth
from src.caraway_scope import END
from src.lupine_answer import COLUMNS
from src.oregano_display import MENU, NAMES, PRIMARY
from src.oregano_place import pack
from src.oregano_zoom import position, targets


def test_support_cannot_come_from_a_different_reference():
    t = Truth.from_marks([Mark(0, (0, 20), ((2, 4), (12, 14))), Mark(1, (24, 37), ((27, 28),))], 1)
    runs = pack([[[(2, 4), (12, 13)], [(2, 4), (12, 14), (24, 26)], [(0, 20)]]])
    text, support, both = targets(runs, t, np.arange(38))
    assert text.tolist() == [[False, True, True]]
    assert support.tolist() == both.tolist() == [[False, False, True]]
    # Both long labels are visible separately. Only the matching annotation earns joint credit.
    t = Truth.from_marks([Mark(0, (0, 20), ((2, 4), (12, 14))), Mark(1, (24, 37), None)], 1)
    runs = pack([[[(2, 4), (24, 37)], [(2, 4), (12, 14), (24, 37)], [(0, 20), (24, 37)]]])
    text, support, both = targets(runs, t, np.arange(38))
    assert text.tolist() == [[False, True, True]] and support.all()
    assert both.tolist() == [[False, False, True]]


def test_pointer_must_be_named_visible_and_correct():
    n = len(NAMES)
    ids = np.arange(100)
    bits = np.zeros(100, "u1")
    bits[-1] = END
    p = SimpleNamespace(ids=ids, bits=bits)
    word = np.full((1, 16, 6, 2), -1, "i")
    word[0, 0, 0] = [1, 2]
    word[0, 8, 0] = [2, 4]
    reader = dict(
        columns=COLUMNS,
        sizes=(word[:, :, :, 0] >= 0).sum(2),
        word=word,
        source=word.copy(),
        scores=np.zeros((1, 16, 2)),
    )
    t = Truth.from_marks([Mark(0, (0, 20), ((2, 4),))], 1)
    x = pack([[[(0, 8)], [(0, 15)], [(0, 40)]]] * n)
    q = np.tile([1, 1, 0, 0, 0, 0], (2, 4, 1))
    q[:, 1, 1] = 0
    x[len(MENU) : 2 * len(MENU), 0, 0] = [9, 15]
    threshold = np.zeros((16, 2))
    r, fees = position(p, t, (x, q, None), reader, threshold, 0)
    assert r[0, PRIMARY].all() and r[-1, PRIMARY].all()
    assert r[-2, 0].all() and not r[-1, 0].any()
    assert not r[-2, len(MENU), 0] and fees[PRIMARY, 0, 0] == 8
    threshold[8, 0] = 1
    r, _ = position(p, t, (x, q, None), reader, threshold, 0)
    assert r[3, PRIMARY].all() and not r[4:, PRIMARY].any()
