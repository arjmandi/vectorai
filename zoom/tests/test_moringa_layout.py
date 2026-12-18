from types import SimpleNamespace

import numpy as np
import pytest

from src.caraway_scope import END
from src.kapok import Bank
from src.kapok_decide import choice
from src.kapok_learn import FAMILIES, MODEL_KEYS
from src.kapok_response import interior
from src.moringa import SCALE, distribution, masses
from src.moringa_layout import (
    CASES,
    FOCUS,
    METHODS,
    NAMES,
    SCHEDULE,
    STEPS,
    Inspector,
    apply,
    stop,
    validate,
)


def toy():
    bits = np.zeros(300, "u1")
    bits[9::10] = END
    p = SimpleNamespace(bits=bits, ids=np.arange(300) + 30)
    words = np.array([[[0, 10], [79, 82]], [[44, 56], [-1, -1]], [[0, 1], [195, 205]]])
    b = Bank(
        words,
        np.where(words < 0, -1, words + 30),
        np.array([2, 1, 2]),
        np.array([13, 12, 11]),
        None,
        np.array([1, 1, 2]),
    )
    v = np.repeat(np.array([[1.0], [0.0], [-1.0]]), len(MODEL_KEYS), axis=1)
    ids, scores = choice(v, np.array([0, len(v)]))
    rec = (ids[0], scores[0], v, interior(b, p), b.support)
    return p, b, rec


def test_inventory():
    assert (len(CASES), len(SCHEDULE), sum(STEPS), len(METHODS)) == (13, 41, 281, 348)
    assert len(set(NAMES)) == 348 and NAMES[FOCUS] == "moringa_complete_pinned_cross_17"
    assert sum(m.direct for m in METHODS) == 332
    assert all(m.direct for m in METHODS if not m.nested)


def test_all_parts_original():
    p, b, _ = toy()
    inspector = Inspector(b, p.ids)
    x = np.array([[[0, 10], [45, 83], [-1, -1]], [[0, 9], [45, 83], [-1, -1]]])
    assert inspector.visible(x).tolist() == [[True, False, False], [False, False, False]]
    b.orig[1, 0, 0] += 1
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        Inspector(b, p.ids)


def test_replay_and_selection():
    p, b, r = toy()
    winners = [i * 8 for i in range(len(FAMILIES))]
    d, t = apply(p, b, r, winners, np.zeros_like(r[1]))
    validate({k: v[None] for k, v in d.items()})
    assert len(t) == len(SCHEDULE) and (t > 0).all()
    assert d["locked"].sum() == 11 and not d["issued"].any()
    # Four separated runs are needed for all three answers at 48. Only three are legal.
    w = masses(distribution(r[2][:, 0])[0])
    assert d["value"][FOCUS].tolist() == [int(w[:2].sum()), SCALE, SCALE]
    assert d["value"][NAMES.index("moringa_complete_one_cross_17"), 0] < SCALE
    assert stop(SimpleNamespace(gap=np.array([SCALE // 1000 + 1, SCALE // 1000, 0]))) == 1
