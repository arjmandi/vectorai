from types import SimpleNamespace

import numpy as np
import pytest

from src.caraway_labels import Mark
from src.caraway_scope import END
from src.kapok import Bank
from src.kapok_decide import choice
from src.kapok_learn import FAMILIES, MODEL_KEYS
from src.kapok_response import interior
from src.moringa_grade import CHECKPOINTS, position, summary_trace, trace
from src.moringa_layout import FOCUS, apply
from src.moringa_panel import BEGIN, align, groups, summed


def test_repeated_rows_and_fault():
    x = np.array([[1, 2], [3, 4], [1, 2], [1, 2]], "i2")
    y = np.array([[9], [6], [1], [2]])
    ix = [1, 3, 2, 0]
    want = align(x, x, y)
    assert np.array_equal(want, align(x, x[ix], y[ix]))
    assert want[1, 0] == 6 and sorted(want[:, 0]) == [1, 2, 6, 9]
    wrong = x.copy()
    wrong[2, 0] = 2
    with pytest.raises(ValueError):
        align(x, wrong, y)
    z = summed(np.array([0, 1, 1, 0]), [x, y])
    assert z.tolist() == [[2, 4, 11], [4, 6, 7]]


def test_comparison_sets():
    x = np.arange(BEGIN)
    rivals = groups(dict(direct=x < 2046, matched=x < 1243))
    assert len(rivals["direct"]) == 2378
    for v in rivals.values():
        assert len(v) and BEGIN + FOCUS not in v and len(set(v)) == len(v)
    assert len(rivals["all_other"]) == 3145


def test_constant_list_with_and_without_name():
    bits = np.zeros(280, "u1")
    bits[9::10] = END
    p = SimpleNamespace(bits=bits, ids=np.arange(len(bits)) + 100)
    units = np.array([[[1, 4], [75, 78]], [[156, 158], [249, 250]]])
    b = Bank(units, units + 100, np.array([2, 2]), np.array([6, 3]), None, np.array([1, 1]))
    x = np.repeat(np.array([[2.0], [-1.0]]), len(MODEL_KEYS), axis=1)
    ids, score = choice(x, np.array([0, 2]))
    r = (ids[0], score[0], x, interior(b, p), b.support)
    winners = [i * 8 for i in range(len(FAMILIES))]
    gold = ((101, 104), (175, 178))
    support = (101, 178)
    t = SimpleNamespace(
        marks=(Mark(1, support, gold),), long=(support,), short=(gold,), text=(gold,)
    )
    for issue in (False, True):
        cut = np.full_like(score[0], -10.0 if issue else 0.0)
        d, _ = apply(p, b, r, winners, cut)
        v, c, m, tr = position(p, b, r, d, t, winners, cut)
        assert v[0, FOCUS].all() and v[3, FOCUS].all() and m
        assert (v[4:, FOCUS] == issue).all() and not v[2, FOCUS, 0]
        assert c[FOCUS, :, 2].sum() == 0 and tr[5].all()
    z = trace({k: v[None] for k, v in d.items()})
    rows = summary_trace("toy", z)
    assert len(rows) == len(CHECKPOINTS)
    assert all(r["max_gap"] == r["gap"] and 1 <= r["sweeps"] <= 17 for r in rows)
