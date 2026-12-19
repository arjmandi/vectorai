import numpy as np
import pytest

from src.grid_limit import KINDS
from src.grid_limit_score import correct, credits, labels, masks, summaries, tally, validate
from src.response_audit import BOOKS, SOURCES, WRITE
from src.response_display import methods


def test_each_question_keeps_its_own_label_and_both_addresses():
    gold = np.eye(2, 7, dtype=bool)
    choices = np.broadcast_to([3, 5, 6], (4, 2, 2, 3)).copy()
    choices[3, 1, 1, 0] = 1
    choices[2, 0, 1, 0] = 0
    masks0 = np.zeros((4, 2, 7), bool)
    masks0[:, :, -3:] = True
    masks0[1, 0, 0] = True
    masks0[2, 1, 1] = True
    hit, bound, n = correct(choices, masks0, gold)
    assert hit.shape == (2, 2, 4) and hit.sum() == 1 and hit[1, 1, 3]
    assert bound.sum() == 2 and bound[0, 1, 0] and bound[1, 0, 1]
    assert n.sum() == 26
    choices[0, 1, 1, :] = 1
    with pytest.raises(ValueError):
        correct(choices, masks0, gold)


def mock():
    owner = np.repeat(BOOKS, [120, 89, 77, 120])
    hops = np.ones_like(owner)
    hops[::4] = 4
    hops[1:12:4] = 4
    old = dict(
        book=owner,
        hops=hops,
        labels=[v.name() for v in methods()],
        fields=["any3"],
        values=np.zeros((406, 226, 1), bool),
    )
    hit = np.zeros((406, 4, 2, 535), bool)
    hit[0, 1, 0, labels().index("draw4")] = True
    hit[1, 1, 0, labels().index("grid101")] = True
    bound = np.zeros((406, 4, 2, 2), bool)
    bound[0, 0, 1, 0] = True
    bound[2, 1, 1, 1] = True
    a = dict(
        book=owner,
        hops=hops,
        names=labels(),
        writers=SOURCES,
        addresses=WRITE,
        families=KINDS,
        hit=hit,
        bound=bound,
        count=3 + bound,
        hidden=np.zeros(406, bool),
    )
    return a, old


def test_more_actions_than_questions_and_bound_is_a_superset():
    a, old = mock()
    assert validate(a, old) == 184
    assert len(set(labels())) == 535 and len(list(tally(a))) == 1070
    assert len(masks(a)) == 2
    g = {k: (u.shape[1], int(m.sum()), int(b.sum())) for k, u, m, b in credits(a)}
    assert g["prior"] == (184, 0, 0)
    assert g["draw_all"] == (2136, 1, 1)
    assert g["all_with_direct"] == (4280, 2, 3)
    r = next(r for r in summaries(a) if r["choices"] == "all_with_direct")
    assert r["unresolved"] == 1 and r["fixed_best"] == 1
    a["hit"][10, 2, 1, labels().index("grid257")] = True
    with pytest.raises(ValueError):
        validate(a, old)
