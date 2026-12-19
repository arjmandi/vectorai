import numpy as np
import pytest
from test_neighbor import sample

from src.native import extension
from src.neighbor import FIRST, RULES, SCHEDULES, SLICE, Plan, score, trace
from src.neighbor_live import BILL, FORMS, buy, winner


@pytest.mark.parametrize("m", range(3))
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("kind", ["default", "tie", "absent"])
def test_online_interactions(m, form, kind):
    args, r, q, full, cheap = sample(124, tie=kind == "tie", marker=kind != "absent")
    ids = cheap[:234]
    ref = trace(r, ids, q)
    q.reader = extension("neighbor_live").Record(*args)
    assert q.reader.size() == r.size()
    plans = [
        Plan(RULES[m], u, z, t)
        for u, z in SCHEDULES[::3]
        for t in ((0, 1, 3, 7, 90) if m == 2 else (0, 1, 123, 9054, 65536))
    ]
    ranks, costs = score(ref, plans)
    for i, plan in enumerate(plans):
        values = ref.point(m, plan.t)[0]
        for j, k in enumerate(FIRST):
            hit = buy(ids[:k], q, plan, j, form)
            np.testing.assert_array_equal(hit.ids, ranks[i, SLICE[j]])
            np.testing.assert_array_equal(hit.cost, costs[i, j, list(BILL)])
            order = np.array([np.flatnonzero(ids == g)[0] for g in hit.ids])
            np.testing.assert_array_equal(hit.scores, values[order])
            assert np.all(hit.scores <= full[hit.ids])


def test_table_order():
    args, *_ = sample()
    u = extension("neighbor_live").Record(*args)
    v = extension("last").Signs(*args)
    rng = np.random.default_rng(515)
    for _ in range(5):
        a = rng.standard_normal((24, 32)).astype("f")
        np.testing.assert_array_equal(u.lookup(a, 8), v.lookup(a, 8))
    with pytest.raises(ValueError):
        u.lookup(a, 4)


def test_online_bounds():
    args, r, q, _, cheap = sample()
    q.reader = extension("neighbor_live").Record(*args)
    p = Plan("band", 0, 8, 2)
    with pytest.raises(ValueError):
        buy(cheap[:3], q, p, 0, 1)
    with pytest.raises(ValueError):
        buy(np.zeros(22, "i"), q, p, 0, 1)
    with pytest.raises(ValueError):
        buy(np.full(22, -1, "i"), q, p, 0, 1)
    with pytest.raises(ValueError):
        buy(cheap[:22], q, p, 0, 3)


def test_rehearsal_selection():
    rows = [
        dict(book=1, index=2, form=f, repeat=i, seconds=t)
        for f, t in enumerate((0.07, 0.03, 0.05))
        for i in (0, 1)
    ]
    assert winner(rows, 2)["form"] == 1
    with pytest.raises(ValueError):
        winner(rows[:-1], 2)
