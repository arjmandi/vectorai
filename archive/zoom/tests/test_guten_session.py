import numpy as np
import pytest

from src.guten import Shelf
from src.guten_acquire import Quote, Reader, calls, fixed
from src.guten_clauses import all_cells
from src.guten_clauses import inputs as geometry
from src.guten_display import encode
from src.guten_estimate import join_outputs
from src.guten_session import (
    ALL,
    BASE,
    PARALLEL,
    PRIMARY,
    STATIC,
    Session,
    observe,
    ordinary,
    prior,
)
from tests.test_guten_bank import Fake
from tests.test_guten_display import panel
from tests.test_guten_features import inputs


class Model(Fake):
    def location(self, k, x):
        return join_outputs(super().location(k, x))


def start():
    shelf = Shelf.build([" ".join(["garden. turn to it now"] * 28)] * 16)
    q = ["good day", "garden", "How close?"]
    data = inputs()
    plan = {
        k: v
        for k, v in data.items()
        if not k.startswith("reply_") and k not in ("coords", "other", "starts")
    }
    return Model(), shelf, geometry(shelf), q, data, plan


def signal(data, i, j):
    return {
        k.removeprefix("reply_"): data[k][i, j][:, None]
        for k in ("reply_margin", "reply_raw", "coords", "other", "starts")
    }


def test_only_submitted_pairs():
    m, shelf, g, q, data, plan = start()
    i, j = np.array([0, 0, 1, 1, 2]), np.array([3, 5, 21, 0, 15])
    z, n, _ = panel()
    assert n == shelf.n
    a, b, c = observe(m, g, q, plan, i, j, signal(data, i, j))
    assert np.array_equal(a, 0.5 * (z["read_middle"][i, j] + z["read_rank"][i, j]))
    assert np.array_equal(b, z["shape_reply_extent"][i, j])
    assert np.array_equal(c, z["shape_reply_mass"][i, j])


def test_ordinary_prefixes():
    m, s, g, q, data, plan = start()
    z, n, b = panel()
    expected = encode(z, n, b)
    for k in BASE:
        if k == "initial":
            reply = None
        else:
            reply = signal(data, *all_cells((3, int(k[4:]))))
        y = ordinary(m, g, q, plan, s.n, k, reply)
        id = expected.methods.index(k)
        assert np.array_equal([a.x for a in y], expected.starts[:, id])
        assert np.array_equal([a.gain for a in y], expected.gain[:, id])


def test_both_interleaved_schedules_and_static():
    m, s, g, q, data, plan = start()
    z, n, _ = panel()
    baseline = []
    for i in range(len(q)):
        quote = Quote.from_bank(z, i, n)
        p = quote.problem("cap2")
        a = calls(p, Reader(z, i))
        answers = {k: b for k, b, _ in fixed(quote, p, lambda i=i, z=z: Reader(z, i))}
        answers["choose_cap2"] = a.answer
        baseline.append((answers, a.order))
    scores = prior(m, plan)
    sessions = {}
    for method in (ALL, PRIMARY, PARALLEL, *STATIC):
        r = Session.begin(method, plan, n, scores, 2)
        sessions[method] = r
        while True:
            i, j = r.choose()
            if not len(i):
                break
            a = observe(m, g, q, plan, i, j, signal(data, i, j))
            r.add(i, j, *a)
            if method in (ALL, *STATIC):
                break
        y = r.complete(m, g, q, plan)
        k = method if method in STATIC else "choose_cap2"
        assert all(u.same(b[k]) for (b, _), u in zip(baseline, y, strict=True))
        if method == PRIMARY:
            for j, b in enumerate(baseline):
                active = np.array(b[1], int)
                assert np.array_equal(r.history[j, active], 1 + np.arange(len(active)))
        if method in (PRIMARY, PARALLEL):
            bill = r.audit(sessions[ALL])
            assert bill["different"] == bill["scores"] == bill["displays"] == 0


def test_repeated_answer_invalid():
    m, s, g, q, data, plan = start()
    r = Session.begin(ALL, plan, s.n, prior(m, plan), 2)
    i, j = r.choose()
    a = observe(m, g, q, plan, i, j, signal(data, i, j))
    r.add(i, j, *a)
    with pytest.raises(ValueError):
        r.add(i, j, *a)
