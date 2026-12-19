from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.fact_answer import Dictionary, Plan, date, statements
from src.fact_codec import Coordinates
from src.fact_history import Registry
from src.fact_lists import Field, candidates, deliver, eligible, operand, scores
from src.fact_metrics import Rubric, matching
from src.fact_queries import Frame
from src.fact_read import Request
from src.fact_subject import spelling
from src.fact_time import clock, expand, older

TERMS = Dictionary({}, {}, {"brasil": "BR", "brazil": "BR"})
EMPTY = Registry({}, {}, {})


def item(t, role="country", lines=("Brazil and France.",), named=True):
    return Request(t, lines, role, "A" + t, named, (), 2, 1, 0)


def form(template):
    return Frame(("A", "B"), 2, "country", "", 10, 0, template)


def slot(text, left=0, line=0):
    return (line, left, left + len(text), text)


def test_lifetimes():
    f = form("who lived longer, A or B?")
    pair = (
        item("A", lines=("5 May 1926", "25 December 2000")),
        item("B", lines=("1 May 1900", "12 June 1964")),
    )
    parts = expand(f, pair)
    assert operand(f, parts) == "duration"
    assert [a.role for a in parts] == ["date of birth", "date of death"] * 2
    q = tuple(slot(a.lines[j % 2], 0, j % 2) for j, a in enumerate(parts))
    result = deliver(f, parts, [(x,) for x in q], TERMS, EMPTY)
    assert result[0] == "A"
    assert len(result[1]) == len(result[2]) == len(result[3]) == 4
    assert older(parts, q, True) == "B"
    assert older(parts, (q[1], q[0], q[2], q[3])) == ""
    assert older(parts, (*q[:3], None)) == ""
    assert clock("15 February 2020") - clock("February 14, 2020") == 1
    assert clock("29 February 2019") is None
    assert clock("unknown") is None
    assert date("December 31, 1970") == date("1970-12-31")
    assert clock("340 BC") < clock("333 BC")


def test_intersection_and_binding():
    pair = (item("A"), item("B", lines=("Italy.", "Brasil")))
    f = form("are both from the same country?")
    one = ((slot("Brazil"), slot("France", 11)), (slot("Italy"),))
    q1 = deliver(f, pair, one, TERMS, EMPTY)
    assert q1[0] == "no" and len(q1[2]) == 2
    two = (one[0], (*one[1], slot("Brasil", line=1)))
    q2 = deliver(f, pair, two, TERMS, EMPTY, q1[2], True)
    assert q2[0] == "yes" and len(q2[2]) == 3 and len(q2[1]) == 4
    assert deliver(f, pair, (one[0], ()), TERMS, EMPTY)[0] == ""
    with pytest.raises(ValueError):
        deliver(f, pair, ((slot("Brazilly"),), one[1]), TERMS, EMPTY)


def test_counts():
    pair = (item("B", "director"), item("A", "director"))
    assert eligible(pair[0], "number")
    f = form("which film has more directors?")
    one = ((slot("Brazil"), slot("France", 11)), (slot("Brazil"),))
    assert deliver(f, pair, one, TERMS, EMPTY)[0] == "B"
    assert deliver(f, pair, one[::-1], TERMS, EMPTY)[0] == "A"


def test_binding_choices_and_overlap():
    a = item("B", lines=("Brasil Brazil Belgium",))
    atoms = tuple(
        slot(v, x) for v, x in [("Bras", 0), ("Brasil", 0), ("Brazil", 7), ("Belgium", 14)]
    )
    mat = np.array([[i, 0] for i in range(len(atoms))])
    f = Field(a, atoms, atoms[0], True, mat, 4)
    prob = [0.6, 0.9, 0.82, 0.59]
    assert f.choose(prob, TERMS, 0.5) == (atoms[1], atoms[3])
    assert f.choose(prob, TERMS, 0.7) == (atoms[1],)
    assert f.choose(prob, TERMS, 0.5, 1) == (atoms[0],)
    assert replace(f, plural=False).choose(prob, TERMS, 0.5, 16, True) == (atoms[0],)
    with pytest.raises(ValueError):
        f.choose(prob, TERMS, 0.5, 20)


def test_linked_operation():
    parts = (item("Film (1950)", "director", ("A.",)), item("Alice Bee", "country", named=False))
    quotes = (slot("A"), slot("Brazil"))
    plan = Plan.resolve(form("Where?"), parts, quotes)
    assert plan.rule == "word" and plan.apply(parts, quotes, TERMS) == "Brazil"
    names = tuple(s for s, r, o in statements(parts, quotes, TERMS))
    assert spelling("title", plan.rule, parts, quotes, names) == ("Film (1950)", "Alice Bee")
    assert spelling("follow", plan.rule, parts, quotes, names) == ("Film", "A")


@pytest.mark.parametrize("seed", range(121))
def test_proposals(seed):
    rng = np.random.default_rng(seed)
    n = 2 + seed % 46
    line = "A" * n
    a = item("film", "director", (line,))
    scores_ = rng.normal(size=(n, 2)).astype("f")
    loc = Coordinates(
        np.arange(n), np.ones(n, "i"), np.zeros(n, "i"), np.arange(n), np.arange(n) + 1
    )
    reader = SimpleNamespace(get=lambda h, r: (loc, scores_))
    f = candidates(a, reader, EMPTY, {}, "number")
    assert f.plural
    all_slots = sorted(
        [
            (float(scores_[i, 0]) + float(scores_[j, 1]), (0, i, j + 1, line[i : j + 1]))
            for i in range(n)
            for j in range(i, min(i + 30, n))
        ],
        reverse=True,
    )
    assert len(all_slots) == f.n
    assert f.choices == tuple(x for y, x in all_slots[:16])
    assert np.isfinite(f.rows).all()
    tr = SimpleNamespace(predict_proba=lambda x, thread_count: x[:, :2])
    s = scores(tr, [(f,), (), (f, f)])
    assert [len(row) for row in s] == [1, 0, 2]
    assert [len(r) for g in s for r in g] == [len(f.choices)] * 3


def test_overcount():
    raw = dict(
        answer="X",
        answer_id=None,
        evidences=[("A", "country", "Brazil"), ("B", "country", "France")],
        evidences_id=[(None, "country", "Q1"), (None, "country", "Q2")],
        supporting_facts=[],
    )
    judge = Rubric.load(raw, {"Q1": {"Brasil"}})
    grade, one = judge.triples([("A", "country", "Brazil"), ("A", "country", "Brasil")])
    assert grade[:2] == (1, 1) and one[:2] == (0, 0.5)
    assert matching([(1, 2), (1,), (1, 3)]) == 3
