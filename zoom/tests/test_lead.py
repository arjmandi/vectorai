from itertools import product

import numpy as np
import pytest

from experiments.lead_fit import Pool, choose, grid, metric
from experiments.lead_grade import actual, compare, fields, identity
from experiments.lead_run import requests
from src.lead import (
    WIDTH,
    Penalty,
    Proposal,
    cues,
    literal,
    logits,
    prepare,
    resolve,
    signature,
    starts,
)
from src.twowiki import Problem

TITLE = "Marble Hill"
SOURCE = ("Marble Hill is a book.", "It was edited by Ren.")
QUOTED = ("Ren", ((TITLE, 1, 17, 20, "Ren"),), ((TITLE, 1),), ((TITLE, "editor", "Ren"),), "leaf")
KEY = {TITLE: {"MarbleHillisabook.ItwaseditedbyRen.": {}}}


class Literal:
    def predict(self, x, **kw):
        assert kw == dict(prediction_type="RawFormulaVal", thread_count=1)
        return x[:, 5] * 4.0


def test_full_answer_on_suffix():
    book = {TITLE: ("Text.", *SOURCE)}
    p = Proposal(book, (1,))
    reply = p.verify(QUOTED)
    assert reply[1][0][1] == 2 and reply[1][0][2:] == (17, 20, "Ren")
    assert reply[2] == ((TITLE, 2),)
    assert reply[0] == "Ren" and book[TITLE][2][17:20] == "Ren"
    assert p.inputs("who?") == dict(
        question="who?", context=((TITLE, SOURCE),), supporting_facts=[]
    )
    bad = Proposal({TITLE: ("prelude", SOURCE[0], "Different author")}, (1,))
    with pytest.raises(ValueError):
        bad.verify(QUOTED)


@pytest.mark.parametrize("order", range(4))
def test_official_counts(order):
    key = SOURCE
    songs = ("Foreign",) * order + key
    winner = resolve(TITLE, songs, KEY, 0)
    assert signature(TITLE, songs, KEY) == order
    assert winner == dict(signature=order, combined=order, content=0, literal=order)
    assert resolve(TITLE, songs, {}, order)["combined"] == order
    assert resolve(TITLE, songs, KEY, order)["combined"] == order
    q = Problem("Who wrote this?", (TITLE, "X"), (songs, ("X is a place.",)))
    both = list(prepare([q], Literal(), KEY, Penalty(1.0, 0.1)))[0]
    assert all(choice.offsets == (order, 0) for choice in both.values())
    assert len(requests([q], [both], "flow")) == 1
    assert len(requests([q], [both], "local")) == 1


def test_prevent_matched_cut():
    assert (
        signature(
            TITLE,
            ("Short", *SOURCE),
            {TITLE: {"ShortMarbleHillisabook.ItwaseditedbyRen.": {}, **KEY[TITLE]}},
        )
        == 0
    )
    assert signature(TITLE, ("Short", *SOURCE), {}) is None
    assert signature(TITLE, ("Short", *SOURCE), {TITLE: {"Short": {}}}) is None
    assert signature(TITLE, ("Short", " ".join(SOURCE)), KEY) == 1
    assert signature(TITLE, ("Short", " ".join(SOURCE) + "x"), KEY) is None
    assert signature(TITLE, ("Notes",) * 4 + SOURCE, KEY) is None
    assert literal("Marble Hill (book)", SOURCE) == 0


@pytest.mark.parametrize(
    "line",
    [
        "Correction. Kai edited the book.",
        "Updated attribution, Kai.",
        "Ren was replaced by Kai.",
        "This statement was incorrect.",
    ],
)
def test_explicit_correction(line):
    lines = (line, *SOURCE)
    assert list(starts(lines)) == [0]
    assert signature(TITLE, lines, KEY) == 0
    assert set(resolve(TITLE, lines, KEY, 0).values()) == {0}
    assert literal(TITLE, lines) == 0
    with pytest.raises(ValueError):
        Proposal({TITLE: lines}, (1,))
    with pytest.raises(ValueError):
        resolve(TITLE, lines, KEY, 1)


def test_checks_cannot_establish_truth():
    # A legitimate change can look exactly like a short introduction.
    lines = ("Kai is now the sole editor, despite the credit below.", *SOURCE)
    q = Problem("Who is the current editor?", (TITLE,), (lines,))
    plan = list(prepare([q], Literal(), KEY, Penalty(0.2, 0.2)))[0]["combined"]
    assert plan.offsets == (1,)
    assert plan.verify(QUOTED)[0] == "Ren"


@pytest.mark.parametrize("args", [(0, -1), (-1, 2), (np.inf, 0), (0, np.nan)])
def test_bad_price(args):
    with pytest.raises(ValueError):
        Penalty(*args)


def test_empty():
    assert literal("", ()) == 0
    assert np.isneginf(logits(Literal(), [("X", ())])).all()
    assert Penalty(0.0, 0.0).decide([-np.inf] * 4) == 0
    assert all(np.isfinite(cues("", "")))
    assert Proposal({"X": ()}, (0,)).verify(("", (), (), (), "unknown"))[0] == ""
    with pytest.raises(ValueError):
        Penalty(0.0, 0.0).decide([np.nan] * 4)


@pytest.mark.parametrize("values", list(product(range(-1, 2), repeat=4)))
def test_price_equal(values):
    for skip in [0, 1, 3]:
        p = Penalty(skip, 0.5)
        score = np.asarray(values) - skip * (np.arange(4) > 0) - np.arange(4) * 0.5
        assert p.decide(values) == np.argmax(score)


def test_train():
    titles = [("One", ("One A", "A")), ("One B", ("One B",)), ("Two", ("Two C",))]
    p = Pool(titles)
    assert p.sample(0, True) == 1
    assert all(p.sample(i, r) != i for i in range(3) for r in (False, True))
    assert len(list(p.validation())) == WIDTH * 3
    assert sum(y for x, y in p.rows()) == 3
    assert len(list(p.rows())) == 10
    scores = np.eye(4) * 10
    c = choose(grid(scores))
    assert c["skip"] == 0 and c["unit"] == 0 and c["false_clean"] == 0
    assert choose(grid(np.tile([-np.inf, 1, 1, 1], (4, 1)))) is None
    assert metric([0, 1, 2, 3])["mean"] == 1


def test_pairing_grade():
    a = dict(_id=12, question="test", answer="yes")
    identity([a], [a])
    with pytest.raises(ValueError):
        identity([a], [dict(a, answer="no")])
    np.testing.assert_array_equal(
        actual({"Y": ("b",), "Z": ("b",)}, {"Z": ("a", "b"), "Y": ("b",)}), [1, 0]
    )
    x = fields(["x", "a"], ["a", "a"], [[0], [1]], [[0], [2]], np.array([[0, 1], [1, 1]]))
    assert x["stable"].tolist() == [False, True]
    assert x["restored"].tolist() == [True, False]


def test_statistics():
    x = np.arange(4)
    d = dict(combined=x, signature=x, content=x, local=x - 0.05, literal=x)
    rows = compare({"changed": x - 0.1, "clean": x}, d, d, x >= 2, x // 2)
    assert sum(r["primary"] for r in rows) == 6
    assert all(abs(r["delta"] - r["lower"]) < 1e-10 for r in rows)
    assert rows[4]["delta"] == pytest.approx(0.05)
