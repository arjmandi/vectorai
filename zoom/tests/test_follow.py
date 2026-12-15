from dataclasses import replace

import numpy as np
import pytest

from src.fact_answer import Dictionary
from src.fact_history import Registry
from src.fact_queries import SLOT, Forms, Frame
from src.follow import Saved, auxiliary_frame, leaf, locations, recall, version, views
from src.follow_live import settle
from src.follow_query import NAMES, Query, anchors, compile_query, single
from src.twowiki import Problem

DB = Dictionary({}, {}, {})
HISTORY = Registry({}, {}, {})
EMPTY = Forms({})


def book(question="Who directed Wide Water?"):
    return Problem(question, ("Wide Water", "Kal"), (("By Kal and Mo.",), ("Kal is from Iowa.",)))


@pytest.mark.parametrize("role", NAMES)
def test_direct_vocabulary(role):
    # Every explicitly supported property has an unambiguous canonical wording.
    phrase = {"educated at": "educated at", "has part": "has part"}.get(role, role)
    assert single(f"the {phrase} of {SLOT}") == role


@pytest.mark.parametrize(
    "word,expect",
    [
        ("who directed", "director"),
        ("what is the country of origin of", "country of origin"),
        ("who is the father of", "father"),
        ("what is the date of birth of", "date of birth"),
        ("what is the name of the sibling of", "sibling"),
        ("who composed", "composer"),
        ("who was the producer of", "producer"),
        ("who published", "publisher"),
        ("which school was the director of", ""),
        ("who is the father's father of", ""),
        ("who is the mother of the director of", ""),
        ("who was the father's roommate of", ""),
        ("who is the younger sibling of", ""),
        ("when was the father of", ""),
    ],
)
def test_stop_position(word, expect):
    assert single(word + " " + SLOT) == expect


def test_partial_token_and_version():
    x, y = anchors("Is Watermark a company?", ["Water"])
    assert not y and "watermark" in x
    q = book()
    assert version(q) == version(replace(q, question="A different question"))
    assert version(q) != version(replace(q, sentences=(("By Kal", " and Mo."), q.sentences[1])))


def test_compile_leaf_and_reuse_only_if_same():
    q = book()
    item = compile_query(q.question, views(q), EMPTY)
    assert item.leaf and item.frame.left == "director"
    reply = leaf("Wide Water", "director", (0, 3, 6, "Kal"))
    paid = Saved.decode(Saved.from_answer(q, reply).encode())
    assert recall(q, item, paid, DB, HISTORY) == reply
    assert auxiliary_frame(item).right
    other = replace(q, question="Who composed Wide Water?")
    change = compile_query(other.question, views(other), EMPTY)
    assert recall(other, change, paid, DB, HISTORY) is None
    newer = replace(q, sentences=(("By Mo instead.",), q.sentences[1]))
    assert recall(newer, item, paid, DB, HISTORY) is None
    with pytest.raises(ValueError):
        locations(reply, views(newer))
    with pytest.raises(ValueError):
        Saved.decode(b"short")
    with pytest.raises(ValueError):
        locations((reply[0], reply[1], [], [], reply[-1]), views(q))


def test_paid_claims_do_not_request_an_encoder():
    q = book()
    item = compile_query(q.question, views(q), EMPTY)
    claimed = leaf("Wide Water", "director", (0, 3, 6, "Kal"))
    assert settle(None, [q], [item], [claimed]) == [claimed]


@pytest.mark.parametrize("seed", range(200))
@pytest.mark.parametrize("op", ["earlier", "later", "same", "different", "more", "fewer"])
def test_query_on_two_recorded_values(seed, op):
    rng = np.random.default_rng(seed)
    x, y = map(str, rng.integers(1400, 2200, size=2))
    role = "date of birth"
    q = Problem("query", ("Milo", "Zora"), ((x,), (y,)))
    f = Frame(("Milo", "Zora"), 2, role, "", 1, 0, "same")
    entry = [
        "old",
        [("Milo", 0, 0, 4, x), ("Zora", 0, 0, 4, y)],
        [("Milo", 0), ("Zora", 0)],
        [("Milo", role, x), ("Zora", role, y)],
        "same",
    ]
    saved = Saved.from_answer(q, entry)
    which = Query(f, op, "query", "opposite")
    reply = recall(q, which, saved, DB, HISTORY)
    expected = {
        "same": "yes" if x == y else "no",
        "different": "no" if x == y else "yes",
        "earlier": "Milo" if x <= y else "Zora",
        "later": "Milo" if x >= y else "Zora",
        "more": "Milo",
        "fewer": "Milo",
    }
    assert reply[0] == expected[op]
    assert recall(q, which, saved, DB, HISTORY, True) is None
    stale = replace(which, frame=replace(f, left="publication date"))
    assert recall(q, stale, saved, DB, HISTORY) is None
