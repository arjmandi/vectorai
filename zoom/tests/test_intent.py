from types import SimpleNamespace

import pytest

from src.fact_answer import Dictionary
from src.fact_history import Registry
from src.fact_queries import SLOT, Forms
from src.follow import Saved, leaf, views
from src.intent import (
    alternatives,
    comparison_key,
    identify,
    lexical,
    resolve,
    sign,
    split_question,
)
from src.intent_live import alternative, compile_all, lookup, mode, query
from src.twowiki import Problem

DB = Registry({}, {}, {"Old Mill": [("The Big House", 2)]})
EXAMPLES = {
    f"who is the father of {SLOT} ?": {(2, "mother", "spouse"): 7},
    f"are both {SLOT} and {SLOT} from the same country?": {(2, "country of citizenship", ""): 5},
    f"who lived longer, {SLOT} or {SLOT} ?": {(2, "date of birth", ""): 6},
    f"was {SLOT} or {SLOT} born first?": {(2, "date of birth", ""): 2},
    f"which film came out first, {SLOT} or {SLOT} ?": {(2, "publication date", ""): 3},
    f"who is the father of the director of {SLOT} ?": {(2, "director", "father"): 3},
}
GRAMMAR = Forms({k: v.items() for k, v in EXAMPLES.items()})
READER = SimpleNamespace(
    router=SimpleNamespace(forms=GRAMMAR), registry=DB, dictionary=Dictionary({}, {}, {})
)


def book(question):
    return Problem(
        question,
        ("Old Mill", "McKinley (poet)", "Pia", "Ali"),
        (
            ("Home in Old Mill.",),
            ("James McKinley is a poet.",),
            ("Pia is a daughter of Ali.",),
            ("Ali is a man.",),
        ),
    )


@pytest.mark.parametrize(
    "q,role,subject",
    [
        ("Who is the father of X?", "father", "x"),
        ("Who made glass?", "", ""),
        ("What is the place of birth of X?", "place of birth", "x"),
        ("What is the country of origin of X?", "country of origin", "x"),
        ("Which company published Open?", "publisher", "open"),
        ("Which organisation evaluated a film?", "", ""),
        ("Who is the mother of the director of R?", "mother", "the director of r"),
    ],
)
def test_property(q, role, subject):
    assert split_question(q) == (role, subject)


def test_disambiguate_and_abstain():
    table = views(book(""))
    assert identify("Old Mill", table, DB) == "Old Mill"
    assert identify("The Big House", table, DB) == "Old Mill"
    assert identify("James McKinley", table, DB) == "McKinley (poet)"
    assert identify("McKinley", table, DB) == "McKinley (poet)"
    assert identify("the director of Old Mill", table, DB) == ""
    assert identify("McKinley", {**table, "McKinley (writer)": ("A cousin.",)}, DB) == ""
    assert identify("Old Town", {}, DB) == ""
    assert lexical("TÁR") == lexical("Tar")


def test_masks():
    assert not comparison_key(f"a question about {SLOT}")
    assert comparison_key(f"are both {SLOT} and {SLOT} from the same country?") == comparison_key(
        f"are {SLOT} and {SLOT} from different countries?"
    )
    assert comparison_key(f"which film came out first {SLOT} or {SLOT}") != comparison_key(
        f"which film was directed first {SLOT} or {SLOT}"
    )
    assert alternatives(GRAMMAR)


@pytest.mark.parametrize(
    "phrase,op",
    [
        ("who lived shorter", "shorter"),
        ("was Pe or Rex born earlier", "earlier"),
        ("was Pe or Rex born later", "later"),
        ("did they have the same age", "same"),
        ("did they have different origins", "different"),
        ("are both from different countries", "different"),
        ("who was born first out of A and B", "earlier"),
    ],
)
def test_meaning(phrase, op):
    assert sign(phrase) == op


@pytest.mark.parametrize(
    "q,op,n,first",
    [
        ("Who is the father of Pia?", "leaf", 1, "father"),
        ("Who is the father of the director of Old Mill?", "word", 2, "director"),
        ("Who is the director of the Big House?", "leaf", 1, "director"),
        ("Are Ali and Pia from different countries?", "different", 2, "country of citizenship"),
        ("Who lived shorter, Ali or Pia?", "shorter", 2, "date of birth"),
        ("Was Ali or Pia born later?", "later", 2, "date of birth"),
        ("Was Ali or Pia born first?", "earlier", 2, "date of birth"),
        ("Which movie came out later, Ali or Pia?", "later", 2, "publication date"),
        ("Do they have the same born dates?", "unknown", 0, ""),
    ],
)
def test_typed_queries(q, op, n, first):
    d = compile_all(READER, [book(q)])[0]
    assert (d.operation, d.frame.count, d.frame.left) == (op, n, first)
    if d.source == "known" and d.compare:
        assert not mode(d).compare


def test_reuse_parent():
    q = book("Who is the father of Pia?")
    d = resolve(q.question, views(q), GRAMMAR, DB)
    claim = leaf("Pia", "father", (0, 21, 24, "Ali"))
    old = Saved.from_answer(book("Who is her father?"), claim)
    for k in ("reuse", "single"):
        result, found = query(READER, [q], [d], [old], k)
        assert result == [claim] and found == [True]
    assert lookup(READER, q, d, old, "same") is None
    assert lookup(READER, q, d, Saved.from_answer(q, claim), "same") == claim
    assert alternative(READER, q, d) == (True, True)
    with pytest.raises(ValueError):
        query(READER, [q], [d], None, "reuse")
    with pytest.raises(ValueError):
        lookup(READER, q, d, old, "any")
