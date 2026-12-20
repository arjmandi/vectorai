"""Only predicted bridges enter later questions. Source offsets stay in the grader."""

from types import SimpleNamespace

import numpy as np
import pytest
from hop_grade import prompts, result, support
from hop_inventory import document
from hop_prompts import expand, respond
from hop_split import Groups


class Tok:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(
            ids=[ord(a) for a in text], offsets=[(i, i + 1) for i in range(len(text))]
        )

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))


def example():
    row = dict(
        question="Who directed the actor?",
        answer="Val",
        paragraphs=[
            dict(idx=0, title="The film", paragraph_text="The actor was Ada."),
            dict(idx=1, title="Directors", paragraph_text="Val directed Ada."),
            dict(idx=2, title="Another play", paragraph_text="Another Val."),
        ],
        question_decomposition=[
            dict(question="The film >> performer", answer="Ada", paragraph_support_idx=0),
            dict(question="Who directed #1?", answer="Val", paragraph_support_idx=1),
        ],
    )
    tok = Tok()
    ids = np.array(tok.encode(document(row)).ids)
    return row, tok, ids


def test_questions():
    row, tok, ids = example()
    qs = prompts(row)
    received = []

    def query(t, x, questions):
        received.extend(questions)
        return [[0, 3]]

    respond(tok, ids, qs, query)
    assert received == ["Who directed the actor?", "Who performs The film?", "Who directed The?"]
    assert expand("#2 >> member of", ["Red", "Blue"]) == "What is Blue a member of?"
    with pytest.raises(ValueError):
        expand("#1", [])


def test_wrong_role_evidence():
    row, tok, ids = example()
    truth = support(tok, ids, row)
    coords = [x["exact"][0] for x in truth]
    orig = result(tok, ids, ids, coords, truth)
    assert orig["steps"] == 2 and orig["whole_chain"] == orig["original"] == 1
    change = ids.copy()
    change[coords[-1][1] + 1] = ord("m")
    partial = result(tok, ids, change, coords, truth)
    assert partial["steps"] == 1 and partial["original"] == partial["chain"] == 0
    assert partial["trace"][0]["exact"] == 1
    distractor = document(row).rindex("Val")
    coords[0] = (distractor, distractor + 3)
    bad = result(tok, ids, ids, coords, truth)
    assert bad["chain"] == 1 and not bad["original"] and bad["trace"][0]["exact"]


def test_components():
    groups = Groups()
    groups.include(7, [("step", 20), ("step", 21)])
    groups.include(4, [("step", 22)])
    groups.include(6, [("step", 20), ("step", 22)])
    groups.include(5, [("word", 22)])
    assert groups.root(6) == groups.root(7) == 4
    assert groups.root(5) == 5
