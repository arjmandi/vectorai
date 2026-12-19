"""Source transpositions, ambiguity and grouping without any external data."""

import numpy as np
import pytest
from counter_data import cost, packs
from counter_source import geometry, replace_two
from counter_summary import cap
from qa_data import Source


class Tiny:
    def __init__(self):
        self.table = {}
        self.inverse = {}

    def encode(self, text, add_special_tokens=False):
        import re

        chunks = re.findall(r"\d{4}|.", text, flags=re.S)
        ids = [self.table.setdefault(s, len(self.table) + 4) for s in chunks]
        self.inverse.update(zip(ids, chunks, strict=True))
        return type("Encoding", (), dict(ids=ids))

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.inverse[i] for i in ids)


def test_date_geometry():
    tok = Tiny()
    text = "Before 1975, the first shop opened in 1966 and closed in 1969."
    j = text.index("1966")
    q = dict(
        qid="a",
        question="When did it open?",
        answers=["1966"],
        detected_answers=[dict(text="1966", char_spans=[[j, j + 3]])],
    )
    a, b, info = geometry(tok, text, [q])
    assert (
        a.text == text
        and b.text == "Before 1975, the first shop opened in 1969 and closed in 1966."
    )
    assert b.question_rows[0]["answers"] == ["1969"] and a.question_rows[0]["answers"] == ["1966"]
    np.testing.assert_array_equal(np.sort(a.ids), np.sort(b.ids))
    assert len(info["indices"]) == 2 and replace_two(b.text, info["a"], info["b"]) == text
    with pytest.raises(ValueError):
        replace_two(text, j, j + 2)
    assert geometry(tok, text, [dict(q, question="Was it 1966?")]) == "ineligible_answers"
    assert geometry(tok, "In 1966.", [q]) == "no_competitor"


def test_identical_questions():
    def q(i):
        return dict(question="When?", spans=[(i, i + 1)])

    obs = [(q(2), q(4)), (q(2), q(2)), (q(2), q(4)), (q(7), q(4))]
    assert cap(obs) == dict(total=4, prompts=1, conflicts=1, possible=2)


def test_component_placement():
    def source(n):
        return (Source("", np.zeros(n), [], ""), None, None)

    parts = [[source(181), source(200)], [source(320)], [source(250)], [source(140)], [source(21)]]
    result = packs(parts)
    assert all(cost(g) <= 582 for g in result)
    assert sum(map(len, result)) == 6
    assert any({181, 200} <= {len(t[0].ids) for t in group} for group in result)
    with pytest.raises(ValueError):
        packs([[source(581)]])
