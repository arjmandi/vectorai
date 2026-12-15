from pathlib import Path

import pytest

from experiments.fact_fixtures import CASES
from src.fact_card import credit, read
from src.fact_compact import Book, key


def test_reader():
    path = Path(__file__).resolve().parents[1] / "output" / "credits.vfi"
    with Book(path) as b:
        assert len(b.roles) == 34 and b.n == len(CASES)
        for tag, title, lines, role, w in CASES:
            doc = b.locate(key(title, lines))
            assert doc.title == title and doc.lines == lines
            model, grammar, both = read(doc, b.roles, role)
            assert both == (model if model == grammar else None)
            if w is None or tag in ("later correction", "multiple", "unfamiliar"):
                assert not both
            if both:
                j, x, y, s = both
                assert w == (j, s, lines[j][:y].count(s))
                assert lines[j][x:y] == s
            with pytest.raises(KeyError):
                read(doc, b.roles, "other")


def test_scope():
    assert credit("Rain", ("Rain was directed by Jo An.",), "director") == (0, 21, 26, "Jo An")
    for s in (
        "Rain was directed by Jo An and Sam Li.",
        "Rain was not directed by Jo An.",
        "Another Rain was directed by Jo An.",
        "Rain was directed by Jo An. Correction follows.",
        "Rumor has it that Rain was directed by Jo An.",
    ):
        assert credit("Rain", (s,), "director") is None
    assert credit("Rain", ("Rain was directed by Jo An.",), "publisher") is None
