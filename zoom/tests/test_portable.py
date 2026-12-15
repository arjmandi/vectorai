from unittest.mock import patch

import pytest

from experiments.portable import ARMS, build, chapters, lookup, score, summaries
from experiments.portable import test_views as check_views


def tiny():
    a = "Every book has a page. An apple is on the page.\n\n"
    b = "A child is drawing. A page is missing."
    ab = len(a.split())
    n = len((a + b).split())
    return dict(text=a + b, title="Art", chapters=[(0, ab), (ab, n)])


def test_portable():
    raw = tiny()
    refs = {"book": ["Missing page."], "chapters": [["apple"], ["drawing", "child"]]}
    with patch("src.story_compile.CatBoostRegressor", side_effect=AssertionError):
        left, cat, row = build(raw, "source")
        right, other, off = build(raw, "initial")
    assert chapters(left) == [1, 2]
    assert 0 < row["iterations"] and off["iterations"] == 0
    assert row["predictors"] == off["predictors"] == 0
    assert left.text == right.text and left.rates != right.rates
    for trim in (0, 24):
        _, answers = lookup(cat, refs["chapters"], trim)
        assert answers == [1, 2, 2]
        assert lookup(other, refs["chapters"], trim)[1] == answers
    for book in (left, right):
        panes = check_views(book, refs)
        assert len(panes) == 9
        assert all(w["words"] <= w["cap"] for w in panes)
    assert score("word!", [("word",)]) == 1
    with pytest.raises(ValueError):
        build(raw, "other")


def test_weighting():
    rows = []
    for arm in ARMS:
        for i in [1, 2, 3]:
            for _ in range(i):
                rows.append(
                    dict(
                        axis="lookup",
                        level=0,
                        book=i,
                        arm=arm,
                        score=int(arm == "source" and i == 1),
                        blank=0,
                    )
                )
    table = summaries(rows)
    assert len(table) == 3
    assert table[0]["score"] == 1 / 3
    assert table[0]["source_gain"] == 0
    assert table[2]["source_gain"] == 1 / 3
    assert table[2]["books"] == 3
