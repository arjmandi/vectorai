from dataclasses import fields

import pytest

from experiments.fable_data import RequestSet, fitting, pair, same, seal, sections, splits


def test_labeled_unit_keeps_both_parts():
    v = [dict(section=x, text=str(i)) for i, x in enumerate((1, 2, 2, 3))]
    assert sections(v) == ["0", "1\n\n2", "3"]
    with pytest.raises(ValueError):
        sections(v + v)
    with pytest.raises(ValueError):
        sections(v[1:])


def item(mark="1, 3"):
    return dict(
        cor_section=mark,
        question="Where did the boat stop?",
        answer1="river",
        answer4="bank",
        attribute1="setting",
        **{"local-or-sum": "local", "ex-or-im1": "explicit"},
    )


@pytest.mark.parametrize("s", ["0", "4", "1, 1", "", "2:4"])
def test_marks(s):
    with pytest.raises(ValueError):
        pair([item(s)], 3, False)


def test_interface():
    q, grade = pair([item("3,1")], 3, False)
    assert q == ["Where did the boat stop?"]
    assert grade[0]["evidence"] == [0, 2] and len(grade[0]["refs"]) == 2
    assert len(pair([item()], 3, True)[1][0]["refs"]) == 1
    assert {f.name for f in fields(RequestSet)} == {"sections", "queries"}
    with pytest.raises(ValueError, match="Training only"):
        fitting({"split": "val"})


def test_normalized_counts():
    assert same("What… now?") == same("WHAT  Now!")
    count = splits([("one", 3, ["a", "b", "a!"]), ("two", 4, ["A"])])
    assert sorted(map(len, count.values())) == [1, 2]


def test_lock(tmp_path):
    p = tmp_path / "1.input"
    x = seal(p, {"a": "text"})
    assert seal(p, {"a": "text"}) == x
    with pytest.raises(ValueError):
        seal(p, {"a": "new"})
