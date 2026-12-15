from itertools import product

import pytest

from src.follow import leaf
from src.redline import Map, offset


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ([], [], None),
        ([""], ["x", ""], None),
        ([" "], [" "], None),
        (["a"], ["a"], 0),
        (["a", "b"], ["a"], None),
        (["a", "b"], ["a", "B"], None),
        (["a"], ["a", "b"], None),
        (["a"], ["a", "a"], 1),
        (["a", "b"], ["a", "c", "b"], None),
        (["a"], [" a"], None),
        (["a"], ["", "a"], 1),
    ],
)
def test_exact_suffix(old, new, expected):
    assert offset(old, new) == expected


@pytest.mark.parametrize(
    "header",
    [
        "Editorial introduction.",
        "Correction. It was Kai.",
        "The next statement is false.",
        "A pilot born in 1932.",
    ],
)
def test_witness_is_literal_only(header):
    old = {"Editor": ("Edited by Al.",)}
    new = {"Editor": (header, *old["Editor"])}
    m = Map.from_versions(old, new)
    note = leaf("Editor", "editor", (0, 10, 12, "Al"))
    shown = m.proof(note)
    assert m.covered() and shown[1][0] == ("Editor", 1, 10, 12, "Al")
    assert shown[2] == (("Editor", 1),)
    # This operation has identical behavior even when the new header refutes Al.
    assert shown[0] == note[0]


@pytest.mark.parametrize("n,m,shift", list(product(range(1, 8), range(1, 6), range(4))))
def test_injection(n, m, shift):
    old = {"a": tuple(str(j) for j in range(n)), "b": tuple(str(j) for j in range(m))}
    new = {k: ("z",) * shift + v for k, v in old.items()}
    mapping = Map.from_versions(old, new)
    assert mapping.covered()
    area = [(k, i) for k, v in old.items() for i in range(len(v))]
    assert len(set(mapping.moved(area))) == n + m
    for (t, j), (key, b) in zip(area, mapping.moved(area), strict=True):
        assert key == t and old[t][j] == new[key][b]
    with pytest.raises(ValueError):
        mapping.line("a", n)
    with pytest.raises(ValueError):
        mapping.line("b", -1)


def test_refuse_an_incomplete_match():
    m = Map.from_versions({"g": ("Name X",)}, {"a": ("Name X",)})
    assert not m.covered()
    with pytest.raises(ValueError):
        m.proof(leaf("g", "child", (0, 5, 6, "X")))
    with pytest.raises(ValueError):
        m.proof(leaf("g", "child", (0, 5, 6, "Y")))


def test_casefolding_and_renumbering_do_not_commute():
    from src.two_sentences import metric

    a = {"Day": ("Day of May.",), "DAY": ("DAY in 2024.",)}
    b = {"Day": a["Day"], "DAY": ("Header.", *a["DAY"])}
    m = Map.from_versions(a, b)
    left, right = {("Day", 0)}, {("DAY", 0)}
    assert left != right and metric(left, right)[0] == 1
    assert metric(set(m.moved(left)), set(m.moved(right)))[0] == 0
