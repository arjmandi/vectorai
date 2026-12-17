import pytest

from src.squadshifts import normalize, prepare


def page(s, *questions):
    return dict(
        context=s,
        qas=[
            dict(id=k, question=q, answers=[dict(text=s[0], answer_start=0)]) for k, q in questions
        ],
    )


def entries():
    return [
        dict(title="A", paragraphs=[page("North", ("a", " Where? "), ("b", "WHO Now?"))]),
        dict(
            title="B",
            paragraphs=[page("North", ("c", "Why?")), page("South", ("d", " who   NOW?"))],
        ),
    ]


def test_history_and_merging():
    previous = {"where?"}
    known = set()
    data, row = prepare(entries(), previous, known, True)
    assert data.docs == ["North", "South"] and set(previous) == {"where?", "who now?", "why?"}
    assert row["n"] == 2 and row["distinct"] == 3 and row["prior"] == 1
    assert row["repeated_sources"] == 1 and row["repeated"] == 1
    assert row["ambiguous_strings"] == 1
    assert {normalize(k) for k in data.queries} == {"who now?", "why?"}
    for ref, position in zip(data.refs, data.labels, strict=True):
        assert ref[0] == data.docs[position][0]
    assert list(data.cluster) == list(data.labels)
    with pytest.raises(ValueError):
        prepare(entries(), set(), known, False)
    with pytest.raises(ValueError):
        prepare(entries(), previous, set(), False)


def test_integrity():
    a = entries()
    a[0]["paragraphs"][0]["qas"][0]["answers"][0]["answer_start"] = 1
    with pytest.raises(ValueError):
        prepare(a, set(), set(), False)
    a = entries()
    a[0]["paragraphs"][0]["qas"][0]["id"] = "b"
    with pytest.raises(ValueError):
        prepare(a, set(), set(), False)
