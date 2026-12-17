from collections import Counter

from src.freesia_pairs import SIDES, TYPES, cases, parse


def test_evidence_has_same_bag_but_answer_must_change():
    assert all(len(s.split()) == 8 for s in SIDES)
    data = list(cases())
    assert len(data) == 864
    for a, b in data:
        assert a.question == b.question and a.target != b.target
        assert Counter(a.request().split()) == Counter(b.request().split())
        for d in (a, b):
            assert parse(d.question, d.passage) == d.target
    for k in TYPES:
        first = [x for x, y in data if x.kind == k and x.level == 0]
        if k == "binary":
            assert sum(v.target == "yes" for v in first) == 36
        if k == "place":
            assert all(" not " not in v.passage for v in first)
        else:
            assert all(v.passage.count(" not ") == 1 for v in first)
