import numpy as np
import pytest

from src.argument_grade import addresses, clusters, exclude, grade, describe, paired, METHODS


def test_linked_groups():
    q = [
        "debate-a-more",
        "debate-a-next",
        "debate-b-one",
        "debate-b-two",
        "debate-c-one",
        "other-x",
    ]
    s = ["a", "b", "b", "c", "c", "e"]
    group = clusters(q, s)
    assert len(set(group)) == 2 and len(set(group[:-1])) == 1
    assert group[-1] != group[0]


def test_unique_removal():
    ids = np.array([[0, 1, 2, 3, 4], [1, 2, 3, 4, 0], [4, 2, 1, 0, 6], [1, 0, 2, 3, 4]])
    expected = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [4, 2, 1, 0], [1, 0, 3, 4]])
    np.testing.assert_array_equal(exclude(ids, np.array([0, 0, 8, 2])), expected)
    with pytest.raises(ValueError):
        exclude(ids * 0, np.array([0, 0, 8, 2]))


def test_full_case():
    docs = [f"d{x}-one" for x in range(10)]
    text = [str(x) for x in range(10)]
    q = docs[:3] + ["diff-one"]
    body = ["0", "1", "2", "2"]
    target = dict(zip(q, [docs[8], docs[7], "missing", docs[8]], strict=True))
    remove, gold, group, alias = addresses(docs, text, q, body, target)
    assert len(set(group)) == 3
    np.testing.assert_array_equal(alias, [False, False, False, True])
    np.testing.assert_array_equal(gold, [8, 7, -1, 8])
    a = np.array([[0, 1, 2, 3, 8], [6, 7, 2, 1, 4], [0, 2, 3, 1, 5], [0, 1, 2, 3, 4]])
    ranks = {k: a.copy() for k in METHODS}
    ranks["raw_packed"][0, -1] = 9
    ranks["six_adaptive"][-1, 0] = 8
    panel = grade(ranks, remove, gold)
    np.testing.assert_array_equal(panel["direct"]["hit4"], [True, True, False, False])
    record = describe(panel, gold, group, alias)
    assert record[0]["hits"] == 2 and record[0]["n"] == 4 and record[0]["missing"] == 1
    assert len(record) == 20
    rows = paired(panel, group, draws=500)
    assert len(rows) == 12 and rows[0]["estimate"] == pytest.approx(0.05)
    assert rows[2]["estimate"] == pytest.approx(-0.25)
    assert rows[5]["estimate"] == pytest.approx(0.25)
    assert rows[11]["estimate"] == pytest.approx(1 / 6)
    with pytest.raises(ValueError):
        addresses(docs, text, q, body, dict(target, **{q[0]: docs[0]}))
