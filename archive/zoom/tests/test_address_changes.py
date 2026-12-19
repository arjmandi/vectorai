import numpy as np
import pytest

from src.address_changes import compare, mapped, prefixes


@pytest.mark.parametrize("seed", range(125))
def test_permutations(seed):
    rng = np.random.default_rng(seed)
    q = rng.random((4, 40)).argsort(axis=1)
    pick = rng.random((4, 3, 40)) < 0.25
    r = rng.permutation(40)
    expected = mapped(q, pick)
    moved = mapped(q[:, r], pick[:, :, r])
    stats = compare(expected, moved)
    assert stats["n"] == 4 and stats["views"] == 12
    assert stats["changed"] == stats["changed_views"] == 0 and stats["overlap"] == 1.0
    assert stats["retained"] == pick.sum()
    other = mapped(q[:, r], pick)
    stats = compare(expected, other)
    assert stats["old"] + stats["new"] - 2 * stats["retained"] == stats["added"] + stats["lost"]
    for row in prefixes(q, q[:, r]):
        k = row["k"]
        assert row["ordered"] >= row["changed"]
        assert row["retained"] == sum(len(set(a[:k]) & set(a[r][:k])) for a in q)


def test_partial_and_empty():
    a = [[{1, 2}, {1, 2, 3}], [set(), {4}]]
    b = [[{1, 2}, {1, 2, 3}], [set(), {5, 6}]]
    r = compare(a, b)
    assert r["changed"] == r["changed_views"] == 1
    assert r["lost"] == 1 and r["added"] == 2
    assert r["overlap"] == 0.75
    with pytest.raises(ValueError):
        mapped(np.array([[1, 1]]), np.ones((1, 1, 2), bool))
    with pytest.raises(ValueError):
        compare(a, b[:1])
