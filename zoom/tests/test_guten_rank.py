import numpy as np

from src.guten import Shelf
from src.guten_rank import BASE, DIRECT, JOINT, choose, credit, fuse, order, pack, rank, take


def test_ties():
    x = np.array([[1.0, -np.inf, 1.0, 2.0, -np.inf, 0.0]])
    np.testing.assert_array_equal(credit(x, 0), [[0.4, 0, 0.4, 1, 0, 0.25]])
    assert order(np.zeros_like(x)).tolist() == [[0, 1, 2, 3, 4, 5]]


def test_coverage():
    j = np.r_[np.zeros(60, dtype=int), np.arange(1, 31)]
    whole = np.arange(20)[None]
    parent = np.zeros((1, 31))
    local = np.zeros((1, 90))
    pick = choose(parent, local, whole, j)
    assert pick.tolist() == [list(range(13)) + list(range(60, 79))]
    assert pick.shape == (1, 32) and len(set(j[pick[0]])) == 20


def case(n=4):
    rng = np.random.default_rng(42)
    shelf = Shelf.build([" ".join(["a"] * s) for s in rng.integers(10, 350, size=50)])
    p, lens = len(shelf.ptr) - 1, len(shelf.parent)

    def f(j):
        return rng.random((n, j))

    bank = {
        k: rng.normal(size=(size, 20))
        for k, size in (("passage", p), ("child", lens), ("question", n))
    }
    terms = dict(
        small=f(lens),
        bm25=f(p),
        word=f(lens),
        alone=f(lens),
        peak=np.tile(shelf.left, (n, 1)),
        locus=np.tile(shelf.left, (n, 1)),
        **{"grid" + str(k): f(p) for k in (96, 16, 4)},
    )
    return shelf, terms, bank


def test_one_query_only():
    shelf, terms, bank = case()
    packed = rank(shelf, terms, bank)
    slim = pack(packed, shelf, terms)
    assert tuple(packed.labels()) == BASE
    for j in range(4):
        singles = {k: v[j : j + 1] for k, v in terms.items()}
        part = rank(shelf, singles, dict(bank, question=bank["question"][j : j + 1]))
        np.testing.assert_array_equal(part.shortlist, packed.shortlist[j : j + 1])
        np.testing.assert_array_equal(part.whole, packed.whole[j : j + 1])
        for k, arr in part.labels().items():
            np.testing.assert_array_equal(arr, packed.labels()[k][j : j + 1])
    assert np.all(
        take(packed.local["rank"], slim["ids"])[:, :-1]
        >= take(packed.local["rank"], slim["ids"])[:, 1:]
    )


def test_combination():
    shelf, z, bank = case()
    p = rank(shelf, z, bank)
    w = pack(p, shelf, z)
    obs = {k: np.full((4, 20 if k == "whole" else 32), -100.0) for k in DIRECT}
    obs["whole"][:, 2] = 0
    obs["modern"][:, -1] = 0
    t = fuse(w["fusion"], w["parent"], w["full"], obs)
    assert tuple(t) == JOINT
    for j in range(4):
        for k, arr in t.items():
            assert len(set(arr[j])) == 20
            if k in DIRECT:
                assert set(arr[j]).issubset(set(w["parent"][j]))
    np.testing.assert_array_equal(t["whole"][:, 0], p.whole[:, 2])
    np.testing.assert_array_equal(t["modern"][:, 0], w["parent"][:, -1])
