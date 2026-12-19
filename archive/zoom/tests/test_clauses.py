import numpy as np
import pytest
from sklearn.metrics import average_precision_score, f1_score

from src.clause_bert import Combine, Work, pieces, windows
from src.clause_data import Answers, Book, batches, pack_row, stack
from src.clause_metric import classify, evaluate, initial, pr


@pytest.mark.parametrize("seed", range(47))
def test_official_precision(seed):
    g = np.random.default_rng(seed)
    n = g.integers(1, 270)
    y = g.random(n) < 0.2
    y[g.integers(n)] = True
    x = g.integers(-23, 17, n)
    ap, r = pr(y, x)
    assert ap == pytest.approx(average_precision_score(y, x))
    stop = max(c for c in set(x) if (x[y] >= c).sum() * 5 >= 4 * y.sum())
    assert r == pytest.approx(y[x >= stop].mean())


@pytest.mark.parametrize("seed", range(35))
def test_packing_order(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 50))
    row = slice(2, n + 2)
    ids = [list(500 + g.integers(0, 20, int(g.integers(0, 120)))) for _ in range(n + 2)]
    ids[2] = []
    for rev in (True, False):
        packed = pack_row(ids, row, rev, cap=180)
        assert [j for x in packed for j in x.spans] == list(range(2, n + 2))
        permutation = []
        for group in batches(packed, 240, g):
            x, i, prev, tail, pool, c = stack(group)
            assert x.size <= 240
            assert np.all(x.ravel()[tail] == 102)
            assert c.sum() == len(pool)
            assert np.array_equal(prev, [k > 0 for h in group for k in range(len(h.spans))])
            for j, p in zip(i, np.split(pool, c.cumsum()[:-1]), strict=True):
                assert x.ravel()[p].tolist() == (ids[j] or [102])
            permutation.extend(i.tolist())
        assert sorted(permutation) == list(range(2, n + 2))


@pytest.mark.parametrize("seed", range(60))
def test_all_markers_represented(seed):
    g = np.random.default_rng(seed)
    n = g.integers(72, 380)
    ix = sorted(g.choice(n, g.integers(1, 70), replace=False))
    capacity = 64
    runs = list(windows(n, ix, capacity, 13))
    assert len(runs) <= len(ix)
    for start, end in runs:
        assert 0 <= start < end <= n and end - start <= capacity
    for a, b in zip(ix, [*ix[1:], n], strict=True):
        assert any(start <= a and end >= min(b, a + capacity) for start, end in runs)


def test_loader_conventions():
    words, ids = pieces("one  twothree\nby", [(0, 3), (4, 8), (8, 13)])
    assert words == ["one", "two", "three", "\nby"]
    assert ids == {0: [0, 1], 2: [2]}
    with pytest.raises(ValueError):
        list(windows(55, [], 22, 5))
    with pytest.raises(ValueError):
        pack_row([], slice(0, 0), cap=700)
    assert np.isnan(pr([False], [4.0])[0])
    with pytest.raises(ValueError):
        pr([False], [np.nan])


def test_combiner_uses_all_positions():
    a = Combine(1, 2, 1)
    w = [Work([0, 1], 1, 0, 0, [(1, 0)]), Work([2, 3], 0, 0, 0, [(0, 0), (1, 1)])]
    a.add(w[:1], np.array([[1.0, 0.0, 0.0]]), np.array([[0.4, 0.4]]))
    with pytest.raises(ValueError):
        a.finish()
    a.add(w[1:], np.array([[0.0, 0.0, 1.0]]), np.array([[0.8, 0.0]]))
    s, p = a.finish()
    assert np.allclose(p, [[[0.5, 0, 0.5]]])
    assert np.allclose(s, [[0.6], [0.0]])


def test_macro_labels_and_unsupported():
    y = np.array([[0, 1, 1], [0, 2, 0], [1, 1, 0]])
    h = np.array([[2, 1, 0], [1, 1, 0], [1, 1, 1]])
    m = classify(y, h)
    assert m["e"] == pytest.approx(
        np.mean([f1_score(a == 1, b == 1) for a, b in zip(y.T, h.T, strict=True)])
    )
    assert m["c"] == 0 and m["c_topics"] == 1 and m["c_count"] == 1
    assert m["acc"] == pytest.approx((h == y).mean())
    with pytest.raises(ValueError):
        classify(y, np.full_like(y, 4))


def test_annotated_only_differs_from_all():
    section = (
        "there;",
        "exCEPTIONS apply",
        "somewhat subject to this",
        "carpetbut",
        " ",
        "two steps",
    )
    b = Book("test", ("x", "y"), (), (3, 4), (), section, np.array([0, 3, 6]))
    assert b.words.tolist() == [1, 2, 4, 1, 1, 2]
    assert b.cues.tolist() == [False, True, True, False, False, False]
    with pytest.raises(ValueError):
        b.marks()
    y = Answers(
        np.array([[0, 1], [2, 0]]), np.array([[0, 0], [0, 1], [0, 0], [0, 0], [1, 0], [0, 0]], bool)
    )
    v = np.full((6, 2, 4), -1.0)
    v[:, :, 0][y.marked] = 2
    v[1, 1, 1] = 1.0
    v[0, 0, 0] = 4.0
    scores, answer = initial(b, v)
    assert answer.tolist() == [[2, 1], [2, 0]]
    out = evaluate(b, y, scores, answer)
    assert out["map"] == out["p80"] == 1 and out["p80all"] == pytest.approx(2 / 3)
    assert out["acc"] == 0.75 and out["mentioned"] == 2
