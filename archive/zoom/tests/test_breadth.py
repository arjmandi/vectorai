import numpy as np
import pytest

from src.breadth import GROUPS, METHODS, all_lists, bands, curve, first, join, panel


@pytest.mark.parametrize("seed", range(16))
def test_visible(seed):
    rng = np.random.default_rng(seed)
    n = 21
    m = 30
    need = rng.integers(1, 5, size=n)
    bits = np.zeros((n, m), "u1")
    selected = []
    for j, k in enumerate(need):
        for i in range(k):
            bits[j, rng.choice(m, 2, replace=False)] |= 1 << i
        selected.append(rng.permutation(m)[:15])
    order = np.array(selected)
    arrival = first(bits, need, order)
    books = np.arange(n) // 7
    a, b, u, v, _ = panel(books, need, np.ones(n, bool), arrival, 15)
    for i in range(1, 16):
        marked = np.bitwise_count(
            np.bitwise_or.reduce(np.take_along_axis(bits, order[:, :i], axis=1), axis=1)
        )
        assert u[i - 1] == (marked == need).sum()
        assert v[i - 1] == marked.sum()
        assert b[:, i - 1].mean() == pytest.approx(np.mean(marked / need))
        assert a[:, i - 1].mean() == pytest.approx(np.mean(marked == need))


def test_padding():
    t = np.array([[8, 5, 3], [8, 5, 3]])
    z = join(np.array([[2, -1], [3, 5]]), t)
    np.testing.assert_array_equal(z, [[2, 8, 5], [3, 5, 8]])
    with pytest.raises(ValueError):
        join(np.array([[8, 8], [0, 1]]), t)


def test_same():
    a = np.arange(128)[None, :]
    d = {k + "_rank": a for k in METHODS}
    d["filtered_rank"] = a
    d["incoming_rank"] = a + 128
    d["paid_rank"] = a[:, ::-1]
    result = all_lists(d)
    assert np.array_equal(result["splice"][:, :64], d["paid_rank"][:, :64])
    assert np.array_equal(result["splice"][:, 64:], a[:, :64] + 128)


def test_bootstrap():
    rng = np.random.default_rng(42)
    scores = {}
    for g in GROUPS:
        for k in METHODS:
            a = rng.integers(1, 18, size=(9, 1))
            p = panel(np.arange(9) % 3, np.ones(9, int), np.ones(9, bool), a, 16)
            scores[g, k] = p
            items, stats = curve(k, g, p, p)
            assert len(items) == 16 and stats["first"] >= 1
    one = bands(scores, reps=30, block=3)
    two = bands(scores, reps=30, block=40)
    assert len(one) == 20 and len(two) == 20
    for a, b in zip(one, two, strict=True):
        for k in a:
            if k not in ("subset", "left", "right"):
                assert a[k] == pytest.approx(b[k])
