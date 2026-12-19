from itertools import product

import numpy as np
import pytest

from src.bekko import average
from src.nano_order import check, fuse, measure, ranking, rerank


@pytest.mark.parametrize("seed", range(16))
def test_agreement(seed):
    rng = np.random.default_rng(seed)
    scores = rng.integers(0, 7, (5, 2020)).astype("d")
    a = ranking(scores, 512)
    expected = np.argsort(-scores, axis=1, kind="stable")[:, :512]
    np.testing.assert_array_equal(a, expected)
    b = a[:, ::-1]
    c = ranking(-scores, 512)

    def row(i):
        d = {}
        for x in (a, b, c):
            for j, k in enumerate(x[i]):
                d[k] = d.get(k, 0) + 1 / (61 + j)
        return sorted(d, key=lambda k: (-d[k], k))[:512]

    np.testing.assert_array_equal(fuse([a, b, c], 2020), [row(i) for i in range(len(a))])
    use = 1 + seed * 3
    vals = rng.integers(0, 4, (5, use))
    sorted_ids = rerank(b, vals)
    expected = b.copy()
    for i in range(len(a)):
        y = sorted(range(use), key=lambda j: (-vals[i, j], b[i, j]))
        expected[i, :use] = b[i, y]
    np.testing.assert_array_equal(sorted_ids, expected)


@pytest.mark.parametrize("seed,width", tuple(product(range(12), (1, 3, 7, 128))))
def test_half(seed, width):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(192, 138)).astype("f2")
    w[0, :] = 2**-23
    ids = [[], [0]] + [
        rng.integers(0, len(w), size=rng.integers(1, 400)).tolist() for i in range(10)
    ]
    expected = [w[row, :width].astype("f").mean(0) if row else np.zeros(width) for row in ids]
    np.testing.assert_allclose(average(w, ids, width), expected, rtol=2e-6, atol=2e-7)


@pytest.mark.parametrize("seed", range(30))
def test_metric(seed):
    rng = np.random.default_rng(seed)
    top = np.stack([rng.permutation(120) for _ in range(9)])
    truth = [set(rng.choice(120, size=k, replace=False)) for k in (1, 1, 1, 2, 4, 10, 11, 101, 120)]
    got = measure(top, truth)
    for i, (order, s) in enumerate(zip(top, truth, strict=True)):
        hits = [rank for rank, j in enumerate(order, 1) if j in s]
        ten = [h for h in hits if h <= 10]

        def gain(a):
            return sum(np.log(2) / np.log(h + 1) for h in a)

        np.testing.assert_allclose(
            got[i],
            [
                gain(ten) / gain(range(1, min(10, len(s)) + 1)),
                1 / ten[0] if ten else 0,
                len(ten) / len(s),
                sum(h <= 100 for h in hits) / len(s),
            ],
        )


def test_wrong_ids():
    with pytest.raises(ValueError):
        check(np.array([[0, 1, 1]]), 3)
    with pytest.raises(ValueError):
        check(np.array([[0, 3]]), 3)
    with pytest.raises(ValueError):
        measure(np.arange(100)[None], [set()])
    with pytest.raises(ValueError):
        average(np.ones((4, 4), "f2"), [[-1]], 2)
    with pytest.raises(ValueError):
        average(np.ones((4, 4), "f2"), [[4]], 2)
    with pytest.raises(ValueError):
        average(np.ones((4, 4), "f2"), [[3]], 7)
