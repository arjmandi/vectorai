from itertools import product

import numpy as np

from src.thyme import SUBJECTS, evaluate, labels, marginals, plan


def test_counts_full_enumeration():
    rng = np.random.default_rng(42)
    for _ in range(50):
        sizes = rng.integers(1, 8, 3)
        active = [rng.random((n, 7)) > 0.4 for n in sizes]
        left_link, right_link = [
            rng.random((a, b)) > 0.4 for a, b in zip(sizes, sizes[1:], strict=False)
        ]
        expected = [np.zeros_like(z, dtype=int) for z in active]
        for i, j, k in product(*map(range, sizes)):
            if left_link[i, j] and right_link[j, k]:
                allowed = active[0][i] & active[1][j] & active[2][k]
                for h, u in enumerate((i, j, k)):
                    expected[h][u] += allowed
        counts, n = marginals(active, (left_link, right_link))
        for x, y in zip(expected, counts, strict=True):
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(x.sum(0), n)


def test_same_lengths_distinct_replies_and_disconnected_paths():
    n = len(SUBJECTS)
    x = [np.zeros((3, 6)) for _ in range(3)]
    for v in x:
        v[:, 0] = [2, 2, 8]
    x[1][1, 0] = 4
    a = np.eye(3, dtype=bool)
    b = a.copy()
    b[0, 1] = True
    pick = np.zeros((n, 3), "i")
    p, m = plan(x, pick, (a, b))
    assert m[-1] == 4 and np.all(m[:-1] == 2)
    assert len(labels()) == n * 3 + 1 + 128 and len(set(labels())) == len(labels())
    y = [np.zeros((3, 12)) for _ in x]
    for v, z in zip(x, y, strict=True):
        z[:, 5] = v[:, 0]
        z[:, -1] = [0, 1, 1]
        z[1, 0] = 1
    val, counts = evaluate(p, m, y, pick)
    np.testing.assert_allclose(val[n, :, 0], [0, 0, 0.5])
    np.testing.assert_allclose(val[n * 2, :, 0], [0.5, 0, 0.5])
    np.testing.assert_allclose(counts[0, :, 3], [1, 1, 0])
    np.testing.assert_allclose(counts[0, :, 4], [1, 1, 0.5])
    y[2][1, -1] = 0
    _, counts = evaluate(p, m, y, pick)
    assert counts[0, 2, 3] == 1 and counts[0, 2, 2] == 0


def test_singleton_counts_and_ties():
    x = [np.zeros((1, 6)) for _ in range(3)]
    e = (np.ones((1, 1), bool),) * 2
    choice = np.zeros((len(SUBJECTS), 3), "i")
    p, n = plan(x, choice, e)
    v, flags = evaluate(p, n, [np.zeros((1, 12))] * 3, choice)
    assert (flags == 1).all() and (v == 0).all()
