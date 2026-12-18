from itertools import product

import numpy as np

from src.sorrel_order import TARGET, compute
from src.sorrel_order_stats import score, values


def test_projection_has_minimum_distance_over_every_pooling():
    rng = np.random.default_rng(945)
    # Any active set yields equality blocks. Enumerate all 64 choices for three leaves.
    for _ in range(60):
        c = rng.random(1)
        x, y = rng.random((2, 3))
        parent = np.zeros(3, "i")
        q = np.r_[c, x, y]
        tree = compute(c, x, y, parent)[TARGET]
        expected = np.concatenate(tree)
        loss = np.square(expected - q).sum()
        edges = [(1, 4), (2, 5), (3, 6), (4, 0), (5, 0), (6, 0)]
        best = 1.0e10
        for bit in product((False, True), repeat=6):
            index = np.arange(len(q))
            for yes, (a, b) in zip(bit, edges, strict=True):
                if yes:
                    index[index == index[b]] = index[a]
            means = np.bincount(index, weights=q)[index] / np.bincount(index)[index]
            if all(means[a] <= means[b] for a, b in edges):
                best = min(best, np.square(means - q).sum())
        assert np.isclose(best, loss, atol=1.0e-12, rtol=0.0)


def test_empty_mixed_and_permuted_crops_and_extremes():
    rng = np.random.default_rng(854)
    for m, n in ((0, 0), (3, 0), (3, 2), (4, 80)):
        parent = rng.integers(0, max(1, m), n)
        c = rng.random(m)
        x, y = rng.random((2, n))
        if m and n:
            x[0] = 1
            y[0] = c[parent[0]] = 0
        methods = compute(c, x, y, parent)
        d = tuple(np.stack(v) for v in zip(*methods, methods[0], methods[0], strict=True))
        events = [np.asarray(z > 0.5) for z in methods[TARGET]]
        table = score(d, events)
        assert np.isfinite(values(table)).all() and (table[[3, 4, 5], 7] == 0).all()
        assert np.isclose(
            sum(np.sum(q) for q in methods[0]), sum(np.sum(q) for q in methods[TARGET])
        )
        assert all(
            np.array_equal(a, b)
            for a, b in zip(methods[TARGET], compute(*methods[TARGET], parent)[TARGET], strict=True)
        )


def test_guarantee_does_not_imply_top_answer_monotonicity():
    c, x, y, parent = (
        np.array([0.25, 0.25]),
        np.array([0.81, 0.8]),
        np.array([0.01, 0.8]),
        np.array([0, 1]),
    )
    methods = compute(c, x, y, parent)
    d = tuple(np.stack(v) for v in zip(*methods, methods[0], methods[0], strict=True))
    truth = [np.array([True, False]) for _ in range(3)]
    result = score(d, truth)
    assert result[TARGET, 3] < result[0, 3]
    assert x.argmax() == 0 and methods[TARGET][1].argmax() == 1
    assert result[TARGET, 5] <= result[0, 4] - result[TARGET, 4]
