from itertools import product

import numpy as np

from src.poppy_decision import book, choose, decide, designs, labels, scores
from src.poppy_value import ORDER, ROUNDS


def test_with_holes_ties_and_competing_intervals():
    rng = np.random.default_rng(108)
    for _ in range(120):
        sizes = rng.integers(1, 9, 3)
        edges = [rng.random((a, b)) < 0.32 for a, b in zip(sizes, sizes[1:], strict=False)]
        for e in edges:
            e[0, 0] = True
        data = [rng.integers(-4, 5, (n, 7)) * 0.25 for n in sizes]
        reply = decide(data, edges)
        paths = [
            (i, j, k)
            for k, j, i in product(*(range(v) for v in sizes[::-1]))
            if edges[0][i, j] and edges[1][j, k]
        ]
        for col in range(7):

            def grade(t, col=col, data=data):
                return sum(z[h, col] for z, h in zip(data, t, strict=True))

            assert tuple(reply[2 * col]) == max(paths, key=grade)
            assert tuple(reply[2 * col + 1]) == tuple(z[:, col].argmax() for z in data)


def test_names_and_selection_use_both_targets():
    from src.poppy_features import USE

    prior = [str(i) + "__independent" for i in range(220)]
    opts = book(prior)
    keys = labels(opts)
    mask = designs(opts)
    assert mask["direct"].sum() == 472
    assert mask["field"].sum() == 240
    assert len(set(keys)) == 772
    v = np.zeros((772, 3, 2))
    a = keys.index("tilt_96_absolute_answer__nested")
    b = keys.index("slope_96_centered_joint__nested")
    v[a, :, 0] = 4
    v[b] = 2
    v[b + 1] = 8
    v[keys.index("shuffle_96_centered_joint__nested")] = 100
    chosen = choose(opts, v)
    assert [r["index"] for r in chosen[:3]] == [b, a, b]
    rng = np.random.default_rng(59)
    x = rng.random((8, 6))
    pred = rng.random((8, len(ORDER), len(ROUNDS), 2, 2))
    value = scores(pred, tuple("vote__" + k for k in USE), x)
    assert np.array_equal(value[:, -6:], x)
    j = keys.index("combined_192_average_medium__free") // 2
    high = pred[:, ORDER.index("combined"), 1].mean(1)
    assert np.allclose(value[:, j], high[:, 0] + 0.35 * high[:, 1])
