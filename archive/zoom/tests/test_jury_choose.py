from itertools import combinations

import numpy as np
import pytest

from src.damage import f1, loss
from src.jury_choose import DIRECT, METHODS, evaluate, matrices, run


def setup(bags):
    rng = np.random.default_rng(16)
    n, m = 3, len(bags)
    single = rng.normal(size=(n, m))
    ii, jj = np.asarray(list(combinations(range(m), 2))).T
    aux = np.tile(
        np.array(
            [
                [f1(bags[i], bags[j]), loss(bags[i], bags[j]), loss(bags[j], bags[i])]
                for i, j in zip(ii, jj, strict=True)
            ],
            float,
        ),
        (n, 1, 1),
    )
    pair = rng.normal(size=(n, len(ii), 2))
    inc = rng.normal(size=(n, len(ii)))
    empty = np.tile([not v for v in bags], (n, 1))
    return matrices(empty, single, ii, jj, aux, pair, inc)


def test_same_grade():
    a = setup(["a", "a", "", "b"])
    for k in ("pair", "change", "single"):
        a[k][:] = 0
    known = ~a["empty"]
    s, details = run(a, known, [[2, 0, 1, 3], [2, 1, 3, 0]])
    assert set(s) == set(METHODS)
    np.testing.assert_array_equal(s["first_known"][0], [[2, 0, 0, 0], [2, 1, 1, 1]])
    np.testing.assert_array_equal(s["consensus"][0], [[2, 0, 1, 1], [2, 1, 3, 0]])
    for method in set(s) - set(DIRECT):
        key = "first" if method.startswith("keep") else "latest"
        np.testing.assert_array_equal(s[method], s[key])
    assert len(details) == 3


def test_no_future():
    a = setup(["", "ab", "ac", "c"])
    known = ~a["empty"]
    saved, _ = run(a, known, [[0, 1, 2, 3]])
    for k in ("pair", "change", "single", "sim", "bounds"):
        a[k][:, 3] = np.nan
        if a[k].ndim == 3:
            a[k][:, :, 3] = np.nan
    now, _ = run(a, known, [[0, 1, 2]])
    for method, v in saved.items():
        np.testing.assert_array_equal(now[method], v[:, :, :3])
    with pytest.raises(ValueError):
        evaluate(a, [[1, 2, 3]])


def test_gradients():
    a = setup(["abc", "ab", "a"])
    truth = np.array([0.5, 0.4, 0.6])
    a["single"][:] = truth
    for i, j in combinations(range(3), 2):
        a["pair"][:, i, j] = truth[i]
        a["pair"][:, j, i] = truth[j]
        a["change"][:, i, j] = truth[j] - truth[i]
        a["change"][:, j, i] = truth[i] - truth[j]
    _, pred, _, _ = evaluate(a, [[0, 1, 2]])
    for z in pred.values():
        np.testing.assert_allclose(z[0, 0] - z[0, 0].mean(), truth - truth.mean(), atol=1e-12)
