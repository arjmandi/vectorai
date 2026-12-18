from itertools import product

import numpy as np
import pytest

from src.native import extension


def rows(k, n):
    runs = []
    for mask in range(1 << n):
        b = [(mask >> j) & 1 for j in range(n)]
        cuts = np.diff(np.r_[0, b, 0])
        x = list(zip(np.flatnonzero(cuts == 1), np.flatnonzero(cuts == -1), strict=True))
        if len(x) <= 3 and sum(b) <= k:
            runs.append(x + [(-1, -1)] * (3 - len(x)))
    return np.array(runs, dtype="i")


def words(z):
    return {i for a, b in z for i in range(a, b)}


def test_mass_against_every_screen():
    lib = extension("saffron")
    z = rows(8, 8)
    seq = np.array([(a, b, 0, 1) for a in range(8) for b in range(a + 1, 9)], dtype="i")
    data = np.random.default_rng(42).random((len(seq), 6))
    predicted = lib.covered(z, seq, data)
    w = list(map(words, z))
    valid = [[set(range(a, b)) <= u for a, b, *_ in seq] for u in w]
    np.testing.assert_allclose(predicted, np.array(valid) @ data, atol=2.0e-14)
    assert not lib.covered(z, seq[:0], data[:0]).any()
    with pytest.raises(ValueError):
        lib.covered(z, seq[::-1], data[::-1])


def test_nested_solution_against_every_path_with_mask_and_negative_scores():
    lib = extension("saffron")
    rng = np.random.default_rng(577)
    zz = [rows(k, 6) for k in (2, 4, 6)]
    for _ in range(4):
        pieces = [np.r_[a[:1], a[rng.integers(1, len(a), size=9)]] for a in zz]
        z = np.concatenate(pieces)
        ptr = np.arange(4, dtype="i") * 10
        w = list(map(words, z))
        paths = np.array(
            [
                (i, j, k)
                for i, j, k in product(range(10), range(10, 20), range(20, 30))
                if w[i] <= w[j] <= w[k]
            ]
        )
        score = rng.normal(size=(len(z), 17))
        ok = rng.random(score.shape) > 0.42
        ok[::10] = True
        pred = lib.solve(z, ptr, score, ok)
        for t, chosen in enumerate(pred):
            allowed = paths[ok[paths, t].all(1)]
            assert (allowed == chosen).all(1).any()
            np.testing.assert_allclose(
                score[chosen, t].sum(), score[allowed, t].sum(1).max(), atol=1.0e-13
            )
        ok[10:20] = False
        with pytest.raises(ValueError):
            lib.solve(z, ptr, score, ok)


def test_ties_prefer_first_available_screens():
    v = rows(3, 3)
    z = np.concatenate([v, v, v])
    data = np.zeros((len(z), 3))
    ok = np.ones_like(data, bool)
    ans = extension("saffron").solve(z, np.arange(4) * len(v), data, ok)
    np.testing.assert_array_equal(ans, np.tile(np.arange(3) * len(v), (3, 1)))
