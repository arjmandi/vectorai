from itertools import permutations

import numpy as np
from position import blocked, decompose, norm2, spectrum


def test_projection_and_shuffle():
    x = np.random.default_rng(3583).normal(size=(5, 3))
    centered = x - x.mean(axis=0)
    c, entry = spectrum(x)
    for k in range(1, len(x) + 1):
        a = np.cos(np.pi * (np.arange(len(x))[:, None] + 0.5) * np.arange(k)[None, :] / len(x))
        approx = a @ np.linalg.lstsq(a, x, rcond=None)[0]
        np.testing.assert_allclose(1 - c[k - 1], norm2(approx - x) / norm2(centered), atol=1e-12)
    all_curves = [spectrum(x[list(order)]) for order in permutations(range(len(x)))]
    np.testing.assert_allclose(np.mean([t[0] for t in all_curves], axis=0), np.arange(5) / 4)
    np.testing.assert_allclose(np.mean([t[1]["adjacent_vs_permutation"] for t in all_curves]), 1)
    assert entry["mean_pct"] >= 0


def test_partition():
    x = np.arange(21, dtype=float).reshape(7, 3)
    y = np.array([3, 3, 7, 7, 4, 4, 1])
    z, info = decompose(x, y)
    assert info["singletons"] == 1
    k, frac = blocked(x, 2)
    assert k == 4
    np.testing.assert_allclose(frac, info["between_pct"] / 100)
    assert np.all(z[-1] == 0)
