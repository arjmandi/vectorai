from itertools import product

import numpy as np
import pytest

from src.peer_spend import Rule, batch, paths, rates, serve


@pytest.mark.parametrize("seed", range(240))
def test_largest(seed):
    # Every independent continuation on a discrete grid, including all upper and lower extrema.
    rng = np.random.default_rng(seed)
    n, m = 1 + int(rng.integers(4)), 1 + int(rng.integers(4))
    paid = rng.integers(0, m + 1, size=n)
    current = rng.integers(0, 4, size=n)
    floor = rng.integers(0, current + 1)
    w = np.sort(rng.integers(0, 5, size=m))[::-1].astype("d")
    rem = int(rng.integers(m * n - paid.sum() + 1))
    v = batch(w, current, paid, rem, floor)

    def possibilities(i):
        if paid[i] == m:
            return [()]
        choices = range(floor[i], current[i] + 1)
        return [
            (current[i], *tail)
            for tail in product(choices, repeat=m - paid[i] - 1)
            if all(u >= t for u, t in zip(tail, tail[1:], strict=False))
        ]

    result = []
    for combo in product(*(possibilities(i) for i in range(n))):
        points = [
            (-w[paid[i] + k] * p, i, k) for i, seq in enumerate(combo) for k, p in enumerate(seq)
        ]
        best = sorted(points)[:rem]
        result.append(np.bincount([i for _, i, _ in best], minlength=n))
    np.testing.assert_array_equal(v, np.min(result, axis=0))


@pytest.mark.parametrize("seed", range(300))
def test_online(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 20))
    start = int(rng.choice([2, 4, 8]))
    step = int(rng.choice([2, 4])) if start > 2 else 2
    cap = int(rng.integers(start, 33))
    z = rng.integers(-2, 5, size=(n, 32)).astype("d") if seed % 3 else rng.normal(size=(n, 32))
    mode = str(rng.choice(["best", "gap", "individual", "absolute", "prior"]))
    prior = rng.random(n)
    rule = Rule(
        start,
        step,
        float(rng.choice([0, 0.5, 1, 1.5, 3.0])),
        float(rng.choice([0.5, 1, 2, 4])),
        float(rng.choice([0, 0.1, 1.0])),
        mode,
        bool(seed % 4),
    )
    grid = int(rng.choice([0, 2, 5]))
    p = paths(z, rule, prior, grid)
    count = int((cap - start) * n // step)
    optimal = np.argsort(-p.ravel(), kind="stable")[:count] // p.shape[1]
    expected = start + step * np.bincount(optimal, minlength=n)
    for parallel in (True, False):
        accessed = np.zeros(z.shape, bool)

        def get(i, j, accessed=accessed):
            assert not accessed[i, j].any()
            accessed[i, j] = True
            return z[i, j]

        w, x, history = serve(n, 32, cap, rule, get, prior, parallel, grid)
        np.testing.assert_array_equal(w, expected)
        np.testing.assert_array_equal(x[accessed], z[accessed])
        assert sum(history) == accessed.sum() == expected.sum()
        assert len(history) <= count + 1
        if mode == "prior" and parallel:
            assert len(history) <= 2


@pytest.mark.parametrize("a", [0, 0.5, 1, 1.0 + 1.0e-10, 1.5, 2.0, 3.0])
def test_integral(a):
    s = rates(2, 2, 15, a)
    approx = rates(2, 2, 15, a, 100000)
    assert np.all(np.diff(s) <= 1.0e-12)
    np.testing.assert_allclose(s, approx, rtol=2.0e-5)


def test_checks():
    with pytest.raises(ValueError):
        batch([1, 2], [1, 1], [0, 0], 2)
    with pytest.raises(ValueError):
        batch([2, 1], [1, 1], [0, 0], 5)
    with pytest.raises(ValueError):
        batch([2, 1], [1, 1], [0, 0], 2, [0, 2])
    with pytest.raises(ValueError):
        rates(0, 2, 1, 0.0)
