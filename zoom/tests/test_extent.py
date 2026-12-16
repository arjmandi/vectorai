from itertools import product

import numpy as np
import pytest

from experiments.extent_fit import measure, points
from experiments.extent_read import certificate, check
from src.extent import (
    BASE,
    BUDGET,
    LAST,
    METHODS,
    OPTIONS,
    Law,
    Panel,
    allocate,
    batches,
    combine,
    diffuse,
    gains,
    schedule,
)


def simulated(n, seed=10):
    r = np.random.default_rng(seed)
    x = Panel(
        np.arange(n) // 21,
        r.permutation(n).astype(str),
        r.normal(size=(n, 9)),
        np.broadcast_to(np.linspace(1.0, 0.04, LAST) / LAST, (n, 6, LAST)),
    )
    rank = r.integers(1, LAST + 2, (n, 4)) * (np.arange(4)[None, :] <= np.arange(n)[:, None] % 4)
    return x, rank


def test_cumulative():
    rank = np.array([[1, 0, 0, 0], [12, 44, 0, 0], [23, 1, 93, 0], [513, 1, 4, 8]])
    z, h = gains(rank)
    assert np.array_equal(h, np.arange(1, 5))
    c, f = points(rank, np.tile(np.arange(1, LAST + 2), (4, 1)))
    np.testing.assert_allclose(z.cumsum(1), c + 0.5 * f)
    assert measure(rank, np.tile(BUDGET, (4, 1)), np.ones(4, bool))["four"] == 0.0
    assert z[3, -1] == 1.125
    for v in (
        rank[:, 1:],
        np.zeros_like(rank),
        rank[:0],
        rank * 10,
        rank.astype(float),
        rank[:, ::-1],
    ):
        with pytest.raises(ValueError):
            gains(v)


@pytest.mark.parametrize("m", [1, 2, 7, 23])
@pytest.mark.parametrize("radius", [0, 0.03, 0.1, 0.3, 1])
def test_solve(m, radius):
    x = np.random.default_rng(m).random((12, m))
    y = diffuse(x, radius)
    a = np.diff(np.eye(m), axis=0)
    j = BASE + 1 + np.arange(m - 1)
    mat = np.eye(m) + radius**2 * (a.T * (j * (j + 1))) @ a
    np.testing.assert_allclose(y, np.linalg.solve(mat, x.T).T, rtol=2e-12)
    np.testing.assert_allclose(y.sum(1), x.sum(1))
    assert y.min() >= x.min() - 1e-12 and y.max() <= x.max() + 1e-12
    np.testing.assert_allclose(diffuse(np.ones_like(x), radius), 1.0)


@pytest.mark.parametrize("seed", range(19))
def test_comparison_to_brute(seed):
    r = np.random.default_rng(seed)
    m, n = 5, 3
    a = r.integers(0, 40, (n, m)).cumsum(1) / 100
    chosen = schedule(a)
    g, b, _, _, _ = certificate(a, BASE + chosen)
    assert 0 <= g + 1e-12 <= b + 1e-10
    v = np.pad(a, ((0, 0), (1, 0)))
    best = np.zeros(m + 1)
    for k in product(range(m + 1), repeat=n):
        if sum(k) % n:
            continue
        j = sum(k) // n
        best[j] = max(best[j], v[np.arange(n), np.asarray(k)].sum())
    got = np.take_along_axis(v, chosen, axis=1).sum(0)
    assert np.min(best - got) >= -1e-12
    assert np.max(best - got) <= g + 1e-12


def test_next_and_pool():
    # The third request has a large reward behind a zero-gain place.
    a = np.array([[0.2, 0.3], [0.2, 0.3], [0.0, 0.9]])
    assert np.array_equal(schedule(a)[:, 1], [1, 0, 2])
    assert np.array_equal(schedule(a, True)[:, 1], [2, 1, 0])
    z = np.zeros((5, 7))
    certificate(z, BASE + schedule(z))


def test_prediction():
    x, y = simulated(137)
    a, _ = simulated(83, 13)
    law = Law(x.features, y, trees=24)
    p = law.read(a.features)
    assert p.error < 1e-12
    np.testing.assert_allclose(p.frequency.sum(1), 1)
    np.testing.assert_allclose(
        p.field,
        p.value("raw", 0.0, a) - np.pad(p.value("raw", 0.0, a)[:, :-1], ((0, 0), (1, 0))),
        atol=1e-12,
    )
    for name in METHODS:
        v = p.value(name, OPTIONS.get(name, (0.03,))[0], a)
        assert np.min(v) >= -1e-12
        sizes = allocate(a, v, 8, name == "next")
        assert check(a, sizes, 8) == 12
        for k in batches(a, 8):
            if name != "next":
                certificate(v[k], sizes[k])
        u = allocate(a, v, 1, name == "next")
        assert check(a, u, 1) == len(a.book)
    with pytest.raises(ArithmeticError):
        check(a, sizes * 0, 8)
    with pytest.raises(ValueError):
        allocate(a, v[:, 1:])
    with pytest.raises(ValueError):
        Law(x.features[:3], y[:3])


def test_queue_stability():
    x, _ = simulated(44)
    v = np.random.default_rng(59).random((44, 504)).cumsum(1) / 100
    q = allocate(x, v)
    inv = np.random.default_rng(71).permutation(44)
    z = combine([x.select(inv[:10]), x.select(inv[10:])])
    assert np.array_equal(allocate(z, v[inv]), q[inv])
    for bad in (-1, 0, 1025):
        with pytest.raises(ValueError):
            list(batches(x, bad))
    for k in (-1, 1.1, np.inf):
        with pytest.raises(ValueError):
            diffuse(v, k)
    for a in (v[:, ::-1], v[:, :0], v[:0], v * np.nan):
        with pytest.raises(ValueError):
            schedule(a)
