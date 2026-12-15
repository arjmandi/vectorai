from itertools import product

import numpy as np
import pytest

from src.reveal import Session


def feasible(s, t):
    d = np.diff(t, axis=1)
    return (d[:, s.right] <= 0).all(1) & (d[:, s.left] >= 0).all(1)


def stationary(s):
    """For each maximal contiguous constant block, include every possible derivative root."""
    u, g, k = s.site, s.pair, s.knots
    n = len(u)
    times = set(k.tolist())
    for i in range(n):
        for j in range(i, n):
            for left, right in product(range(1 + (i > 0)), range(1 + (j < n - 1))):
                y = u[i : j + 1].sum(0) + g[i - left : j + right].sum(0)
                for q in range(len(k) - 1):
                    if y[q] * y[q + 1] < 0:
                        times.add(k[q] - y[q] * (k[q + 1] - k[q]) / (y[q + 1] - y[q]))
    return np.array(sorted(times))


def brute(s, labels):
    """Different integration procedure. Enumerate all visible histories on the candidate times."""
    all_t = np.array(list(product(labels, repeat=len(s.site))))
    t = all_t[feasible(s, all_t)]
    total = np.zeros(len(t))
    x = np.concatenate([t, np.maximum(t[:, :-1], t[:, 1:])], axis=1)
    y = np.vstack([s.site, s.pair])
    for h, (a, b) in enumerate(zip(s.knots[:-1], s.knots[1:], strict=True)):
        offered = b - x.clip(a, b)
        total += np.sum(
            offered * (y[:, h + 1] - 0.5 * offered * (y[:, h + 1] - y[:, h]) / (b - a)), axis=1
        )
    return total.max()


def envelope(s):
    choices = np.array(list(product((0, 1), repeat=len(s.site))))
    chosen = choices[feasible(s, 1 - choices)]
    scores = chosen @ s.site + (chosen[:, :-1] * chosen[:, 1:]) @ s.pair
    value = 0.0
    for j in range(len(s.knots) - 1):
        a, b = s.knots[j : j + 2]
        x = scores[:, j]
        y = scores[:, j + 1]
        left = x[:, None] - x
        right = y[:, None] - y
        ok = left * right < 0
        points = np.r_[0, np.unique(left[ok] / (left - right)[ok]), 1]
        vals = (x[:, None] * (1 - points) + y[:, None] * points).max(0)
        value += (b - a) * 0.5 * np.sum((vals[:-1] + vals[1:]) * np.diff(points))
        _, best = s.choose((a + b) * 0.5)
        assert best == pytest.approx(((x + y) * 0.5).max())
    return value


def sample(seed, n, k):
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, len(k)))
    g = rng.normal(size=(n - 1, len(k)))
    if seed % 3 == 0:
        u, g = np.round(u), np.round(g)
    if seed % 3 == 1:
        g = abs(g)
    return Session(k, u, g, rng.random(n - 1) < 0.3, rng.random(n - 1) < 0.3)


@pytest.mark.parametrize("seed", range(121))
def test_off_grid(seed):
    n = 1 + seed % 3
    k = [0, 0.3, 1] if seed % 2 else [0, 0.12, 0.66, 1]
    s = sample(seed, n, k)
    a = s.solve()
    assert a.utility == pytest.approx(brute(s, stationary(s)), abs=1e-10)
    assert a.utility == pytest.approx(s.value(a.release), abs=1e-10)
    assert s.free() == pytest.approx(envelope(s), abs=2e-10)
    assert s.free() + 1e-10 >= a.utility
    prev = -np.inf
    for m in (1, 2, 4):
        grid = s.refine(m)
        b = s.grid(grid)
        assert b.utility == pytest.approx(brute(s, grid), abs=1e-10)
        assert b.utility >= prev - 1e-10
        assert b.utility == pytest.approx(s.value(b.release), abs=1e-10)
        assert -1e-10 <= a.utility - b.utility <= s.bound(grid) + 1e-10
        prev = b.utility


@pytest.mark.parametrize("seed", range(112))
def test_large(seed):
    s = sample(seed, 48, [0, 0.3, 0.7, 1])
    y = s.solve()
    assert abs(y.utility - s.value(y.release)) < 1e-9
    assert y.utility <= s.free() + 1e-9
    for m in [1, 8, 64]:
        k = s.refine(m)
        candidate = s.grid(k)
        assert abs(candidate.utility - s.value(candidate.release)) < 1e-9
        assert -1e-9 <= y.utility - candidate.utility <= s.bound(k) + 1e-9
    for cap in [0, 1, 7, 17, 50]:
        prev = set()
        for level in np.linspace(0, 1, 9):
            chosen = y.show(level, cap)
            assert len(chosen) <= cap
            assert prev.issubset(chosen)
            prev = set(chosen)
            assert feasible(s, 1 - np.isin(np.arange(len(s.site)), chosen).astype(int)[None])[0]


def test_atomic_blocks_and_last_state():
    s = Session([0, 1], [[-1, 1], [0, 0]], right=[True], left=[True])
    a = s.solve()
    assert np.allclose(a.release, 0.5)
    assert a.show(0.9, 1).size == 0
    assert a.show(0.5, 2).size == 2
    assert s.bound([0, 1]) == pytest.approx(a.utility - s.grid([0, 1]).utility)
    assert np.array_equal(Session([0, 1], [[-1, -1]]).solve().show(1), [0])
    with pytest.raises(ValueError):
        s.verify([0.0, 0.5])
    with pytest.raises(ValueError):
        s.grid([0, 0.2, 0.2, 1])
    with pytest.raises(ValueError):
        Session([0, 0.5, 1], [[1, 2, 1]]).bound([0, 1])
    with pytest.raises(ValueError):
        Session([0, 1], [[1, np.nan]])
    with pytest.raises(ValueError):
        Session([0, 1], [[1, 2]], right=[True])
    with pytest.raises(ValueError):
        a.show(0.5, -1)


def test_integrated_loss_even_if_each_price_is_solved():
    s = Session([0, 1], [[1, -1]])
    assert s.free() == pytest.approx(0.25)
    assert s.solve().utility == pytest.approx(0)


def test_always_more_detail_available():
    s = Session([0, 1], [[-1, 0.4], [0.2, 0.6], [-1, 1]], [[0.2, 0.3], [0.6, 1.1]])
    assert s.free() == pytest.approx(s.solve().utility)
    assert s.solve().utility == pytest.approx(brute(s, stationary(s)))
