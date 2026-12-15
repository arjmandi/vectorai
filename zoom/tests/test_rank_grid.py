"""Independent joint enumeration and corner-case checks for grid-sampled rankings."""

from itertools import combinations, product

import numpy as np
import pytest

from src.rank_grid import batch, crossing_mass, loss_bound
from src.rank_motion import crossings, mask_for


@pytest.mark.parametrize("seed", range(80))
def test_grid(seed):
    r = np.random.default_rng(seed)
    y = r.integers(-4, 5, (2, 4, 3)).astype("d")
    u = r.integers(-8, 9, (2, 4)).astype("d")
    p = r.dirichlet(np.ones(3), size=(2, 4))
    if seed % 3 == 0:
        p.fill(0)
        p[:, :, 0] = 1
    mass = crossing_mass(y, p, u)
    exact = crossings(y, p, u)[0][:, :, 1]
    direct = np.zeros_like(mass)
    for k in range(2):
        for v in product(range(3), repeat=4):
            i = np.arange(4)
            x = y[k, i, v]
            w = p[k, i, v].prod()
            for a, b in combinations(i, 2):
                direct[k, [a, b]] += w * ((x[a] - x[b]) * (x[a] + u[k, a] - x[b] - u[k, b]) < 0)
    np.testing.assert_allclose(mass, direct, atol=2e-12)
    for grid in [1, 2, 7, 32]:
        pred = batch(y, p, u, grid)
        width = mass / (2 * grid)
        assert np.all(abs(pred - exact) <= width[:, :, None] + 2e-12)
        opening = np.array([0, 2])
        groups = [np.arange(2)]
        for col in (0, 1, 2):
            q = pred[:, :, col]
            end = exact[:, :, col]
            opportunity = mask_for(end, opening, 2, groups)
            selected = mask_for(q, opening, 2, groups)
            cert = loss_bound(q, width, selected, opening, 2, groups)
            regret = (end[opportunity].sum() - end[selected].sum()) / 2
            assert -1e-11 <= regret <= cert[0] + 1e-11


def test_tight_at_tie():
    y = np.array([[[0.0], [1.0]]])
    u = np.array([[2.0, 0.0]])
    p = np.ones_like(y)
    q = batch(y, p, u, 1)[:, :, 0]
    np.testing.assert_array_equal(q, [[1.0, 0.0]])
    exact = crossings(y, p, u)[0][:, :, 1, 0]
    np.testing.assert_allclose(np.abs(exact - q), crossing_mass(y, p, u) / 2)
    for n in (0, 1.3, -1):
        with pytest.raises(ValueError):
            batch(y, p, u, n)
    for bad in (p * 0.9, -p, p * np.nan, p[:, :, :0]):
        with pytest.raises(ValueError):
            crossing_mass(y, bad, u)


@pytest.mark.parametrize("seed", range(36))
def test_bound_equals_corner_max(seed):
    r = np.random.default_rng(seed)
    q = r.random((2, 3))
    width = r.random((2, 3)) / 4
    first = np.array([0, 1])
    blocks = [np.arange(2)]
    selected = mask_for(q, first, 2, blocks)
    cert = loss_bound(q, width, selected, first, 2, blocks)
    worst = 0.0
    for sign in product([-1, 1], repeat=6):
        actual = np.clip(q + width * np.array(sign).reshape(q.shape), 0, 1)
        other = mask_for(actual, first, 2, blocks)
        worst = max(worst, (actual[other].sum() - actual[selected].sum()) / 2)
    np.testing.assert_allclose(cert, [worst], atol=1e-12)
    with pytest.raises(ValueError):
        loss_bound(q, width, np.ones_like(selected), first, 2, blocks)


@pytest.mark.parametrize("seed", range(124))
def test_compressed(seed):
    from src.rank_grid import compressed

    r = np.random.default_rng(seed)
    y = r.integers(-4, 5, (2, 4, 3)).astype("d")
    u = r.integers(-8, 9, (2, 4)).astype("d")
    p = r.dirichlet(np.ones(3), size=(2, 4))
    if seed % 4 == 0:
        u.fill(0)
    if seed % 7 == 0:
        y.fill(0)
    for n in (1, 2, 4, 8, 32):
        v, stats = compressed(y, p, u, n)
        np.testing.assert_allclose(v, batch(y, p, u, n), atol=2e-12)
        assert np.all(stats[:, 0] <= stats[:, 1] + 12)
    high, info = compressed(y, p, u, 1 << 52)
    v, traces = crossings(y, p, u)
    np.testing.assert_allclose(high, v[:, :, 1], atol=3e-13)
    np.testing.assert_array_equal(info[:, 1], traces[:, 1])


def test_rare_and_odd():
    from src.rank_grid import compressed

    y = np.array([[[0.0], [1.0]]])
    u = np.array([[2.0, 0.0]])
    p = np.ones_like(y)
    for n in (1, 3, 121, (1 << 48) + 1, (1 << 52) - 1):
        v, info = compressed(y, p, u, n)
        np.testing.assert_allclose(
            v[0, :, 0], [(n // 2 + 1) / n, (n // 2) / n], atol=1e-16, rtol=0.0
        )
        assert info[0, 2] == 2
    for n in (0, -5, 2**52 + 1):
        with pytest.raises(ValueError):
            compressed(y, p, u, n)
    with pytest.raises(OverflowError):
        compressed(y, p, u * 2**140, 1)
    for bad in (p * 0.9, -p, p * np.nan, p[:, :, :0]):
        with pytest.raises(ValueError):
            compressed(y, bad, u, 2)
