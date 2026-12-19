import numpy as np
import pytest

from src.grid_limit import (
    COARSE,
    PROBE,
    STATE,
    analytic,
    bounds,
    enclosed,
    envelope,
    limiting,
    polynomial,
    power,
    step,
)


def brute(c, grid):
    def f(z):
        return np.interp(z, grid, np.polynomial.chebyshev.chebval(grid, c))

    x = 0.0
    for _ in range(16):
        a = f(x)
        b = f(x + a / 32)
        d = f(x + b / 32)
        e = f(x + d / 16)
        x = np.clip(x + (a + 2 * b + 2 * d + e) / 96, 0, 1)
    return ((1 - x) / (1 + x)) ** 4


def test_extrema_partitions_and_exact_constants():
    assert COARSE[0] == 2 and COARSE[-1] == 256 and min(PROBE) == 257
    assert len(set(COARSE + PROBE)) == 266
    x = np.arange(-128, 129) / 128
    p = polynomial()
    v = np.polynomial.polynomial.polyvander(x, 8) @ p.T
    np.testing.assert_allclose(v, np.polynomial.chebyshev.chebvander(x, 8), atol=2e-13)
    q = analytic()
    assert q[-1, 0] == 2 and q[-1, 2] == -2
    assert np.max(abs(np.polynomial.chebyshev.chebval(x, q[-1]) - 4 * (1 - x * x))) == 0


def test_whole_family_and_nonuniform_grids():
    rng = np.random.default_rng(411)
    c = analytic()[::256] + rng.uniform(-0.0002, 0.0002, size=(33, 9))
    box, _ = envelope(c)
    enclosed(box, limiting(c))
    for n in (257, 258, 413, 1024, 2049):
        grid0 = np.linspace(-1, 1, n)
        for grid in (grid0, np.sort(np.r_[grid0, rng.uniform(-1, 1, n // 3)])):
            y = np.array([brute(a, grid) for a in c])
            enclosed(box, y)


def test_all_stage_errors_even_with_nonmonotone_curve():
    c = np.zeros((40, 9))
    rng = np.random.default_rng(91)
    c[:, :3] = rng.uniform(-1.0, 1.0, size=(40, 3))
    c[:, 3:] = rng.uniform(-0.0001, 0.0001, size=(40, 6))
    p = power(c)
    err, _ = bounds(c)
    for _ in range(10):
        low, high = np.sort(rng.uniform(0, 1, (2, len(c))), axis=0)
        x = rng.uniform(low, high)

        def f(z, coefficient=c, limits=err):
            return np.polynomial.chebyshev.chebval(
                np.clip(z, -1, 1), coefficient.T, tensor=False
            ) + rng.uniform(*limits)

        s = f(x)
        t = f(x + s / 32)
        u = f(x + t / 32)
        v = f(x + u / 16)
        y = np.clip(x + (s + 2 * t + 2 * u + v) / 96 + rng.uniform(-STATE, STATE, len(c)), 0, 1)
        enclosed((step(p, err, low)[0], step(p, err, high)[1]), y)


def test_lipschitz_violation_and_outside_mass_are_detected():
    c = np.zeros((20, 9))
    c[:, 8] = 1.0
    with pytest.raises(ValueError):
        envelope(c)
    with pytest.raises(ValueError):
        enclosed((np.zeros(1), np.ones(1)), np.array([np.nextafter(1.0, np.inf)]))
