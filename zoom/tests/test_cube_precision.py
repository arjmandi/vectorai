from fractions import Fraction as F
from itertools import product
from math import lcm

import numpy as np
import pytest

from src.cube_precision import box, certify, choose, encode, factor, matrix, transmit
from src.cube_solve import D, integrate


def test_cube_formula_by_inverting_all_spectral_components():
    for m in range(1, 9):
        n = 2**m
        h = lcm(*range(1, m + 1))
        kernel = [
            sum((-1) ** ((j & s).bit_count()) * (h // s.bit_count()) for s in range(1, n))
            for j in range(n)
        ]
        for d in range(1, m + 1):
            b = (1 << d) - 1
            v = [p - kernel[j ^ b] for j, p in enumerate(kernel)]
            mass = sum(
                abs(x - v[j ^ (1 << k)])
                for j, x in enumerate(v)
                for k in range(m)
                if not j >> k & 1
            )
            assert F(mass, h * n * 2) == factor(m, d)
        assert factor(m, 0) == 0
        assert factor(m, m) == m


def test_transfer_map_and_centered_rows():
    u, scale, h = matrix("field")
    anchor = np.eye(16, dtype=int)[1]
    np.testing.assert_array_equal(u @ D, (np.eye(16) - anchor) * scale)
    assert h[0, 15] == 4 * scale and h[7, 0] == 29 * scale // 8
    assert u[1].max() == u[1].min() == 0


@pytest.mark.parametrize("seed", range(16))
def test_ladder_exact_values_no_false_certificates(seed):
    rng = np.random.default_rng(seed)
    n = 6
    g = rng.integers(-100, 101, (n, 32)) / 256.0 if seed % 2 else rng.normal(size=(n, 32))
    price = rng.integers(10, 48, (n, 16))
    total = int(price[:, 15].sum()) * 60 // 100
    truth = integrate(g)
    plans = []
    for kind in ("field", "direct"):
        code = encode(g, kind)
        u, denom, _ = matrix(kind)
        output = code.integers @ u.T
        reference = (truth - truth[:, 1:2])[:, 1:]
        actual = np.asarray(output[:, 1:] / (denom * code.denominator), float)
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-13)
        for k in (1, 4, code.width):
            widths = np.full(n, min(code.width, k))
            mid, rad = box(code.prefix(widths), code.width, widths)
            assert np.all(abs(2 * code.integers - mid) <= rad[:, None])
            if k == code.width:
                assert not any(rad)
        for adaptive in (False, True):
            history, x, _ = transmit(code, price, total, adaptive)
            assert history[-1]["stable"] == 1
            assert not any(h["stable"] for h in history[:-1])
            assert history[-1]["bits"] <= history[-1]["full"]
            assert all(
                a["bits"] < b["bits"] for a, b in zip(history[:-1], history[1:], strict=True)
            )
            plans.append(x)
            np.testing.assert_array_equal(x, choose(price, output, total).index)
    assert all(np.array_equal(x, plans[0]) for x in plans)


def test_certificate_against_exhaustive_admissible_plans_and_extreme_values():
    rng = np.random.default_rng(42)
    fees = rng.integers(1, 12, (2, 16))
    for mode in ("field", "direct"):
        a, _, _ = matrix(mode)
        for _ in range(10):
            c = rng.integers(0, 6, (2, a.shape[1])).astype(object) * 2 + 1
            r = np.array([1, 1], dtype=object)
            guard = certify(fees, mode, c, r, 10)
            options = []
            for p in product(range(1, 16), repeat=2):
                cost = fees[0, p[0]] + fees[1, p[1]]
                if cost > 10:
                    continue
                gap = a[list(p)] - a[guard.selected]
                value = sum(
                    max((x - 1) * y, (x + 1) * y) for x, y in zip(c.flat, gap.flat, strict=True)
                )
                options.append((-value, cost, p))
            best = min(options)
            assert (-guard.regret, guard.alternative, tuple(guard.challenger)) == best
            winner = choose(fees, guard.witness @ a.T, 10)
            np.testing.assert_array_equal(winner.index, guard.challenger)


def test_tie_is_decisive_and_zero_is_exact():
    fees = np.ones((1, 16), int)
    fees[0, 1] = 2
    # Screen one has relative value zero. Screen two is in [-1,0].
    center = np.full((1, 14), -3, dtype=object)
    center[0, 0] = -1
    test = certify(fees, "direct", center, np.array([1], dtype=object), 2)
    assert test.regret == 0 and not test.stable
    assert test.selected[0] == 1 and test.challenger[0] == 2
    empty = encode(np.zeros((1, 32)), "field")
    assert empty.width == 1 and empty.k == 0
    history, x, _ = transmit(empty, fees, 2, True)
    assert len(history) == 1 and x[0] == 2
    with pytest.raises(ValueError):
        empty.prefix([2])
    with pytest.raises(ValueError):
        factor(0, 0)
    with pytest.raises(ValueError):
        box([[5]], 3, [1])
