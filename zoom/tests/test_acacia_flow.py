from random import Random

import numpy as np
import pytest
from scipy.optimize import minimize

from src.acacia import inventory
from src.acacia_flow import STAGES, Q, certificate, grid, implication, solve, square, weights


def reference(sets, p):
    y = p / Q
    z = sets.flags().astype(float)
    n = len(z)
    r = minimize(
        lambda a: np.sum((a @ z - y) ** 2),
        np.ones(n) / n,
        jac=lambda a: 2 * z @ (a @ z - y),
        method="SLSQP",
        constraints=[dict(type="eq", fun=lambda a: a.sum() - 1, jac=lambda a: np.ones_like(a))],
        options={"ftol": 1e-13, "maxiter": 500},
        bounds=[(0.0, 1.0)] * n,
    )
    assert r.success
    return r.x @ z


def test_zero_and_simplex_grid():
    assert weights(np.array([1.0, 0.0])).tolist() == [Q, 0]
    assert weights(np.array([1 / 3] * 3)).tolist() == [Q // 3 + 1, Q // 3 + 1, Q // 3]
    assert weights(np.ones(7) / 7).sum() == Q
    with pytest.raises(ValueError):
        grid([1.001])
    h = inventory([[], []])
    p = grid([0.75, 0.125])
    assert np.array_equal(implication(p, h)[0], [0, 0])
    for r in solve(p, h):
        assert r.upper == r.lower == square(p)
        assert not r.values.any() and r.count == 0
        assert not r.stable(0)
    p = grid([0, 0])
    assert solve(p, h)[-1].lower == 0


def test_example_and_consistent_fixed_point():
    h = inventory([["east"], ["west"], ["east west"]])
    p = grid([0.9, 0.9, 0.1])
    seq = solve(p, h)
    r = seq[-1]
    assert r.lower > 0
    assert np.allclose(r.values / Q, 19 / 30, atol=2e-6)
    assert r.upper - r.lower < 1.0e-6 * Q**2
    for q in h.flags():
        p = grid(q)
        s = solve(p, h)[-1]
        assert s.lower == 0 and np.array_equal(s.values, p)
    assert not solve(grid([0.4, 0.4, 0.7]), h)[-1].lower


def test_all_numerators_for_all_patterns_and_nearest_point():
    rng = Random(66014)
    for _ in range(24):
        docs = [
            ["".join(rng.choices("ab c", k=rng.randrange(1, 9)))]
            for _ in range(rng.randrange(2, 7))
        ]
        a = inventory(docs)
        h = a.flags().astype("i8")
        p = grid([rng.random() for _ in docs])
        seq = solve(p, a)
        z = reference(a, p)
        optimum = np.sum((p / Q - z) ** 2)
        low, high = 0, square(p)
        for r in seq:
            assert low <= r.lower <= r.upper <= high
            low, high = r.lower, r.upper
            assert low / Q**2 <= optimum + 1e-9 and high / Q**2 >= optimum - 1e-9
            assert np.sum((r.values / Q - z) ** 2) <= (high - low) / Q**2 + 1.0e-6
            proof = [square(p - Q * y) - square(r.values - Q * y) for y in h]
            assert min(proof) == low
            u, d = implication(p, a)
            assert d == min(square(p - Q * y) - square(u - Q * y) for y in h) >= 0
            idx = np.argsort(-r.values)
            if r.stable(r.values[idx[0]] - r.values[idx[1]]):
                assert z[idx[0]] >= z.max() - 1.0e-6


def test_prefix_replay_and_reference_steps():
    a = inventory([["aa", "b"], ["bcd"], ["bcd", "ef"], ["ab", "abc"], ["cd"], ["ef"], ["f"]])
    p = grid([0.9, 0.45, 0.05, 0.22, 0.93, 0.8, 0.1])
    h = a.flags().astype("i8")
    first = int(np.argmax(h @ p))
    t = min(1.0, (p @ h[first]) / float(Q * square(h[first])))
    seq = solve(p, a)
    assert np.max(np.abs(seq[0].raw / Q - t * h[first])) < 2 / Q
    for limit, y in zip(STAGES, seq, strict=True):
        u = solve(p, a, [s for s in STAGES if s <= limit])[-1]
        assert u.lower == y.lower and u.upper == y.upper
        assert np.array_equal(u.values, y.values)
    with pytest.raises(ValueError):
        solve(p, a, [4, 1])


def test_integer_grid_near_capacity():
    p = grid(np.ones(8192))
    r = np.zeros_like(p)
    h = np.vstack([r, r + 1])
    assert certificate(p, r, h) == -(Q**2) * 8192
    assert certificate(p, p, h) == 0
