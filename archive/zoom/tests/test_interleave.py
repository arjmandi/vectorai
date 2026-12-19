from itertools import permutations, product

import numpy as np
import pytest

from src.interleave import cells, solve


def exhaustive(a, b, rho, depths):
    m = len(a)
    leader = int(np.argmax(a))
    n = m + len(b)
    cases = np.array(
        [list(a) + list(b * np.asarray(c)) for c in product([rho, 1.0], repeat=len(b))]
    )
    mass = cases.sum(1)
    oracle = np.sort(cases, axis=1)[:, ::-1].cumsum(1)
    scores = {}
    for tail in permutations(i for i in range(n) if i != leader):
        p = (leader, *tail)
        worst = ((oracle - cases[:, p].cumsum(1)) / mass[:, None]).max(0)
        scores[p] = worst
    best = min(v[np.array(depths) - 1].max() for v in scores.values())
    return best, scores


@pytest.mark.parametrize("seed", range(140))
def test_exhaustive(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(2, 7)
    m = rng.integers(1, n + 1)
    a = rng.integers(1, 12, m).astype(float)
    b = rng.integers(1, int(a.max()) + 1, n - m).astype(float)
    rho = rng.choice([0, 0.1, 0.4, 0.7, 1])
    depths = tuple(rng.choice(np.arange(1, n + 1), size=rng.integers(1, n + 1), replace=False))
    expected, table = exhaustive(a, b, rho, depths)
    plan = solve(a[None, :], b[None, :], rho, depths)
    assert plan.loss[0] == pytest.approx(expected, abs=1e-12)
    np.testing.assert_allclose(plan.risks[0], table[tuple(plan.order[0])], atol=1.0e-12)


def test_batch():
    rng = np.random.default_rng(413)
    x = rng.random((64, 5)) + 0.1
    y = rng.random((64, 4)) * x.max(1, keepdims=True)
    full = solve(x, y, 0.23)
    np.testing.assert_allclose(full.loss, full.risks.max(1), atol=1e-13)
    for i in range(len(x)):
        single = solve(x[i : i + 1], y[i : i + 1], 0.23)
        np.testing.assert_array_equal(single.order[0], full.order[i])
        np.testing.assert_allclose(single.risks[0], full.risks[i], atol=1e-13)


def test_observation_cannot_hurt():
    rng = np.random.default_rng(305)
    for r in (0.0, 0.3, 0.77, 1.0):
        b = rng.random((30, 9)) + 0.00001
        b = np.sort(b, axis=1)[:, ::-1]
        a = b * rng.uniform(r, 1.0, b.shape)
        a[:, 0] = b[:, 0]
        last = 1
        for n in range(1, 10):
            z = solve(a[:, :n], b[:, n:], r, (2, 4, 8))
            assert (z.loss <= last + 1e-12).all()
            last = z.loss
        assert last.max() <= 1.0e-13


def test_two_options():
    q = cells(np.array([[6.0, 1.0]]), np.array([[4.0]]), 0.5)
    assert q[2, 0][0] == pytest.approx(3 / 11)
    assert q[1, 1][0] == 0.0


@pytest.mark.parametrize(
    "x,y,r,d",
    [
        ([1], [1], 0.3, None),
        ([[1]], [[2]], 0.2, None),
        ([[1]], [[0.8]], -0.3, None),
        ([[1]], [[0.7]], 0.8, [0]),
        ([[1]], [[0.4]], 0.5, []),
        ([[1]], [[0.2]], 0.7, [5]),
        ([[1]], [[0]], 0.5, None),
        ([[np.nan]], [[1]], 1.0, None),
        ([[1], [2]], [[0.7]], 0.6, None),
    ],
)
def test_bad(x, y, r, d):
    with pytest.raises(ValueError):
        solve(x, y, r, d)
