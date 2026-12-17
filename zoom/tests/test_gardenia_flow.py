import numpy as np
import pytest

from src.gardenia_flow import Intervals, evaluate, project, solve


def make(width):
    pairs = [(i, j) for i in range(width) for j in range(i + 1, width + 1)]
    pairs += [(14, 15), (15, 16), (14, 16)]
    return Intervals.make(np.random.default_rng(width).permutation(pairs))


def test_subintervals_required():
    for x in [[(0, 2)], [(1, 2), (1, 2)], [(0, 1), (0, 2)], [(0, 1), (1, 2), (1, 1)]]:
        with pytest.raises(ValueError):
            Intervals.make(x)


def test_projection():
    assert np.array_equal(project(np.array([-4, 0.25, 0.5])), [0, 0.25, 0.5])
    assert np.allclose(project(np.array([2.0, 2.0, -3.0])), [0.5, 0.5, 0])
    assert np.allclose(project(np.array([2.0, 1.5, 0.7])), [0.75, 0.25, 0])


def test_maps():
    rng = np.random.default_rng(998)
    for width in range(1, 15):
        f = make(width)
        x, y = f.pairs.T
        a = ((x[:, None] <= x) & (y <= y[:, None])).astype("d")
        p = rng.standard_normal(len(x))
        u = rng.standard_normal(len(x))
        assert np.allclose(f.cdf(p), a @ p)
        assert np.allclose(f.transpose(u), a.T @ u)
        assert np.allclose(f.inverse(f.cdf(p)), p)
        assert np.allclose(f.cdf(f.inverse(u)), u)
        assert np.allclose(f.cdf(p) @ u, p @ f.transpose(u))


@pytest.mark.parametrize("beta", [0.0, 0.5, 4.0])
def test_gap_and_coherent_targets(beta):
    rng = np.random.default_rng(550)
    f = make(5)
    n = len(f.pairs)
    p = rng.dirichlet(np.ones(n + 1))[:-1]
    u = f.cdf(p)
    got = solve(f, u, p, beta)
    assert got.steps == 0 and np.allclose(got.p, p)
    for _ in range(12):
        y = rng.random(n)
        r = rng.random(n)
        z = solve(f, y, r, beta)
        fit = solve(f, y, r, beta, face_limit=0)
        assert max(z.gap, fit.gap) < 1e-9
        assert np.linalg.norm(z.p - fit.p) <= z.bound(beta) + fit.bound(beta) + 1e-8
        _, _, gap, cost = evaluate(f, y, z.p, r, beta)
        assert gap == z.gap and cost == z.objective
        before = np.sum((u - y) ** 2) + beta * np.sum((p - r) ** 2)
        after = np.sum((u - z.u) ** 2) + beta * np.sum((p - z.p) ** 2)
        assert before + 2 * z.gap + 1e-12 >= after + 2 * z.objective


def test_hard_stop_exposes_gap():
    f = make(5)
    w = solve(f, np.ones(len(f.pairs)), face_limit=0, limit=0)
    assert w.gap > 1e-5 and w.steps == 0


def test_long_ties_are_feasible():
    for m in (20000, 40000, 100000):
        for v in (0.01, 0.02, 0.03, 0.05, 1.0e9):
            u = project(np.full(m, v))
            assert 1.0 - 1.0e-14 <= u.sum() <= 1.0 + 2.0e-15
            assert np.max(np.abs(u - 1.0 / m)) < 1.0e-15
