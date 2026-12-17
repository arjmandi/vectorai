from itertools import combinations

import numpy as np
import pytest

from src.fable import Path, bitset, indices, search_small, solve


def random_path(g, n, integer=False):
    a = g.uniform(size=n)
    b = np.triu(g.uniform(size=(n, n)), 1)
    if integer:
        a = (a > 0.4) + 0.25
        b = np.triu((b > 0.4) * 1.0, 1)
    e = g.uniform(0.001, 2, n) if not integer else np.ones(n)
    v = b.sum(1) + e
    return Path(a / a.sum(), b / v[:, None], e / v)


@pytest.mark.parametrize("n", [1, 2, 3, 7, 9])
def test_gradient_and_mass(n):
    g = np.random.default_rng(16 + n)
    path = random_path(g, n)
    for x in (np.ones(n), np.zeros(n), g.random(n)):
        base, grad = path.solve(x)
        true = np.zeros(n)
        value = 0.0
        for mask in range(1, 1 << n):
            v = indices(mask, n)
            assert bitset(v) == mask
            mass = path.prob(v)
            value += mass * np.prod(x[list(v)])
            for j in v:
                true[j] += mass * np.prod(x[[k for k in v if k != j]])
        assert abs(value - base) < 1e-12
        assert np.allclose(grad, true, atol=1e-12, rtol=0.0)
    assert abs(path.solve(np.ones(n))[0] - 1.0) < 1e-12


def test_finite_clock():
    scipy = pytest.importorskip("scipy.linalg")
    g = np.random.default_rng(108)
    for n in (1, 4, 10):
        p = random_path(g, n)
        x = g.random(n)
        gen = np.zeros((n + 1, n + 1))
        gen[:n, :n] = p.step * x - np.eye(n)
        gen[:n, -1] = p.stop
        for t in (0.0, 0.1, 1.0, 2.0, 8.0, 128.0):
            y = (np.r_[p.start * x, 0.0] @ scipy.expm(t * gen))[-1]
            assert abs(y - p.partial(x, t)) < 1e-12
        assert abs(y - p.solve(x)[0]) < 1e-12


def test_mark_law_counterexample():
    a = np.array([0.5, 0.5, 0.0])
    b = np.zeros((3, 3))
    b[0, 2] = 1.0
    left = Path(a, b, np.array([0.0, 1.0, 1.0]))
    right = Path(a, b[[1, 0, 2]], np.array([1.0, 0.0, 1.0]))
    assert np.array_equal(left.solve(np.ones(3))[1], right.solve(np.ones(3))[1])
    assert [r.completion([0]) for r in (left, right)] == [0.0, 0.5]


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 7])
def test_credit_proof(degree):
    g = np.random.default_rng(51 + degree)
    path = random_path(g, 8)
    for allow in (np.ones(8), g.random(8) > 0.2):
        credit = path.credits(degree, allow)
        true = np.zeros(8)
        for k in range(1, degree + 1):
            for v in combinations(np.where(allow)[0], k):
                p = path.prob(v)
                true[list(v)] += p / k
                assert credit[list(v)].sum() + 1.0e-12 >= path.completion(v)
        assert np.allclose(credit, true, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_exact_joint_plans(n):
    g = np.random.default_rng(3102 + n)
    words = g.integers(30, 200, n)
    laws = [random_path(g, n) for _ in range(4)]
    for cap in ((0, 0, 0), (90, 175, 320), (250, 500, 700), (1000, 1000, 1000)):
        bounded = solve(laws, words, cap)
        direct = solve(laws, words, cap, False)
        assert np.array_equal(bounded[0], direct[0])
        assert np.array_equal(bounded[1], direct[1])
        assert np.all(bounded[2][:, 0] <= direct[2][:, 0])
        for k, p in enumerate(laws):
            val, which, count = search_small(p, words, cap)
            assert abs(val - sum(direct[1][k])) < 1e-10
            assert np.array_equal(which, direct[0][k])
            assert count == direct[2][k, 0]
            assert np.allclose(bounded[4][k], p.credits(4, words <= cap[-1]))
            for slot, size in enumerate((1, 2, 4)):
                free = indices(int(direct[3][k, slot]), n)
                assert len(free) <= size and sum(words[i] for i in free) <= cap[slot]
                value = p.completion(free)
                assert value + 1.0e-10 >= direct[1][k, slot]
                for i in range(size + 1):
                    for items in combinations(range(n), i):
                        if sum(words[j] for j in items) <= cap[slot]:
                            assert value + 1e-10 >= p.completion(items)


def test_ties_and_adaptive_work():
    g = np.random.default_rng(95)
    n = 25
    a = np.ones(n) / n
    laws = [Path(a, np.zeros((n, n)), np.ones(n))]
    laws.extend(random_path(g, n, True) for _ in range(6))
    laws.append(Path(np.arange(1, n + 1) / sum(range(1, n + 1)), np.zeros((n, n)), np.ones(n)))
    words = np.ones(n, dtype=int)
    adaptive = solve(laws, words)
    direct = solve(laws, words, screen=False)
    assert np.array_equal(adaptive[0], direct[0])
    assert np.array_equal(adaptive[1], direct[1])
    assert tuple(adaptive[0][0]) == (1, 3, 15)
    assert adaptive[2][-1, 0] < direct[2][-1, 0] / 10


def test_checks():
    with pytest.raises(ValueError):
        Path(np.array([1.0, 0.0]), np.eye(2), np.zeros(2))
    p = random_path(np.random.default_rng(10), 5)
    for bad in ([2] * 5, [-1] * 5, [0] * 6):
        with pytest.raises(ValueError):
            p.solve(bad)
    with pytest.raises(ValueError):
        solve([p], [1, 1, 1, 1, 1], (170, 120, 160))
    with pytest.raises(ValueError):
        solve([p], [1.0, 1.0, 1.0, 1.0, 1.0])
