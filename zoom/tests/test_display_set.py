from itertools import combinations

import numpy as np
import pytest
from scipy.special import softmax

from src.coalition import Distribution
from src.display_set import MODES, prefix, price, solve


def problem(seed, p, d, ties=False):
    rng = np.random.default_rng(seed)
    t = np.tril(rng.random((1, 5, 5)))
    t[:, 0] = 0
    t /= t.sum()
    prior = softmax(rng.normal(size=(1, 5, d)), axis=2)
    u = 2.0 ** rng.integers(-2, 3, (1, d, p)) if ties else np.exp(rng.normal(size=(1, d, p)) * 3)
    return Distribution.from_components(u, t, prior)


def exhaustive(case, cuts, alpha):
    order = np.argsort(-case.share[0], kind="stable")
    return max(case.gain(0, v, cuts, alpha)[0] for v in combinations(order, cuts[-1]))


@pytest.mark.parametrize("seed", range(200))
def test_posterior(seed):
    p = 5 + seed % 6
    r = 1 + (seed // 6) % p
    cuts = tuple(sorted({1, r, min(3, r)}))
    alpha = [0.0, 0.5, 2.4][seed % 3]
    d = problem(seed, p, 1 + (seed % 7), seed % 4 == 0)
    best = exhaustive(d, cuts, alpha)
    for mode in MODES:
        for nodes in [0, 1, 7, 50000]:
            seq, b = solve(d, alpha, cuts, mode, nodes, tol=1e-13, swaps=(seed + nodes) % 2 == 0)
            direct = d.gain(0, seq[0], cuts, alpha)[0]
            assert abs(direct - b["value"][0]) < 1e-11
            assert -1e-11 <= best - direct <= b["upper"][0] - direct + 1e-11
            assert b["root"][0] + 1e-11 >= best
            assert b["nodes"][0] <= nodes
            if nodes == 50000:
                assert abs(best - direct) < 1e-11


@pytest.mark.parametrize("seed", range(44))
def test_exchange(seed):
    case = problem(seed, 17, 5, seed % 2 == 0)
    local, b = solve(case, only=True, swaps=True)
    choice = set(local[0])
    order = np.argsort(-case.share[0], kind="stable")
    assert b["value"][0] >= b["initial"][0] - 1e-11
    for i in choice:
        for j in set(order) - choice:
            win = choice - {i} | {j}
            v = [u for u in order if u in win]
            assert case.gain(0, v)[0] <= b["value"][0] + 1e-11


def pair_fixture(sets, probs, p):
    c = np.zeros((1, 5, 5))
    c[:, 2, 2] = 1.0
    topic = np.broadcast_to(probs, (1, 5, len(probs)))
    x = np.full((1, len(probs), p), 1e-22)
    for i, ids in enumerate(sets):
        x[0, i, list(ids)] = 1
    return Distribution.from_components(x, c, topic)


def test_wrong_marginals():
    case = pair_fixture([(0, 1), (2, 3), (2, 4)], [0.4, 0.31, 0.29], 5)
    seq, b = solve(case, alpha=0, cuts=[2])
    assert b["initial"][0] < 1e-15
    assert b["value"][0] == pytest.approx(0.4)
    assert set(seq[0]) == {0, 1}


def test_wrong_local():
    pairs = [(0, 1), (2, 3), (2, 4), (3, 5)]
    case = pair_fixture(pairs, [0.31, 0.27, 0.21, 0.21], 6)
    local, b = solve(case, alpha=0, cuts=[2], only=True, swaps=True)
    seq, r = solve(case, alpha=0, cuts=[2], swaps=True)
    assert set(local[0]) == {2, 3}
    assert b["value"][0] == pytest.approx(0.27)
    assert set(seq[0]) == {0, 1}
    assert r["value"][0] == pytest.approx(0.31)


def test_null():
    d = problem(46, 512, 1)
    seq, b = solve(d)
    assert b["retained"][0] == 8 and b["nodes"][0] == 0
    np.testing.assert_array_equal(seq, np.argsort(-d.share)[:, :8])


def test_sanity():
    d = problem(91, 16, 5)
    with pytest.raises(ValueError):
        solve(d, alpha=-1)
    with pytest.raises(ValueError):
        solve(d, budget=-1)
    for cuts in [[], [5, 3], [0, 2], [13], [1.5, 2.5]]:
        with pytest.raises(ValueError):
            price(cuts, 0.2)
    with pytest.raises(ValueError):
        prefix(np.array([[0, 0]]), np.array([[2, 1, 0]]))
    np.testing.assert_array_equal(
        prefix(np.array([[0, 2]]), np.array([[2, 3, 1, 0]])), [[0, 2, 3, 1]]
    )
