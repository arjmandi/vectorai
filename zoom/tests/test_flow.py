from itertools import product

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from experiments.common import bootstrap, hull, score
from src.confidence import decisions, resolve, scores, threshold, unsafe_max
from src.flow import advance, lazy, penalty, replay, rhs


@pytest.mark.parametrize("size", [1, 3, 8, 41])
def test_gradient_matches_numerical_integration(size):
    rng = np.random.default_rng(size)
    b = rng.normal(size=size)
    likelihood = -rng.random(size) * 3
    x = advance(b, likelihood, 0)
    y = solve_ivp(lambda _, p: rhs(p, likelihood), [0, 1], x, rtol=1e-10, atol=1e-12)
    assert np.allclose(y.y[:, -1], advance(b, likelihood), atol=1e-8)
    assert np.allclose(rhs(x, likelihood).sum(), 0)
    assert abs(rhs(x, likelihood) @ likelihood - x @ (likelihood - x @ likelihood) ** 2) < 1e-10
    assert np.allclose(advance(b + 1, likelihood - 2), advance(b, likelihood))


@pytest.mark.parametrize("t", [0.0, 0.01, 1.0, 10.0])
def test_all_ties_and_all_winners(t):
    for n in range(1, 6):
        b = np.array([sorted(x, reverse=True) for x in product(range(2), repeat=n)], float)
        for loss in product([0.0, -1.0, -5.0], repeat=n):
            ll = np.broadcast_to(loss, b.shape)
            win, num = replay(b, ll, t)
            idx = np.argsort(-(b + t * ll), axis=1, kind="stable")
            assert np.array_equal(win, idx[:, 0])
            assert np.all(win < num)
        for k in range(1, n + 1):
            for _i, prior in enumerate(b):
                calls = []
                corr = -np.arange(n, 0, -1).astype(float)

                def observe(j, calls=calls, corr=corr):
                    calls.append(j)
                    return corr[j], j**2

                best, count = lazy(prior, observe, t=t, k=k)
                order = np.argsort(-(prior + t * corr), kind="stable")[:k]
                assert [z[1] for z in best] == order.tolist()
                assert calls == list(range(count))
                assert max(order) < count
                assert [z[2] for z in best] == (order**2).tolist()


def test_lazy_does_not_evaluate_the_tail():
    def first(i):
        assert i == 0
        return -1.0, "checked"

    best, count = lazy([8.0, 7.0, 6.0], first)
    assert count == 1 and best[0][2] == "checked"


@pytest.mark.parametrize(
    "b,t,k", [([0, 1], 1, 1), ([np.inf], 1, 1), ([3, 1], -1, 1), ([0], 1, 2), ([], 1, 1)]
)
def test_bad_specs(b, t, k):
    with pytest.raises(ValueError):
        lazy(b, lambda i: (-1, 0), t, k)


def test_illegal_observation():
    for value in [np.nan, 1e-14, np.inf]:
        with pytest.raises(ValueError):
            lazy([3, 2], lambda i, v=value: (v, 0))
    with pytest.raises(ValueError):
        replay(np.array([[0, 1]]), np.array([[0, 0]]))


def test_penalty_numerically_stable():
    a = np.zeros((3, 8))
    a[:, 2] = [-1e5, 14, 1e5]
    y = penalty(a, 1.5, 14, 0.5)
    assert np.isfinite(y).all() and (y <= 0).all()
    assert y[1] == pytest.approx(-np.log(2))


def test_confidence_ties_are_conservative():
    assert np.isinf(threshold([1.0, 2.0], 0.05))
    assert threshold(np.arange(19.0), 0.05) == 18.0
    assert threshold(np.arange(4), 0.6) == 1.0
    with pytest.raises(ValueError):
        threshold([], 0)
    rng = np.random.default_rng(42)
    prior = -np.sort(rng.random((100, 8)), axis=1)
    o = rng.normal(size=(100, 8, 8))
    w = decisions(prior, o)
    c = scores(prior, o)
    u = unsafe_max(c, w)
    winner, depth = resolve(c, w, u[:, None])
    assert np.array_equal(winner, w[:, -1])
    assert np.all((depth <= 8) & (depth >= 1))
    for k in [1, 2, 7]:
        altered = o.copy()
        altered[:, k:] = 1e4
        assert np.array_equal(scores(prior, altered)[:, :k], c[:, :k])


def test_hull_includes_weak_intermediate_depth():
    value, i, j, p = hull([1, 2, 4], [0.4, 0.45, 1.0], 2)
    assert value == pytest.approx(0.6)
    assert (i, j) == (0, 2) and p == pytest.approx(2 / 3)


def test_metrics_on_aliases_and_clusters():
    assert score("The cat.", ["dog", "A Cat"]) == (1, 1.0)
    assert score("cat cat", ["cat"]) == (0, pytest.approx(2 / 3))
    assert bootstrap(np.ones(6), np.array([0, 0, 1, 1, 2, 3])) == [1.0, 1.0, 1.0]
