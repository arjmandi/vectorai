from itertools import product

import numpy as np
import pytest

from experiments.potential_eval import utility
from src.views import connect, fill


def test_exact_path_agrees_with_full_product_on_random_graphs():
    rng = np.random.default_rng(42)
    graph = connect(
        [
            [(1,), (2,), (177,)],
            [(1, 2), (2, 177), (1, 3)],
            [(1, 2, 3), (1, 2, 177), (2, 177, 1), (3, 2, 177)],
        ]
    )
    triples = []
    for a, b, c in product(*[range(len(s)) for s in graph.vertices]):
        v = graph.read([a, b, c])
        if set(v[0]) <= set(v[1]) <= set(v[2]):
            triples.append((a, b, c))
    assert graph.paths == len(triples)
    for _ in range(100):
        scores = [rng.normal(size=len(s)) for s in graph.vertices]

        def score(t, scores=scores):
            return sum(q[item] for q, item in zip(scores, t, strict=True))

        assert np.isclose(score(graph.choose(scores)), max(map(score, triples)))
        assert score(graph.choose(scores, "greedy")) <= score(graph.choose(scores)) + 1.0e-10
        assert score(graph.choose(scores, "independent")) >= score(graph.choose(scores)) - 1.0e-10


def test_greedy_can_get_stuck():
    g = connect([[(1,), (2,)], [(1, 3), (2, 4)], [(1, 3, 5), (2, 4, 6)]])
    s = [np.array([3, 1]), np.array([1, 4]), np.array([2, 4])]
    assert g.choose(s) == [1, 1, 1]
    assert g.choose(s, "greedy") == [0, 0, 0]
    assert g.choose(s, "independent") == [0, 1, 1]


def test_extension_of_early_commitments():
    assert fill([13, 15, 20, 7], [1], [2, 1, 3, 0], 33) == (1, 3)
    with pytest.raises(ValueError):
        fill([40, 20, 40], [0, 2], [0], 41)
    with pytest.raises(ValueError):
        connect([[(1,)], [(2,)], [(1, 2)]])


def test_control_is_blind_to_the_new_models():
    v = [np.arange(12) * 0.1] * 3
    a = utility(v, v, mix=1.0)
    b = utility([j**2 for j in v], v, mix=1.0)
    assert np.array_equal(a, b)


def test_path_flow_matches_every_path_and_derivative_is_variance():
    graph = connect([[(1,), (2,)], [(1, 2), (2, 3), (1, 3)], [(1, 2, 3), (1, 2, 4), (1, 3, 7)]])
    triples = []
    for a, b, c in product(*[range(len(s)) for s in graph.vertices]):
        v = graph.read([a, b, c])
        if set(v[0]) <= set(v[1]) <= set(v[2]):
            triples.append((a, b, c))
    rng = np.random.default_rng(59)
    u = [rng.normal(size=len(s)) for s in graph.vertices]
    h = sum(x[q] for x, q in zip(u, np.array(triples).T, strict=True))
    for t in (0.0, 0.5, 2.0, 9.0, 1000.0):
        mass, mean, top = graph.flow(u, t)
        p = np.exp(t * (h - h.max()))
        p /= p.sum()
        assert np.isclose(top, p.max()) and np.isclose(mean, h @ p)
        for q, m in zip(np.array(triples).T, mass, strict=True):
            assert np.allclose(m, np.bincount(q, weights=p, minlength=len(m)))
        if 0.25 < t < 100.0:
            plus = graph.flow(u, t + 0.00001)[1]
            minus = graph.flow(u, t - 0.00001)[1]
            assert np.isclose((plus - minus) / 0.00002, p @ ((h - mean) ** 2))
