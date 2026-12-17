from itertools import product

import numpy as np
import pytest

from experiments.hickory_check import Enumeration, audit, graph
from experiments.hickory_design import study, support
from src.hickory import Design, Ground, Law, count


@pytest.mark.parametrize("seed", range(56))
def test_dense(seed):
    stats = audit(graph(seed), seed)
    assert stats["rank"] <= stats["vertices"] - stats["levels"] + 1
    assert stats["rank"] <= stats["paths"]


@pytest.mark.parametrize("n", range(2, 7))
def test_all_compatible(n):
    k = 3
    links = [np.ones((k, k), bool)] * (n - 1)
    first = Law.create(links)
    design = Design.on(first)
    assert count(links) == k**n
    for _, law, result in design.trace(first, 4):
        assert result.rank == 1 + n * (k - 1)
        assert result.relative == pytest.approx(1.0, abs=2.0e-12)
        for g in law.pair:
            np.testing.assert_allclose(g, 1 / (k * k))


def test_unreachable_and_repeated():
    links = [np.eye(4, dtype=bool)] * 3 + [np.array([[1], [0], [0], [1]], bool)]
    assert count(links) == 2
    stats = audit(links, 120)
    assert stats["rank"] == 2
    law = Law.create(links)
    assert Design.on(law).measure(law).relative == pytest.approx(1.0)
    for p in law.marginal[:-1]:
        np.testing.assert_array_equal(p, [0.5, 0, 0, 0.5])


def test_information_falls_when_ignoring_the_bridge():
    # Three allowed paths pass through distinct middle states. Copy the
    # same error across one endpoint and negate it at the next level.
    links = [np.eye(3, dtype=bool)] * 2
    law = Law.create(links)
    x = np.arange(3)
    y = (x, -x, np.zeros(3))
    np.testing.assert_allclose(np.concatenate(law.gradient(y)), 0.0)
    assert sum(np.var(s) for s in y) > 1.0


def test_long_path_counts_do_not_overflow():
    m = [np.ones((4, 4), bool)] * 704
    assert count(m) == 4**705
    p = Law.create(m)
    np.testing.assert_allclose(p.marginal[-1], [0.25] * 4)


def test_tiny_multiplicative_step():
    links = support(4, 5, 897)
    law = Law.create(links)
    rows = Enumeration(links)
    initial = rows.probability(law)
    design = Design.on(law)
    obj = design.measure(law)
    u = rows.steps(obj.steps) / obj.rank - 1
    eps = 1.0e-6
    next_law = rows.project(initial * (1 + eps * u))
    # d log det / dt = Var(leverage)/rank.
    measured = (design.measure(next_law).logdet - obj.logdet) / eps
    assert measured == pytest.approx(obj.rank * (initial @ np.square(u)), rel=1.0e-5, abs=1.0e-7)


def test_score_bound():
    rng = np.random.default_rng(16)
    links = support(4, 5, 421)
    g = Enumeration(links)
    law = Law.create(links)
    p = g.probability(law)
    design = Design.on(law).measure(law)
    for _ in range(24):
        r = g.z @ rng.normal(size=g.z.shape[1])
        center = r - p @ r
        bound = 2 * np.sqrt(max(0.0, design.peak - 1) * (p @ np.square(center)))
        assert np.ptp(r) <= bound + 1e-8


def test_vertex_finite_differences():
    links = support(5, 5, 123)
    rng = np.random.default_rng(79)
    base = rng.normal(size=(5, 5))
    bias = rng.normal(size=(5, 5))
    law = Law.create(links, base)
    fd = np.subtract(*[Law.create(links, base + h * bias).marginal for h in (1.0e-5, -1.0e-5)]) / (
        2.0e-5
    )
    np.testing.assert_allclose(law.gradient(bias), fd, atol=2.0e-10)


def test_irregular_graph():
    links = support(5, 6, 9)
    rows = list(study(links, "sample", 3, "example", count(links)))
    assert rows[-1]["relative"] < rows[0]["relative"]
    assert rows[-1]["rank"] == rows[0]["rank"]
    assert rows[-1]["gain"] > 0
    assert rows[-1]["pair_bytes"] == 4 * 6 * 6 * 8
    assert rows[-1]["efficiency"] <= 1 + 1e-10


def test_all_small_graphs():
    for mask in product([False, True], repeat=4):
        if any(mask):
            g = np.array(mask).reshape(2, 2)
            result = audit([g, g.T], 170, 1)
            assert result["paths"] == sum(g.sum(0) ** 2)


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        [np.ones((2, 2))],
        [np.zeros((1, 1), bool)],
        [np.zeros((2, 0), bool)],
        [np.ones((1, 2), bool), np.ones((1, 1), bool)],
        [np.array([[1, 0]], bool), np.array([[0], [1]], bool)],
    ],
)
def test_unavailable(invalid):
    with pytest.raises(ValueError):
        Law.create(invalid)


@pytest.mark.parametrize(
    "invalid",
    [
        [],
        [[[-1.0, 2.0]]],
        [[[0.0, 0.0]]],
        [[[1.0]], [[0.8], [0.2]]],
        [[[0.2, 0.8]], [[0.1], [0.9]]],
        [[[np.inf]]],
        [[[np.nan]]],
        [[1.0]],
        [[[0.5, 0.5]], [[1.0], [0.0]]],
    ],
)
def test_invalid_probabilities(invalid):
    with pytest.raises(ValueError):
        Law(invalid)


def test_unrepresentable():
    with pytest.raises(ArithmeticError):
        Law.create([np.ones((2, 2), bool)], [[0.0, 0.0], [-820.0, 0.0]])


def test_api():
    g = np.ones((2, 2), bool)
    law = Law.create([g])
    desc = Design.on(law)
    with pytest.raises(ValueError):
        next(desc.trace(law, -1))
    with pytest.raises(ValueError):
        law.gradient([np.ones(2)])
    with pytest.raises(ValueError):
        law.condition([np.full_like(g, np.inf, dtype=float)])
    with pytest.raises(ValueError):
        Ground.create(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        Ground.create(g).resistance(np.eye(2))
    with pytest.raises(ValueError):
        law.pair[0][0, 0] = 2.0
