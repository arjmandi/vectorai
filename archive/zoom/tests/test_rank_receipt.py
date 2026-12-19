from itertools import product

import numpy as np
import pytest

from src.flip_price import crossing
from src.purchase_cert import fill
from src.rank_bracket import SPLITS
from src.rank_receipt import allocate


@pytest.mark.parametrize("seed", range(124))
def test_full_receipts_with_ties_skips_and_unusual_likelihoods(seed):
    g = np.random.default_rng(seed)
    n = 2 + seed % 11
    m = 1 + int(g.integers(16))
    block = 1 + int(g.integers(6))
    k = 1 + seed % 11
    size = 1 + seed % 8
    power = [0.0, 0.5, 1.0, 1.5][seed % 4]
    if seed % 3 == 0:
        a, b = g.dirichlet(np.full(size, 0.18), (2, n, m))
        p = g.dirichlet(np.full(m + 1, 0.18), n)
    else:
        a, b = g.integers(0, 4, (2, n, m, size)).astype(float)
        a[:, :, 0] += 1
        b[:, :, -1] += 1
        a /= a.sum(-1, keepdims=True)
        b /= b.sum(-1, keepdims=True)
        p = g.integers(0, 5, (n, m + 1)).astype(float)
        p[:, -1] += 1
        p /= p.sum(1, keepdims=True)
    scores = np.maximum(crossing(p, a, b, k), 0.0)
    cost = g.integers(1, 18, (n, m))
    budget = g.integers(0, block * m * 10, ((n + block - 1) // block,))
    expected = []
    for i, v in enumerate(budget):
        s = slice(i * block, (i + 1) * block)
        expected.append(fill((scores[s] / cost[s] ** power).ravel(), cost[s].ravel(), v))
    ref = np.concatenate(expected).reshape(n, m)
    for rule in SPLITS:
        guess = None if seed % 5 == 1 else g.normal(size=(n, m))
        cfg = dict(
            scheme=rule,
            start=seed % 5 + 1,
            stop=64,
            factor=[1, 2, 4, 8][seed % 4],
            block=block,
            power=power,
            k=k,
            proposal=guess,
        )
        r = allocate(p, a, b, cost, budget, **cfg)
        check = allocate(p, a, b, cost, budget, reuse=False, **cfg)
        np.testing.assert_array_equal(r.paid, ref)
        np.testing.assert_array_equal(check.paid, ref)
        np.testing.assert_array_equal(r.first, check.first)
        np.testing.assert_array_equal(r.visits, check.cells)
        np.testing.assert_array_equal(r.passes, check.passes)
        assert np.all(r.initial <= r.cells) and np.all(r.cells <= r.events)


@pytest.mark.parametrize("start,factor", list(product([1, 4, 32, 128], [1, 2, 4])))
def test_repeated_uniform_votes(start, factor):
    p = np.full((17, 33), 1 / 33)
    p[0] = 0
    p[0, -1] = 1.0
    a, b = np.array([0.78, 0.22, 0.0]), np.array([0.2, 0.3, 0.5])
    cost = np.full((len(p), 32), 10)
    cap = [1619, 510, 160]
    r = allocate(p, a, b, cost, cap, block=7, start=start, factor=factor)
    exact = np.maximum(crossing(p, a, b), 0.0)
    for j, u in enumerate(cap):
        s = slice(j * 7, (j + 1) * 7)
        ref = fill((exact[s] / np.sqrt(cost[s])).ravel(), cost[s].ravel(), u)
        np.testing.assert_array_equal(r.paid[s].ravel(), ref)


@pytest.mark.parametrize(
    "wrong",
    [
        dict(fee=[1, 2]),
        dict(budget=[-1]),
        dict(block=0),
        dict(factor=0),
        dict(proposal=[[np.nan, 1]]),
        dict(reuse=1),
        dict(power=1.1),
        dict(scheme="wrong"),
        dict(pad=-1.0e-10),
        dict(stop=10**7),
    ],
)
def test_bad_options(wrong):
    with pytest.raises(ValueError):
        allocate(
            [[0.4, 0.2, 0.4]],
            [0.5, 0.5],
            [0.6, 0.4],
            **dict(dict(fee=[[1, 2]], budget=[2]), **wrong),
        )
