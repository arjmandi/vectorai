import os
import shutil
from itertools import product

import numpy as np
import pytest

from src.claims import distribution, multiplicity
from src.coverage import OFFSETS
from src.effort import allocate
from src.runs import compile_runs

requires_cpp = pytest.mark.skipif(
    not shutil.which(os.environ.get("CXX", "c++")), reason="Needs C++ compiler"
)


def test_likelihood_overlap():
    x = np.arange(3, 22)[None]
    n = multiplicity(x, x * 0 + 2, x * 0 + 22)
    for i, k in enumerate(x[0]):
        for j, (o, length) in enumerate(OFFSETS):
            start = k - 2 + o
            assert n[0, i, j] == ((x - 2 <= start) & (x + 3 >= start + length)).sum()
    # With one posterior on absolute intervals, de-duplication preserves every mass.
    q = 1 / (30 * 5)
    logits = np.full(x.shape, np.log((q * 15) / (1 - q * 15)))
    v = distribution(logits, np.zeros_like(n), n)
    unique = {(i - 2 + o, sz) for i in x[0] for o, sz in OFFSETS}
    assert v.sum() == pytest.approx(len(unique) * q)


def test_one_query_fractional_bound():
    rng = np.random.default_rng(535)
    for _ in range(10):
        y = np.sort(rng.random((4, 5)), axis=1)
        for total in (0, 1, 3, 7, 9, 13, 16):
            use, gap = allocate(y, total)
            lower = y[np.arange(4), use].sum()
            exact = max(
                y[np.arange(4), p].sum() for p in product(range(5), repeat=4) if sum(p) == total
            )
            assert (
                lower <= exact + 1.0e-10 and lower + gap >= exact - 1.0e-10 and use.sum() == total
            )
            assert 0 <= gap <= 1.0


@requires_cpp
@pytest.mark.parametrize("price,opening", [(0.0, 0), (0.1, 0), (0.2, 2)])
@pytest.mark.parametrize("seam", [False, True])
def test_literal_budget(price, opening, seam):
    pytest.importorskip("pybind11")
    rng = np.random.default_rng(612)
    n = 10
    q = np.array([[2, 7]]) if seam else np.array([[2, 5, 7, 4]])
    boundaries = [0, 5, n] if seam else [0, n]
    cost = rng.integers(1, 4, size=n)
    mass = rng.random((*q.shape, 15))
    mass /= mass.sum()
    budgets = list(range(cost.sum() + 5))
    ids, score, spent, sites = compile_runs(q, boundaries, mass, budgets, cost, price, opening)

    def evaluate(mask):
        runs = sum(value and (i in boundaries or not mask[i - 1]) for i, value in enumerate(mask))
        coverage = sum(
            s
            for center, row in zip(q[0], mass[0], strict=True)
            for (o, size), s in zip(OFFSETS, row, strict=True)
            if all(mask[center - 2 + o : center - 2 + o + size])
        )
        return coverage - price * runs, cost @ mask + opening * runs

    allcosts = [evaluate(mask) for mask in product([0, 1], repeat=n)]
    for j, k in enumerate(budgets):
        best = max(point for point, c in allcosts if c <= k)
        pred = ids[0, j]
        value, used = evaluate(np.isin(np.arange(n), pred))
        assert used == spent[0, j] and used <= k
        assert value == pytest.approx(best) and value == pytest.approx(score[0, j])
