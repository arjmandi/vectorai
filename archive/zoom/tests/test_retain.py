from itertools import product

import numpy as np
import pytest

from src.elastic import SCALE, measure, weight
from src.retain import (
    BONUS,
    FLOORS,
    POWERS,
    Local,
    Policy,
    anchor,
    choices,
    choose,
    compare_one,
    success,
    transformed,
)


@pytest.mark.parametrize("seed", range(240))
def test_menu(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 6))
    k = int(g.integers(1, 8))
    floor = g.integers(0, k, n)
    values = g.integers(0, int(g.choice([3, 5, 50, 2**40])), (n, k))
    budget = int(g.integers(floor.sum(), k * n + 1))
    options = np.array(list(product(*(range(t, k) for t in floor))))
    options = options[options.sum(1) <= budget]
    worth = values[np.arange(n), options].sum(1)
    target = worth.max()
    cost = options[worth == target].sum(1).min()
    for cut in (False, True):
        z = choose(values, floor, budget, cut)
        assert z.value == target and z.widths.sum() == cost
        assert z.lower <= z.value <= z.upper
        assert z.kept <= z.items


@pytest.mark.parametrize("seed", range(100))
def test_signals(seed):
    g = np.random.default_rng(seed)
    n, k = int(g.integers(1, 5)), int(g.integers(1, 4))
    c = g.integers(1, 5, n)
    w = weight(g.uniform(size=(n, k)))
    budget = int(g.integers(0, n * 8 + 1))
    cap = 6
    items = np.array(list(product((False, True), repeat=w.size))).reshape(-1, n, k)
    paid = measure(items, c)
    valid = (paid <= cap).all(1) & (paid.sum(1) <= budget)
    items = items[valid]
    base = items[g.integers(len(items))]
    local = Local(w, c, base, cap)
    value = (w * items).sum(1)
    chance = success(value)
    prior = success((w * base).sum(0))
    for f in FLOORS:
        a = Policy(int(g.choice(POWERS)), int(g.choice(BONUS)), f)
        mask, fit = local.assign(a, budget)
        obligations = chance >= prior * max(f, 0) / 100 - 1e-12
        if f:
            obligations &= (~base.any(0)) | items.any(1)
        v = transformed(value.T, w.sum(0), a.power / 100).T + chance * a.bonus / 100
        scores = np.floor(v * SCALE + 0.5).sum(1)
        assert fit.value == scores[obligations.all(1)].max()
        assert np.any((items == mask).all((1, 2)) & obligations.all(1))


@pytest.mark.parametrize("seed", range(25))
def test_paths(seed):
    g = np.random.default_rng(seed)
    n, k = 15, 6
    p = g.uniform(size=(n, k))
    c = g.integers(5, 90, n)
    ids = choices()
    sample = g.choice(list(ids), 12, replace=False)
    subset = {q: ids[q] for q in sample}
    result = dict((name, masks) for name, masks, _ in compare_one(p, c, subset))
    ref = result["fixed"]
    cap = measure(ref, c).sum(1)
    w = weight(p)
    for k, masks in result.items():
        assert (masks[:-1] <= masks[1:]).all()
        assert (measure(masks, c).sum(1) <= cap).all()
        if k in ("reserve", "cheapest", "anchorlog"):
            assert np.all(ref[0].any(0) <= masks[0].any(0))
        if k == "cheapest":
            assert np.all(anchor(w, c, ref[0], True) <= masks[0])
        if k in subset:
            d = max(subset[k].floor, 0) / 100
            assert np.all(success((masks * w).sum(1)) >= d * success((ref[0] * w).sum(0)) - 1e-12)


def test_errors():
    for table, m, b in (
        ([[2]], [-1], 1),
        ([[1, 2]], [1], 0),
        ([[2**41]], [0], 1),
        ([[0.5]], [0], 2),
        ([[-1]], [0], 1),
        ([[3]], [1], 1),
    ):
        with pytest.raises(ValueError):
            choose(table, m, b)
    with pytest.raises(ValueError):
        Policy(1, 0, 50).check()
    with pytest.raises(ValueError):
        Local(np.zeros((1, 1)), np.array([3]), np.array([[True]]), 5)
