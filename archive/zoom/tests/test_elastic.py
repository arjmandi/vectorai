from itertools import product

import numpy as np
import pytest

from src.elastic import (
    CHECK,
    DIRECT,
    LIMITS,
    SCALE,
    TOPIC,
    WAYS,
    compare,
    measure,
    priced,
    reserve,
    trajectory,
)


def score(w, a, power):
    x = (a * w).sum(-2)
    if not power:
        return x
    missing = ((1 - a) * w).sum(-2)
    return np.exp(-power * missing) * (-np.expm1(-power * x)) / power


@pytest.mark.parametrize("seed", range(240))
def test_menu(seed):
    g = np.random.default_rng(seed)
    n = int(g.integers(1, 5))
    k = int(g.integers(1, 4))
    c = g.integers(1, 9, n)
    w = g.integers(0, 100, (n, k)) / 50
    power = float(g.choice([0, 0.25, 0.5, 1, 2, 4]))
    m = g.choice([-1, 0, 1], (n, k), p=[0.12, 0.8, 0.08])
    initial = c @ (m > 0)
    limits = initial + g.integers(0, int(c.sum()) + 1, k)
    cash = int(g.integers(int(initial.sum()), limits.sum() + 2))
    options = np.array(list(product([0, 1], repeat=w.size))).reshape(-1, n, k)
    cost = measure(options, c)
    possible = (
        (cost <= limits).all(1)
        & (cost.sum(1) <= cash)
        & (options >= m).all((1, 2))
        & ((m >= 0) | (options == 0)).all((1, 2))
    )
    possible_views = options[possible]
    rounded = np.floor(score(w, possible_views, power) * SCALE + 0.5).astype("i8").sum(1)
    target = rounded.max()
    a = priced(w, c, limits, cash, power, m, "core")
    b = priced(w, c, limits, cash, power, m, "full")
    t = priced(w, c, limits, cash, power, m, "round")
    assert a.value == b.value == target
    assert a.value == int((score(w, a.mask, power) * SCALE + 0.5).astype("i8").sum())
    assert a.lower == t.value <= a.value
    assert a.upper >= a.value * a.denom
    assert a.kept <= a.items
    assert a.spent == cost[possible][rounded == target].sum(1).min()
    assert ((m <= 0) | a.mask).all() and not (a.mask & (m < 0)).any()
    assert a.loss >= 0 and a.price >= 0
    assert t.loss + 1e-14 >= a.loss


@pytest.mark.parametrize("seed", range(32))
def test_simultaneous(seed):
    g = np.random.default_rng(seed)
    n, k = 3, 2
    c = g.integers(1, 7, n)
    p = g.uniform(size=(n, k))
    limits = np.broadcast_to(np.array([4, 8, 16])[:, None], (3, k))
    cash = np.array([5, 12, 16])
    win, paths, _, info = trajectory(p, c, cash, limits, 1.0)
    # Every item is absent, released at 0, at 1, or at 2.
    switch = np.array(list(product(range(4), repeat=n * k))).reshape(-1, n, k)
    views = switch[:, None] <= np.arange(3)[None, :, None, None]
    costs = (views * c[None, None, :, None]).sum(2)
    valid = (costs <= limits).all((1, 2)) & (costs.sum(2) <= cash).all(1)
    objective = np.floor(score(p, views[valid], 1.0) * SCALE + 0.5).sum((1, 2))
    assert info["value"] * SCALE <= objective.max() <= info["ceiling"] * SCALE
    assert np.isclose(info["gap"], info["ceiling"] - info["value"])
    assert sum(t.value for t in paths[win]) == info["value"] * SCALE
    for v in paths.values():
        assert np.all(v[0].mask <= v[1].mask) and np.all(v[1].mask <= v[2].mask)


@pytest.mark.parametrize("seed", range(52))
def test_routines(seed):
    g = np.random.default_rng(seed)
    n, k = int(g.integers(3, 25)), int(g.integers(1, 8))
    c = g.integers(1, 264, n)
    p = g.uniform(size=(n, k))
    if seed % 8 == 0:
        p = g.choice([0, 0.5, 1], size=(n, k))
    w = {name: g.uniform(size=k) for name in TOPIC}
    names = ("fixed", "elastic", "independent", *DIRECT, *CHECK)
    out, records = compare(p, c, names, w)
    fixed = out["fixed"]
    cap = measure(fixed, c).sum(1)
    for name in names:
        y = out[name]
        assert np.all(measure(y, c).sum(1) <= cap)
        if name != "wide":
            assert (measure(y, c) <= 4 * LIMITS[:, None]).all()
        if name != "independent":
            assert (y[:-1] <= y[1:]).all()
    assert records["elastic"]["way"] in WAYS
    assert np.array_equal(out["elastic"], out[records["elastic"]["way"]])
    assert np.all(out["reserve"] >= reserve(p, fixed))
    assert np.array_equal(fixed[0].any(0) & ~out["reserve"][0].any(0), np.zeros(k, bool))


@pytest.mark.parametrize("bad", [-1, np.inf, np.nan, 3e12])
def test_errors(bad):
    with pytest.raises(ValueError):
        priced([[bad]], [1], [2], 1, 1.0)
    with pytest.raises(ValueError):
        priced([[0.5]], [bad], [0], 1, 1.0)
    with pytest.raises(ValueError):
        priced([[0.5]], [1], [2], 1, bad)
    with pytest.raises(ValueError):
        compare(np.array([[bad]]), np.array([3]), ["fixed"])


def test_locked():
    with pytest.raises(ValueError):
        priced([[0.6]], [3], [1], 1, 1.0, [[1]])
    with pytest.raises(ValueError):
        priced([[0.6]], [3], [3], 1, 1.0, [[1]])
    with pytest.raises(ValueError):
        priced([[0.6]], [3], [3], 1, 1.0, [[2]])
    with pytest.raises(ValueError):
        priced([[0.6]], [3], [3], 1, 1.0, mode="other")
