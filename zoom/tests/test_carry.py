from functools import cache
from itertools import product

import numpy as np
import pytest

from src.carry import DEPTH, MARGIN, PRICE, build, compare_order, evaluate, observed_view, verify


def reference(orders, cost, prior, slack):
    """Slow set operations. No integer state index or polynomial approximation."""
    menus = [[frozenset(x[:d].tolist()) for x in orders] for d in DEPTH]

    @cache
    def read(t, same, shown):
        if t == 3:
            return 0.0
        choices = []
        new = shown.union(*(menus[t][m] for m in same))
        if len(new) <= DEPTH[t] + slack[t]:
            choices.append(read(t + 1, same, new))
        for j in range(3):
            yes = frozenset(v for v in same if v & (1 << j))
            no = same - yes
            if yes and no:
                price = PRICE[t] * sum(prior[m] for m in same) * cost[j]
                choices.append(price + read(t, yes, shown) + read(t, no, shown))
        return min(choices)

    best = np.inf
    for schedule in product(range(4), repeat=3):
        good = True
        for state in range(8):
            shown = set()
            for t in range(3):
                known = sum(1 << j for j in range(3) if schedule[j] <= t)
                for m in range(8):
                    if m & known == state & known:
                        shown.update(menus[t][m])
                good &= len(shown) <= DEPTH[t] + slack[t]
        if good:
            best = min(best, sum(PRICE[t] * cost[j] for j, t in enumerate(schedule) if t < 3))
    return read(0, frozenset(range(8)), frozenset()), best


def data(seed, n=1):
    rng = np.random.default_rng(seed)
    given = np.tile(np.arange(32, dtype="i"), (n, 8, 1))
    for book in given:
        for v in book:
            for j in (7, 15, 31):
                v[j] = j + 32 * rng.integers(3)
    p = rng.dirichlet(np.ones(8), size=n)
    cost = rng.integers(3, 385, size=(n, 3))
    return given, p, cost


@pytest.mark.parametrize("seed", range(19))
@pytest.mark.parametrize("slack", list(MARGIN.values()))
def test_exact_against_independent_enumeration(seed, slack):
    orders, p, cost = data(seed)
    r, a = build(orders, p, cost, slack)
    out = verify(orders, p, cost, slack, r, a)
    optimal, fixed = reference(orders[0], cost[0], p[0], slack)
    assert a[0, 0] == pytest.approx(optimal)
    assert out.forecast[0, 1] == pytest.approx(fixed)
    for m in range(8):
        views = list(observed_view(orders, np.array([m]), out.known[:, 2, m]))
        for t, view in enumerate(views):
            assert out.shown[0, 2, m, t] == view.sum()
            assert view[0, orders[0, m, : DEPTH[t]]].all()
            assert t == 0 or np.all(view[views[t - 1]])
            if slack == (0, 0, 0):
                assert view.sum() == DEPTH[t]


def test_optimum_asks_early_for_future_space():
    orders = np.tile(np.arange(32, dtype="i"), (1, 8, 1))
    for m, o in enumerate(orders[0]):
        o[7] = 40 + (m & 1)
        o[15] = 42 + ((m >> 1) & 1)
    args = orders, np.full((1, 8), 0.125), np.array([[2, 12, 100]]), (1, 1, 1)
    routes, a = build(*args)
    out = verify(*args, routes, a)
    assert a[0, 3] == 1
    assert a[0, 0] == 2
    # Cheapest first wastes a later purchase of p as x alternatives cannot be dropped.
    assert out.forecast[0, 3] == 7
    assert out.forecast[0, 4] == 6
    assert np.all(out.known[0, 2, :, 0] == 1)


def test_adaptivity_separation():
    orders = np.tile(np.arange(32, dtype="i"), (1, 8, 1))
    for m, o in enumerate(orders[0]):
        o[7] = 40 if m & 1 else 41 + ((m >> 1) & 1)
    args = orders, np.full((1, 8), 0.125), np.ones((1, 3), int), (0, 0, 0)
    out = verify(*args, *build(*args))
    assert out.forecast[0, 1] == 2
    assert out.forecast[0, 2] == 1.5


def test_reject_lookahead_and_duplicated_calls():
    orders = np.tile(np.arange(32, dtype="i"), (1, 8, 1))
    args = orders, np.full((1, 8), 0.125), np.ones((1, 3), int), (0, 0, 0)
    r, a = build(*args)
    assert a[0, 0] == 0
    assert not r[0, 2].any()
    r[0, 2, 0, 0, 0] = 1
    with pytest.raises(ArithmeticError, match="before purchase"):
        verify(*args, r, a)
    r[0, 2, :, 0, :2] = 1
    with pytest.raises(ArithmeticError, match="Duplicate"):
        verify(*args, r, a)


def test_grade_exact_and_extra():
    n = 3
    orders, p, cost = data(772, n)
    flags = np.zeros((n, 512), "u1")
    flags[:, 0] = 1
    flags[:, 10] = 2
    rates = np.array([2, 2, 2])
    lengths = np.ones_like(flags, dtype="i")
    out = verify(orders, p, cost, (1, 2, 4), *build(orders, p, cost, (1, 2, 4)))
    shown = observed_view(orders, np.ones(n, int), out.known[:, 2, 1])
    val = evaluate(shown, flags, rates, lengths)
    np.testing.assert_array_equal(val[:, :, 0], out.shown[:, 2, 1])
    np.testing.assert_array_equal(val[:, :, 0], val[:, :, 1])
    np.testing.assert_array_equal(val[0, :, 3], [0.5, 1.0, 1.0])
    plain = compare_order(np.tile(np.arange(512), (n, 1)), out.shown[:, 2, 1])
    np.testing.assert_array_equal(evaluate(plain, flags, rates, lengths), val)


@pytest.mark.parametrize("index", [0, 1, 2, 3])
def test_bad_inputs(index):
    a = [*data(23), np.array([0, 2, 4])]
    a[index].flat[0] = -1
    with pytest.raises(ValueError):
        build(*a)


def test_nonmonotone_allowance():
    with pytest.raises(ValueError):
        build(*data(22), (0, 2, 1))
