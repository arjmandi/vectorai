from itertools import product

import numpy as np
import pytest
from test_recovery import Model, example

from src.opportunity import fees
from src.radius import ALL, Offer
from src.radius_buy import LAWS, POLICIES, SCORES, Policy, choose_final, decisions, dominance
from src.radius_service import serve
from src.recovery import OPEN, TARGETS, Context, begin


@pytest.mark.parametrize("seed", range(200))
def test_legal_access(seed):
    g, a = example(seed, 7)
    c = Context(a)
    k = Policy(
        g.choice(["fixed0", "fixed1", "fixed3", "fixed4", "tuple-64", "local-80", "answer-96"]),
        g.choice(LAWS),
        g.choice(POLICIES),
        int(g.choice([0, 47, 114, 128, 160, 197, 400, 4096])),
        int(g.choice([0, 3, 7, 15, 31])),
        g.choice(SCORES),
    )
    models = {name: Model() for name in (*OPEN, *TARGETS, *ALL)}
    costs = fees(a["lengths"], a["question"])
    raw = g.normal(size=(*costs.shape, 5)).astype("f")
    raw[:, :, :, 0] = g.integers(1, 40, costs.shape)
    raw[:, :, :, 1] = raw[:, :, :, 0] + g.integers(1, 7, costs.shape)
    visited = np.zeros_like(costs)

    def pay(i, j, w):
        np.add.at(visited, (i, j, w - 1), 1)
        assert visited.max() == 1 and (costs * visited).sum() <= k.cap * c.n
        return raw[i, j, w - 1], costs[i, j, w - 1]

    result = serve(a, k, models, pay)
    y = result.answer
    p = y.rank
    old = result.incumbent
    assert (p[old] == c.first[old]).all()
    assert (result.second[c.r[~old], p[~old]] > 0).all()
    assert np.array_equal(y.tokens, (costs * visited).sum((1, 2)))
    assert np.array_equal(y.visits, visited.sum((1, 2)))
    assert result.expense + result.second_expense == y.tokens.sum()
    assert (visited.sum(2) <= 1 + (np.arange(c.m) == c.first[:, None])).all()
    repeat = result.second[c.r, c.first]
    assert ((repeat == 0) | (repeat > result.opening)).all()
    if k.mode == "once":
        assert not repeat.any()
    free = y.paid == 0
    assert (free <= old).all()
    assert np.array_equal(y.left[free], a["starts"][c.r[free], p[free]])
    assert np.array_equal(y.left[~free], raw[c.r[~free], p[~free], y.paid[~free] - 1, 0])
    # A decision must be invariant to changes of every unrequested result.
    before = visited.copy()
    visited[:] = 0
    raw[before == 0] = np.nan
    check = serve(a, k, models, pay)
    np.testing.assert_array_equal(visited, before)
    np.testing.assert_array_equal(check.answer.left, y.left)
    np.testing.assert_array_equal(check.answer.rank, y.rank)


@pytest.mark.parametrize("seed", range(65))
def test_integer(seed):
    g, a = example(seed, 1)
    c = Context(a)
    w = np.zeros(1, "i")
    q = Offer(c, w, begin(c, w, None))
    prob = np.zeros_like(c.costs, dtype=float)
    prob[0, :3] = g.integers(0, 200, (3, 4)) / (2**18)
    votes = np.rint(prob * 2**18).astype(int) * q.valid
    cap = int(g.integers(52, 600))
    best = 0
    for v in product(range(5), repeat=3):
        if sum(c.costs[0, j, t - 1] for j, t in enumerate(v) if t) <= cap:
            best = max(best, sum(votes[0, j, t - 1] for j, t in enumerate(v) if t))
    chosen, expense, (gain, upper, floor) = decisions(q, prob, [c.r], "core", cap, 0)
    assert round(gain * 2**18) == best
    assert upper >= gain >= floor and expense[0] <= cap and not chosen[:, 3:].any()
    assert dominance(q, prob)["dominated"] <= q.valid.sum()
    _, _, (rounded, bound, low) = decisions(q, prob, [c.r], "round", cap, 0)
    assert low == rounded == floor and bound == upper


def test_free_backup():
    _, a = example(72, 3)
    c = Context(a)
    w = np.zeros(3, "i")
    q = Offer(c, w, begin(c, w, None))
    x = np.zeros_like(c.full)
    x[:, :2] = 4
    low = np.zeros((*x.shape, 2))
    base = np.ones((3, 2))
    loc, width, yes = choose_final(q, x, base, low)
    assert yes.all() and not width.any() and (loc == c.first[:, None]).all()
    low[:, 0, 0] = np.nan
    with pytest.raises(ValueError):
        choose_final(q, x, base, low)
    with pytest.raises(ValueError):
        decisions(q, np.zeros_like(c.costs, "d"), [c.r, c.r], "core", 512, 0)


@pytest.mark.parametrize("seed", range(50))
def test_oracle_credit(seed):
    g = np.random.default_rng(seed)
    n, m = 13, 5
    gold = g.integers(0, m + 1, n)
    first = g.integers(0, m, n)
    current = g.uniform(size=n) * (gold == first)
    score = g.uniform(size=(n, m)) * (gold[:, None] == np.arange(m))
    gain = np.maximum(0, score - current[:, None])
    for mask in product((False, True), repeat=m):
        paid = score * np.array(mask)
        np.testing.assert_allclose(np.maximum(current, paid.max(1)), current + (gain * mask).sum(1))
