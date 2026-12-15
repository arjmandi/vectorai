from itertools import product
from math import prod

import numpy as np
import pytest

from src.fact_offer import Ticket, charge, cost, objective, subsets
from src.fact_prices import METHODS, fixed, jumps, schedule, upper


def group(rng, n):
    return tuple(
        Ticket(
            int(rng.integers(1, 25)),
            rng.uniform(),
            bool(rng.integers(4) == 0),
            rng.uniform(),
            rng.uniform(0, 0.2),
            rng.uniform(0, 0.15),
        )
        for _ in range(n)
    )


def exhaustive(g, method, price):
    best = None
    for s in range(1 << len(g)):
        slots = [t for i, t in enumerate(g) if s >> i & 1]
        if any(t.known for t in slots):
            continue
        work = sum(t.price for t in slots)
        if method == "joint":
            score = prod(
                min(1, max(0, t.good + t.gain - t.loss)) if s >> i & 1 else t.good
                for i, t in enumerate(g)
            )
        elif method in ("mass", "confidence"):
            score = sum(1 - t.prob for t in slots)
        elif method == "repairs":
            score = sum(t.gain for t in slots)
        elif method == "gain":
            score = sum(t.gain - t.loss for t in slots)
        else:
            assert method == "risk"
            score = sum(1 - t.good for t in slots)
        utility = score - price * (len(slots) if method == "confidence" else work)
        key = (utility, -work, -s)
        if best is None or key > best:
            best = key
    return -best[-1]


@pytest.mark.parametrize("seed", range(240))
def test_switches_match_exhaustive(seed):
    rng = np.random.default_rng(seed)
    g = group(rng, 2 + seed % 5)
    assert subsets(g)[-1] == charge(g, "all", 0)
    assert charge(g, "none", 0) == 0
    for method in METHODS:
        points = list(jumps(g, method))
        slopes = [2, *sorted({r for r, x in points}, reverse=True), 0]
        for a, b in zip(slopes, slopes[1:], strict=False):
            p = (a + b) / 2
            result = charge(g, method, p)
            assert result == exhaustive(g, method, p)
            assert cost(g, result) == sum(x for r, x in points if r > p)


@pytest.mark.parametrize("seed", range(72))
def test_price_limits(seed):
    rng = np.random.default_rng(seed)
    groups = [group(rng, 2 + (i % 2) * 2) for i in range(12)]
    for method in METHODS:
        last = -1
        for row in schedule(groups, method, (0, 1, 2, 5, 10, 25, 50, 100)):
            assert last <= row.tokens <= row.possible * row.pct // 100
            assert row.tokens == row.estimated
            last = row.tokens


def test_equal_cost_and_slope_and_frozen():
    assert upper([(0, 0), (1, 3), (1, 2), (2, 6), (3, 5), (4, 7)]) == [(0, 0), (2, 6), (4, 7)]
    a = Ticket(40, 0.3, False, 0.71, 0.2, 0.04)
    b = Ticket(40, 0.4, True, 0.42, 0.4, 0.1)
    g = (a, a, b, b)
    for rule in METHODS:
        levels = schedule([g], rule, (0, 25, 50, 99, 100))
        assert [x.tokens for x in levels] == [0, 0, 0, 0, 80]
    for i, j in product(range(4), range(16)):
        assert fixed(g, i, j) == j & 3
        assert fixed((b, a), i, j) == i & 2
    with pytest.raises(ValueError):
        fixed((a,), 1, 2)
    with pytest.raises(ValueError):
        charge(g, "joint", -1)
    with pytest.raises(ValueError):
        objective(g, 1, "unknown")


def test_joint_is_not_per_slot():
    a = Ticket(10, 0.1, False, 0.1, 0.5, 0.1)
    g = (a, a)
    # First upgrade alone gains 0.04 < 0.1. Together they gain 0.24 > 0.2.
    assert charge(g, "joint", 0.01) == 3
    assert list(jumps(g, "joint"))[0][0] == pytest.approx(0.012)
    assert charge(g, "joint", 0.02) == 0
