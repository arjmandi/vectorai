from itertools import product
from math import prod
from types import SimpleNamespace

import numpy as np
import pytest

from src.two_reader import select_positions
from src.two_worth import choose, ticket


@pytest.mark.parametrize("seed", range(200))
def test_offer_solver(seed):
    rng = np.random.default_rng(seed)
    n = 2 if seed % 2 else 4
    price = rng.random() * 0.06
    mins = rng.integers(1, 15, n)
    cards = [SimpleNamespace(cost=int(x)) for x in mins]
    rates = [ticket(*rng.random(3)) for _ in range(n)]
    setup = rng.integers(0, 10)
    for mode in ("joint", "gain", "risk", "whole"):
        best = (0, 0, 0)
        for mask in product((False, True), repeat=n):
            active = [i for i in range(n) if mask[i]]
            if not active or (mode == "whole" and len(active) != n):
                continue
            cost = setup + sum(cards[i].cost for i in active)
            if mode == "gain":
                add = sum(rates[i][1] - rates[i][0] for i in active)
            elif mode == "risk":
                add = sum(1 - rates[i][0] for i in active)
            else:
                add = prod(rates[i][int(mask[i])] for i in range(n)) - prod(t[0] for t in rates)
            best = max(best, (add - price * cost, -cost, -sum(1 << i for i in active)))
        expect = tuple(i for i in range(n) if -best[2] >> i & 1)
        assert choose(cards, rates, price, setup, mode) == expect


def test_complementary_reviews():
    a = [SimpleNamespace(cost=1)] * 2
    p = [(0.01, 0.95)] * 2
    assert choose(a, p, 0.1, 0) == (0, 1)
    assert choose(a, p, 0.1, 9) == ()
    assert choose(a, [(0.8, 0.8)] * 2, 0, 0) == ()
    with pytest.raises(ValueError):
        choose(a, p, -1, 0)
    assert select_positions(np.array([1.0, 1.0]), 1) == (0,)
    assert select_positions(np.array([-2.0, -4.0, 1.0]), 3) == (2,)
    assert select_positions(np.array([1.0, -4.0, 1.0]), 0) == (0, 2)
