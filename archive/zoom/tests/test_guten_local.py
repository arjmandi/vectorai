from itertools import product

import numpy as np

from src.guten_acquire import Quote, Reader, calls, whole
from src.guten_inspect import Problem, inspect, minimum
from src.guten_local import bits, local_minimum
from tests.test_guten_display import panel
from tests.test_guten_inspect import one


def test_arbitrary_bitsets():
    assert tuple(bits(1 + (1 << 74) + (1 << 391))) == (0, 74, 391)


def test_same_bound_by_three_methods():
    rng = np.random.default_rng(349)
    for _ in range(80):
        k = int(rng.integers(1, 7))
        n = 27
        a = rng.integers(n, size=k)
        b = np.array([rng.integers(i + 1, min(i + 9, n) + 1) for i in a])
        cap = rng.integers(0, 10, k)
        charges = rng.integers(1, 5, k)
        p = Problem(a, b, cap, n, [3, 7, 10])
        replies = [one(x, y, rng.integers(c + 1)) for x, y, c in zip(a, b, cap, strict=True)]
        choice = inspect(p, replies.__getitem__)
        best_price = charges.sum()
        for v in product([False, True], repeat=k):
            paid = {j: replies[j] for j, u in enumerate(v) if u}
            cand, pressure = p.upper(paid)
            if not pressure.any():
                best_price = min(best_price, charges[list(paid)].sum())
        a = minimum(p, replies, charges, choice.order)
        b = local_minimum(p, replies, charges, choice.order)
        assert a.cost == b.cost == best_price
        assert b.peak <= 2**b.width


def test_difficult_crowded_case():
    z, n, _ = panel()
    for i in range(len(z["left"])):
        p = Quote.from_bank(z, i, n).problem("cap2")
        a = calls(p, Reader(z, i))
        terms, _ = whole(p, Reader(z, i))
        prices = z["reader_work"][i, :, 0]
        record = local_minimum(p, terms, prices, a.order)
        assert record.width <= 5 and record.tested <= 32 * 2**5
        assert record.cost <= a.price(prices)


def test_large_disconnected_book():
    k = 300
    left = np.arange(k) * 10
    p = Problem(left, left + 5, [3] * k, k * 10, [7, 13])
    replies = [one(int(x), int(x) + 1, 2) for x in left]
    proof = local_minimum(p, replies, np.ones(k, int))
    assert proof.width <= 3 and proof.tested <= 8 * k
