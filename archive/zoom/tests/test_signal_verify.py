from fractions import Fraction
from math import log2

import pytest

from src.channel import SCALE, Entry
from src.channel_rates import GRID
from src.menu_bound import encode
from src.signal_game import Channel, groups, pack
from src.signal_search import fit, static
from src.signal_verify import bracket, capacity, extra, range_limit, verify_row


@pytest.mark.parametrize("k", range(2, 6))
def test_capacity(k):
    for e in range(0, (k - 1) * 1000 // k + 1, 3):
        q = e / 1000
        value = log2(k) + (1 - q) * log2(1 - q) + (q * log2(q / (k - 1)) if e else 0)
        a, b = capacity(k, e)
        assert a / GRID - 1e-14 <= value <= b / GRID + 1e-14
    for target in (0.12, 0.34, 0.55):
        x = int(target * GRID)
        left, right = range_limit(k, (x, x))
        assert right == left + 1 and capacity(k, left)[0] >= x > capacity(k, right)[1]


def test_refine():
    costs = {0: Fraction(9, 10), 500: Fraction(2)}
    assert bracket(costs, 75) == (None, 0)
    assert extra(costs, 90) == 250
    costs[1] = Fraction(91, 100)
    assert extra(costs, 90) is None
    assert bracket(costs, 90) == (0, 1)


@pytest.mark.parametrize("e", [0, 10, 40, 100, 200, 500])
def test_control(e):
    cases = [
        Entry(500, 1, 1, 1, 1, ((0, 0),) * 4),
        Entry(500, 2, 2, 1, 1, ((SCALE, SCALE),) + ((0, 0),) * 3),
    ]
    d = [1000] * 4
    part = groups(cases, "none")
    ch = Channel(2, e)
    shared, _, (x, y) = fit(part, ch, d)
    fixed, no = static(part, ch, d, shared)
    trial = (
        dict(separator=[encode(v) for v in fixed.prices])
        if no
        else pack("none", ch, fixed.laws, fixed.prices)
    )
    record = dict(shared=pack("none", ch, shared.laws, shared.prices), selected=trial)
    report, test, price = verify_row(part, d, record)
    assert report["exact"] and x == y == price
    assert test["cost_with_fallback"] >= float(price)
    record["selected"] = {"separator": [[0, 1]] * 4}
    with pytest.raises(ValueError):
        verify_row(part, d, record)
