from fractions import Fraction
from itertools import product

import pytest

from src.rates import compile_field, direct, endpoints, retain, spans


def all_valid(n):
    rows = []
    for mask in range(1 << (2 * n)):
        active = [j for j in range(2 * n) if (mask >> j) & 1]
        if len(active) % 2 == 0 and all((i ^ j) % 2 == 0 for i, j in enumerate(active)):
            rows.append((mask, tuple(active), spans(active)))
    return rows


def words(row):
    return {i for a, b in row for i in range(a, b)}


def test_complete_enumeration():
    total = 0
    for n in range(5):
        inventory = all_valid(n)
        for event in product(range(-1, 2), repeat=2 * n):
            f = compile_field(event)
            feasible = [
                (sum(event[j] for j in active), -mask, value) for mask, active, value in inventory
            ]
            shown = set()
            previous = set()
            for price in range(3, -4, -1):
                best, _, out = max(
                    (v - price * len(paths), tie, paths) for v, tie, paths in feasible
                )
                assert direct(event, price) == (best, out)
                assert f.choose(price) == out
                assert f.value(price) == best
                shown.update(words(out))
                assert f.shown(price) == tuple(sorted(shown))
                new = set(endpoints(out))
                assert previous <= new
                previous = new
                total += 1
    assert total == 51667


def test_more_detail_can_remove_negation():
    f = compile_field([5, 1, -20, -20, 1, 5])
    assert f.thresholds == (10, 2, -40, -40, 2, 10)
    assert f.choose(4) == ((0, 3),)
    assert f.choose(0) == ((0, 1), (2, 3))
    assert f.shown(0) == (0, 1, 2)
    assert f.value(4) == 6
    assert f.value(0) == 12


def test_tied_prices_need_simultaneous_updates():
    f = compile_field([5, 4, -40, -40, 5, 4])
    assert f.shown(8) == (0, 2)
    assert f.shown(9) == ()
    assert f.shown(-81) == (0, 1, 2)


def test_tied_perturbation_changes_the_choice():
    # Keep a much earlier endpoint on a tie, even after price cancellation.
    f = compile_field([1, 1, -100, 1])
    assert f.choose(1) == ((0, 1),)
    perturb = Fraction(1, 2**200)
    f = compile_field([1, 1, -100, 1 + perturb])
    assert f.choose(1) == ((0, 2),)
    assert f.choose(2 + perturb) == ()


@pytest.mark.parametrize("event", [[1], [1, float("nan")], [float("inf"), 1], [0.0, 1.0, 0.0]])
def test_bad_event(event):
    with pytest.raises(ValueError):
        compile_field(event)
    with pytest.raises(ValueError):
        direct(event, 0)


@pytest.mark.parametrize("bad", [[1], [0], [2, 1], [0, 2], [0, 1, 2], [1, 0], [0, 1, 0, 1]])
def test_bad_order(bad):
    with pytest.raises(ValueError):
        spans(bad)


@pytest.mark.parametrize(
    "weights,mate",
    [
        ((1, 1), (0, 1)),
        ((1, 2), (1, 0)),
        ((1,), (1,)),
        ((1, 1, 1, 1), (2, 3, 0, 1)),
        ((1, 2, 2, 1), (3, 2, 1, 0)),
    ],
)
def test_bad_partners(weights, mate):
    with pytest.raises(ValueError):
        retain(weights, mate)
