import pytest

from experiments.crocus_check import test_suite as exhaustive
from src.crocus import Evidence, actual, maxima, minimum, negatives, width


def test_conjunction_not_confused_with_disjunction():
    x, y = ((0, 2),), ((4, 5),)
    e = Evidence().add(x + y, True)
    assert e.status(x + y) is True and e.status(x) == x and e.status(y) == y
    assert e.needs((x, y))[0] == (None,)
    assert e.add(x, False).needs((x, y))[0] == (-1,)
    assert e.add(x, True).needs((x, y))[0] == (None,)
    with pytest.raises(ValueError):
        e.add(x + y, False)


def test_overlaps_charged_once_but_are_not_joined():
    q = maxima(((1, 4), (3, 7), (1, 3), (2, 3), (1, 4)))
    assert q == ((1, 4), (3, 7)) and width(q) == 6
    assert not actual(((1, 7),), q) and actual(((3, 4),), q)
    assert negatives(q, 6) == (1, 6, 70)
    assert negatives(q, 5) == (2, 7, 135)
    assert negatives(((1, 2), (2, 3), (5, 7)), 2) == (2, 4, 132)


def test_minimum_uses_hidden_location_only_for_the_lower_bound():
    a, b = ((0, 2), (6, 9)), ((1, 4), (6, 9))
    assert minimum((a, b), ((6, 7),), (0,), 4) == (1, 1, 65)
    assert minimum((a, b), ((6, 7),), (0,), 4) == minimum((a, b), ((1, 2),), (0,), 4)
    assert minimum((a, b), (), (0,), 4) == (1, 4, 68)
    assert minimum((a, b), (), (0,), 3) == (2, 5, 133)
    assert minimum((a, a), (), (0,), 3) == (0, 0, 0)


def test_cannot_infer_a_positive_from_disjoint_adjacent_words():
    q = ((0, 1), (1, 2))
    assert not actual(((0, 2),), q)
    assert Evidence().add(q, False).needs((q, ((0, 2),)))[0] == (None,)
    assert Evidence().add(((0, 2),), False).needs((q, ((0, 2),)))[0] == (0,)


def test_exhaustive_world_and_probe_universes():
    for k in (1, 2, 3):
        v = exhaustive(3, (), k, 7, 13)
        assert v["worlds"] == 7 * 14 and v["transcripts"] > 0
