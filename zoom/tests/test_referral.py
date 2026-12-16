from itertools import product

import numpy as np
import pytest

from src.enumeration import Request, intervals
from src.enumeration_addresses import Surface
from src.referral import (
    BUDGETS,
    PRIMARY,
    allocation,
    audit,
    field,
    intervals2,
    language,
    protect,
    stable,
    targets,
)


@pytest.mark.parametrize("size", range(1, 7))
@pytest.mark.parametrize("seed", range(4))
def test_interval_mass(size, seed):
    s = np.random.default_rng(seed).normal(size=(size, 2)) * 3
    mass = np.zeros(size + 1)
    for tags in product(range(3), repeat=size):
        if any(v == 2 and (i == 0 or tags[i - 1] == 0) for i, v in enumerate(tags)):
            continue
        spans = intervals(tags)
        mass[len(spans)] += np.exp(sum(s[a, 0] + s[b - 1, 1] for a, b in spans))
    assert intervals2(s, np.log(mass.sum())) == pytest.approx(
        mass[2:].sum() / mass.sum(), abs=1e-12
    )


def test_log_domain():
    s = np.array([[-900, 850], [850, 900]], float)
    assert intervals2(s, 1750.0) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ArithmeticError):
        intervals2(s, 1749.0)
    with pytest.raises(ValueError):
        intervals2(s[:, 0], 0.0)


def example():
    return Request(
        ("who", "are", "the", "visitors"), ("Lou", "and", "Bo", "know", "Lou", "and", "STAN.")
    )


def test_address_conservation():
    surface = Surface.from_request(example())
    names = surface.convert([(a, a + 1) for a in range(7)])
    lou, _, bo, _, second, _, stan = names
    raw = ((lou, bo), (second, stan), (lou, bo))
    result = stable(surface, raw)
    assert result == ((second,), (second, stan), (bo, second, stan))
    audit(surface, result)
    upgrade = protect(surface, (lou, bo), result)
    assert upgrade == ((lou, bo), (lou, bo, stan), (lou, bo, stan))
    audit(surface, upgrade)
    with pytest.raises(ArithmeticError):
        audit(surface, raw)
    with pytest.raises(ArithmeticError):
        audit(surface, [(lou, second)])
    with pytest.raises(ValueError):
        stable(surface, raw[:2])


def test_empty():
    surface = Surface.from_request(example())
    lou = surface.convert([(0, 1)])
    answer = stable(surface, (lou, (), lou))
    assert answer == ((), (), lou)
    assert protect(surface, lou, answer) == (lou,) * 3


def test_cues():
    q = example()
    data = np.full((7, 2), -10.0, float)
    data[[0, 2, 4]] = 10.0
    simple, summary, shown, chosen = field(q, data)
    assert simple[0] == 2
    assert simple[2] > 0.99
    assert shown == {"lou", "bo"}
    assert len(chosen) == 2
    assert len(language(q)) == len(language(Request(("when",), ("1911",))))
    assert np.isfinite(summary).all()
    assert np.array_equal(summary[:4], simple)
    assert targets(shown, {"lou"}) == pytest.approx((1, 1.3))
    assert targets(set(), set()) == (0, -2.0)
    assert targets(set(), {"lou"}) == (0, 0.0)
    assert targets({"bo"}, {"lou", "bo"}) == pytest.approx((0, -1.3))
    with pytest.raises(ValueError):
        field(q, data[:-1])


def test_quota():
    assert allocation(1959, PRIMARY) == 392
    assert [allocation(30, b) for b in BUDGETS] == [0, 2, 3, 5, 6, 8, 10, 12, 15, 23, 30]
    with pytest.raises(ValueError):
        allocation(0, PRIMARY)
