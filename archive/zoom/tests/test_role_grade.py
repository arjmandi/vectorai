import numpy as np
import pytest

from src.role_grade import (
    Labels,
    TEMPS,
    STRENGTH,
    PRICES,
    choose_laws,
    choose_price,
    contrasts,
    visible,
)
from src.role_policy import Allocation


def test_selections():
    offers = [dict(price=p, reward=1.0 if p >= 0.5 else 0.0) for p in PRICES]
    assert choose_price(offers)["price"] == 0.5
    with pytest.raises(ValueError):
        choose_price(offers[1:])
    table = [
        dict(T=t, beta=b, loss=(1 - t) ** 2 + (b - 0.375) ** 2) for t in TEMPS for b in STRENGTH
    ]
    selected = choose_laws(table)
    assert selected["roles"] == selected["broken"] == (1.0, 0.25)
    assert selected["same_temp"] == selected["tied"] == (1.0, 0.0)
    assert len(set(contrasts())) == 18


def test_measure():
    # An alternative location for the first source must not count twice.
    hits = np.array([[1, 2, 1, 0], [1, 0, 2, 0], [0, 0, 1, 0]], "B")
    ok = np.array([False, True, False])
    labels = Labels(
        np.array([24, 37, 42]),
        np.array([2, 2, 2]),
        np.array([True, True, False]),
        ok,
        hits,
        visible(hits, ok),
    ).validate()
    bill = Allocation(
        np.array([[0, 2, 1, -1], [0, 2, 1, -1], [2, 1, 0, -1]]),
        np.tile([1, 2, 3], (3, 1)),
        np.tile([1, 2, 3], (3, 1)),
        np.zeros((3, 3)),
        np.zeros((3, 3)),
    )
    v = labels.measure(bill, np.ones_like(hits), "nested")
    np.testing.assert_array_equal(v["complete"], [[0, 0, 1], [0, 1, 1], [0, 0, 0]])
    np.testing.assert_allclose(v["fraction"], [[0.5, 0.5, 1.0], [0.5, 1.0, 1.0], [0.5, 0.5, 0.5]])
    np.testing.assert_array_equal(labels.populations()["primary"], [1, 0, 0])
    np.testing.assert_array_equal(labels.visible[1], [0, 2, -1, -1])
    with pytest.raises(ValueError):
        labels.measure(bill, np.zeros_like(hits), "nested")
