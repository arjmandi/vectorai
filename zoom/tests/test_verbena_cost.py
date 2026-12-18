import numpy as np
import pytest

from src.verbena_cost import charges, subset, validate
from src.verbena_limit import NAMES as PROOF
from src.verbena_order import NAMES, PRICE


def test_disjoint_cohorts_and_analytical_price_guard():
    lookup = np.resize(np.arange(12), (30, 14, 3))
    lookup[0] = 0
    flags = subset(lookup, np.arange(30) + 45)
    assert flags.shape == (30, 5)
    assert flags[0].tolist() == [True, False, True, False, True]
    assert flags[-1].tolist() == [True, True, False, True, False]
    c = np.full((30, 2, len(NAMES), len(PRICE)), 7)
    lower = np.full((30, 2, len(PROOF), 2), 3)
    v = np.full((30, 2, 2), 5)
    table = charges(c, lower, v, flags)
    validate(table[None], flags.sum(0)[None])
    v[12, 1, 1] = 8
    with pytest.raises(ValueError):
        charges(c, lower, v, flags)
