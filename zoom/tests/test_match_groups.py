import itertools

import numpy as np
import pytest

from experiments.match_groups import frontier
from src.match_budget import audit


@pytest.mark.parametrize("seed", range(7))
def test_supported(seed):
    a = np.random.default_rng(seed).integers(1, 51, size=(3, 5))
    pairs = frontier(a)
    for p, q in itertools.product(range(0, 200, 7), range(1, 6)):
        records = audit(a, p / q)
        best = sum(q * r["slots"] + p * r["calls"] for r in records)
        assert best == min(q * slots + p * calls for calls, slots in pairs)
