import numpy as np
import pytest

from src.heather import Source, census
from src.heather_bank import bundle


def test_private_tape_matches_public_input_order():
    bank = {
        i: Source(np.arange(7 + i, dtype="i"), np.array([0, 1, -1, 1], "i"), 1, 2) for i in range(4)
    }
    q = [np.arange(i + 1, dtype="i") for i in range(5)]
    x = np.array([[0, 1], [2, 1], [1, 3], [2, 1]], "i")
    h = census(bank, q, x, 2)["sha"]
    d = bundle(x, bank, q, np.array([3, 5], "i")).verify(h)
    assert d.prefix(2).right == 5 and d.association(1) == [(0, 1), (1, 1), (2, 0), (3, 1)]
    assert d.pilot() == [0, 2, 3, 1]
    d.requests[1] += 1
    with pytest.raises(ValueError):
        d.verify(h)
