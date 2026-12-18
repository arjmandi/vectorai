from itertools import product

import numpy as np
import pytest

from src.basil import length, minimal
from src.caraway_scope import END, ORIGINAL, WIDE, Scope
from src.ginkgo import INF, crossing, effects, minimum, possible


def test_gap_value_equals_all_legal_covers():
    for mask in range(1, 1 << 10):
        unit = tuple((j, j + 1) for j in range(10) if mask >> j & 1)
        for k in (1, 2, 3, 6):
            expected = min(length(s) for s in minimal(unit, 10, k))
            value = minimum(unit, k)
            assert value == expected
            assert not list(minimal(unit, value - 1, k))
    assert minimum([]) == INF


def test_only_complete_alternatives_and_wide_boundaries():
    x = np.zeros(305, np.uint8)
    x[[55, 118, 235, -1]] |= END
    x[51] |= WIDE
    x[234] |= ORIGINAL
    a = [((2, 4), (60, 110)), ((130, 132),)]
    assert possible(a, Scope.make(x, "cue")).tolist() == [False, True, True]
    assert possible(a, Scope.make(x, "wide")).tolist() == [False, True, True]
    assert possible(a, Scope.make(x, "sentence")).tolist() == [False, False, True]
    assert not possible([()], Scope.make(x)).any()


def test_decomposition_including_costly_interaction():
    x = np.array(list(product([0, 1], repeat=5)), float)
    z = effects(x[:, :, None])[:, :, 0]
    assert np.array_equal(z[:, 0] + z[:, 1], x[:, 3] - x[:, 0])
    assert np.array_equal(z[:, 2], x[:, 3] - x[:, 0])
    compare = crossing([1, 0, 0, 1], [0, 1, 1, 1], [1, 1, 0, 1])
    assert compare == dict(blocked=1, lost=1, won=1, outside=1, needed=2)
    with pytest.raises(ValueError):
        crossing([1], [0], [0])
