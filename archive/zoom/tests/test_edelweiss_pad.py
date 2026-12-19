import numpy as np
import pytest

from src.edelweiss_pad import Schedule, flatten, profile
from src.myrtle_data import Panel


def build(n):
    rows = [[1, 2]] * (n - 1) + [[1] * 8 + [2]]
    return Panel(np.concatenate(rows), np.cumsum([0, *map(len, rows)]), np.arange(n))


def test_two_passes_and_noncanonical_shape():
    s = Schedule.reconstruct(build(16), build(17))
    assert s.inputs() == [[*range(15), *range(16, 32)], [15, 32]]
    assert list(s.bounds()) == [
        dict(source="old", n=16, wide=15, short_batch=0, redo=15),
        dict(source="extra", n=17, wide=0, short_batch=1, redo=1),
    ]
    z = np.zeros((33, 3))
    z[7, 1] = 2
    z[32, 2] = 5
    p = profile(s.inputs(), z, s.width, s.batch)
    assert p["mixed_width"] == 1 and p["mixed_shape"] == 2
    assert p["flips"] == 2 and p["same_shape_changed"] == p["same_shape_flips"] == 1
    assert p["max_logit"] == 5 and p["within_shape"] == 2


def test_repeated_references_to_one_computation():
    a = np.array([[0, 0], [1, 0]])
    z = np.arange(6.0).reshape(2, 3)
    assert np.array_equal(flatten(a, z[a], 2), z)
    b = z[a]
    b[0, 1, 0] += 1
    with pytest.raises(ValueError):
        flatten(a, b, 2)
