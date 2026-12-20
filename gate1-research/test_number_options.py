"""A menu may contain a solution at each location yet fail to encode them together."""

import numpy as np
import pytest

pytest.importorskip("mlx.core")
from number_options import limits


def test_conflict():
    a = [[1, 0, 1, 1], [0, 1, 1, 1]]
    b = [[1, 1, 0, 0], [1, 1, 0, 1]]
    z = limits(a, b, {"base": (0, 0), "digits": (0, 1)}, [1, 0, 1, 1])
    assert z["edits"] == dict(n=4, best=2, reachable=3, forced=1, conflict=1, base=1, digits=2)
    assert z["targets"]["best"] == 2 and z["targets"]["conflict"] == 0


def test_exhaustive():
    rng = np.random.default_rng(42)
    a, b = rng.integers(0, 2, (2, 4, 9))
    z = limits(a, b, {}, [0] * 9)
    assert z["edits"]["best"] == max(int(x @ y) for x in a for y in b)
    assert z["targets"]["best"] == 0
    with pytest.raises(ValueError):
        limits(a, b, {"bad": (-1, 0)}, [0] * 9)
    with pytest.raises(ValueError):
        limits(a, b[:3], {}, [0] * 9)
