import numpy as np
import pytest

from experiments.glimpse_timing import ROUNDS, times


def test_time():
    rows = [
        dict(book=b, round=j, seconds=str(0.5 * (j + 1))) for j in range(ROUNDS) for b in ("A", "B")
    ]
    z = times(rows)
    assert np.isclose(z["seconds"], (ROUNDS + 1) * 0.5)
    assert z["maximum"] == ROUNDS and z["minimum"] == 1.0
    with pytest.raises(ValueError):
        times(rows + [rows[-1]])
