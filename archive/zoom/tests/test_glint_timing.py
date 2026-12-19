import numpy as np
import pytest

from experiments.glint_timing import ROUNDS, timeline


def test_timeline():
    times = [
        dict(method=k, book=j, round=r, seconds=(1 + i) * (2 + j + r))
        for i, k in enumerate(("a", "b"))
        for j in (0, 1, 2)
        for r in range(ROUNDS)
    ]
    raw, boot = timeline(times, [0, 1, 2], ["a", "b"], 100)
    assert np.all(raw[1] == 2 * raw[0]) and np.all(boot[1] == 2 * boot[0])
    with pytest.raises(ValueError):
        timeline(times[1:], [0, 1, 2], ["a", "b"], 100)
