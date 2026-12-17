import numpy as np
import pytest

from src.capacity_bench import MEASURES, redrawn


def test_opposite_local_changes_do_not_cancel_benefit():
    rows = []
    for panel in ("a", "b"):
        for reads in (1, 3):
            values = {k: float(k in ("f1", "late", "hard", "source")) for k in MEASURES}
            rows.append(dict(values, panel=panel, n=2, n_late=2, n_hard=2, reads=reads))
    w = np.array([[1, 1, 1, 1], [2, 0, 0, 2], [0, 2, 1, 1]], float)
    delta = np.array([[0, 0, 0, 0, 0], [0, 3, 2, 3, 3], [-2, -1, 0, -1, -1]], float)
    initial, updated = redrawn(w, rows, delta, 16)
    assert np.array_equal(initial["reads"], [1, 1, 1.25])
    assert np.array_equal(updated["reads"], [1, 1, 1])
    assert np.array_equal(updated["f1"], [0.5, 0.875, 0.375])
    assert np.array_equal(updated["f1_delta"], [0, 0.375, -0.125])
    delta[-1, -1] = 2.1
    with pytest.raises(ValueError):
        redrawn(w, rows, delta, 16)
