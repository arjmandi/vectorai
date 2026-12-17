import numpy as np
import pytest

from src.conduit_bench import check_pair, improve


def test_new_free_quote_only():
    rows = [
        dict(panel="A", article=i, n=2, n_late=1, n_hard=1, f1=t) for i, t in enumerate((2.0, 0.0))
    ]
    reference = [dict(t) for t in rows]
    w = np.array([[1, 1], [2, 0], [0, 2]], float)
    old = np.full((3, 9), 0.43)
    inputs = (w, list("012345678"), old, None)
    improved, summary = improve(inputs, rows, reference)
    assert summary["improved"] == 1
    np.testing.assert_array_equal(improved[2][:, 0], [0.5, 1, 0.43])
    np.testing.assert_array_equal(improved[2][:, 1:], old[:, 1:])
    assert (inputs[2] == 0.43).all()
    assert inputs[1][0] == "0"
    with pytest.raises(ValueError):
        improve(inputs, rows[::-1], reference)
    with pytest.raises(ValueError):
        check_pair(rows, reference[:1])
