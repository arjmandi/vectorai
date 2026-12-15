import numpy as np
import pytest

pytest.importorskip("colbandit")
from experiments.gauge_example import pair, report


def test_no_clip():
    q, d, p, truth = pair()
    assert p[-1] == len(d) and p[1] == 2
    assert np.abs(d).max() < 3 / 8
    for v in (q[0], d[0], d[1]):
        k = np.sort(np.abs(v))
        assert k[-6] == k[-1]
    np.testing.assert_allclose(truth, [1.0, 138 / np.sqrt(474 * 96), 0.8])


def test_packed():
    from src.gauge_backend import release

    try:
        release()
    except RuntimeError:
        pytest.skip("This is an implementation claim for one pinned binary.")
    for row in report():
        six = row["basis"] == "six"
        assert row["returned"] == int(not six)
        np.testing.assert_allclose(row["first"], row["exact"] if six else row["decoy"], atol=1e-6)
        np.testing.assert_allclose(row["second"], row["intermediate"], atol=1e-6)
