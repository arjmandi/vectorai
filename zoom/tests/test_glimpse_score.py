import numpy as np

from experiments.glimpse_score import inspect, menu


def test_repeated():
    v = np.tile([[[1.0, -1.0, 1.0, 0.0]], [[0.5, 0.75, 0.5, 0.5]]], (1, 5, 1))
    out = inspect(v, np.array([2, 0]), True)
    assert (out["top"][0] == 0.5).all() and (out["top"][1] == 0.0).all()
    assert (out["gap"][0] == 0.0).all() and (out["gap"][1] > 0.0).all()
    assert (out["hit"] == 0).all()
    np.testing.assert_allclose(out["rr"][:, 0], [0.75, (0.5 + 1 / 3 + 1 / 4) / 3])


def test_count():
    assert len(menu(None)) == 19
    assert len(menu({m: m + "2" for m in ("counts", "positions", "independent", "order")})) == 9
