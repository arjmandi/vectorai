import numpy as np
import pytest

from src.nutmeg_reference import COUNT, MEASURES, NAMES, OLDER, PAST, encode, full, unpack


def test_preserve_order_and_positions():
    rng = np.random.default_rng(8143)
    a, b = [rng.random((4, len(MEASURES), len(keys), 3)) > 0.7 for keys in (OLDER, NAMES)]
    saved = encode(a, b)
    u, v = unpack(saved)
    assert np.array_equal(a, u) and np.array_equal(b, v)
    d = dict(left=u, right=v, hits=np.zeros((4, PAST, 3), bool))
    assert full(d, "text").shape == (4, COUNT, 3)
    assert full(d, "support").shape == (4, COUNT - PAST, 3)
    assert np.array_equal(full(d, "both")[:, len(OLDER) :], b[:, 2])
    saved["right"] = saved["right"][:, :-1]
    with pytest.raises(ValueError):
        unpack(saved)
