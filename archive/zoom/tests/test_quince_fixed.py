import numpy as np
import pytest

from src.mango_replay import N_FIXED
from src.quince_fixed import FREE, SIZE, STEP, details, pack, unpack
from src.quince_stats import matrix
from src.yew import METHODS


def test_address_and_count():
    from src.mango_grade import FIELDS

    assert set(FIELDS).isdisjoint(details(0))
    assert SIZE == N_FIXED + 112 * (30 + 11 * 5 * 8)
    for i in [N_FIXED, N_FIXED + STEP, N_FIXED + STEP * 111]:
        assert details(i)["depth"] == 0 and details(i + FREE - 1)["reader"] == -1
        assert details(i + FREE)["depth"] == 1 and details(i + FREE)["reader"] == 0
        assert (
            details(i + STEP - 1)["depth"] == 8
            and details(i + STEP - 1)["reader"] == len(METHODS) - 1
        )
    with pytest.raises(ValueError):
        details(SIZE)


def test_dictionary_exact_and_resampling():
    limits = np.array([[4, 1, 1], [5, 1, 0]])
    x = np.zeros((18, 2, 11))
    x[:, :, 6] = np.repeat(np.arange(9), 2)[:, None] * limits[:, 0]
    x[::2, 0, 0] = 4.0
    x[1::2, 1, 0] = 5.0
    packed = pack(x, limits)
    assert np.array_equal(unpack(packed), x)
    w, obs, p = matrix(limits, x, 100)
    assert np.allclose(p, np.max(w * limits[:, 0], 1)[:, None] / obs[:, :1])
    assert np.isclose(p[0, 0], 5 / 9)
    assert p.max() == 1
    packed["codes"][1, 0] = 65535
    with pytest.raises(ValueError):
        unpack(packed)
