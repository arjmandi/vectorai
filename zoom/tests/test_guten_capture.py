import numpy as np
import pytest

from experiments.guten_capture import METHODS, check_coords, verify_ranks


def test_order():
    z = np.broadcast_to(np.arange(20), (30, len(METHODS), 20)).copy()
    verify_ranks(z, 80)
    for bad in (0, -1, 83):
        x = z.copy()
        x[-1, -1, -1] = bad
        with pytest.raises(ValueError):
            verify_ranks(x, 80)


def test_coords():
    mat = np.ones((3, 32), int)
    data = {
        k: mat.copy()
        for k in (
            "parent",
            "reply_cross",
            "reply_modern",
            "reply_margin",
            "reply_raw",
            "peak",
            "left",
            "lo",
        )
    }
    data["full"] = data["reply_whole"] = mat[:, :20]
    data["right"] = data["hi"] = mat * 2
    data["other"] = np.ones((3, 32, 28))
    data["starts"] = np.ones((3, 32, 8, 3)) / 8
    data["coords"] = np.tile([1, 2, 4, 10, 5, 7, 10, 20], (3, 32, 1))
    check_coords(data)
    for bad in (0, 2):
        data["coords"][-1, 0, 0] = bad
        with pytest.raises(ValueError):
            check_coords(data)
