import numpy as np
import pytest

from src.petal_compare import deviations, scan


def test_common_mode_does_not_change_the_winner():
    z = np.array([[[1.0, 2.0, -3.0]], [[4.0, 4.0, 2.0]]])
    assert deviations(z, z + 5)["max_margin"] == 0
    assert deviations(z, z[::-1])["changed"] == 2
    with pytest.raises(ValueError):
        deviations(z, z * np.nan)


def test_coarse_view_cannot_locate_the_invisible_reversal():
    x = np.arange(4)
    d = dict(edges=[0, 4], items=np.column_stack([np.zeros((4, 5)), x, [0, 3, 2, 0]]).astype(int))
    z = np.array([0.0, 5.0, -1.0, 2.0])
    logits = np.column_stack([z, np.zeros(4)])[:, None]
    coarse = scan(d, logits, 0)[0]
    fine = scan(d, logits, 3)[0]
    assert coarse["opposite"] and coarse["changed"] and coarse["multiplicity"] == 3
    assert fine["error"] == 0 and fine["peak"] and fine["extent"] == 2
    assert coarse["absolute"] == 14 and coarse["retained"] == 2
