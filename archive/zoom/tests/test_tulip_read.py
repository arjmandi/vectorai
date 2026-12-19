import numpy as np
import pytest

from src.tulip_read import samples


def test_audit_samples():
    assert np.array_equal(samples([6, 8, 2, 2, 9, 9]), [0, 2, 4])
    assert np.array_equal(samples([2, 4, 2]), [0, 1])
    assert np.array_equal(samples([2, 2]), [0])
    with pytest.raises(ValueError):
        samples([1, 0])
