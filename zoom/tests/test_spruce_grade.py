import numpy as np
import pytest

from experiments.spruce_live_grade import check_ranks


def test_all_questions_against_one_encoder():
    z = np.arange(2 * 30 * 6 * 32).reshape(2, 30, 6, 32)
    positions = np.repeat(z[1, None, :, 4, :], 12, axis=0)
    check_ranks(positions, z, 1, 4)
    positions[11, 29, -1] += 1
    with pytest.raises(ValueError):
        check_ranks(positions, z, 1, 4)
