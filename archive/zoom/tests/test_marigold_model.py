import numpy as np
import pytest

from src.marigold_model import Law
from src.native import extension


def test_conditional_hist_and_ties():
    h = np.array([[[1, 1, 1], [0, 2, 1]], [[2, 1, 0], [0, 0, 3]]])
    y = extension("marigold").law(
        [[3], [4], [5]], [0], [[1, 2, 0, -1], [0, 0, 0, 0], [0, 0, 0, 1]], [4, 0, 0], h
    )
    np.testing.assert_allclose(y, h[[0, 0, 1]] / 3)
    with pytest.raises(ValueError):
        Law(
            dict(root=[0], nodes=[[0, 1, 0, -1], [0, 0, 0, 0]], threshold=[0, 0], counts=h)
        ).predict([[0.0]])
