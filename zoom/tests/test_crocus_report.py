import numpy as np
import pytest

from src.crocus_report import minima


def test_minima_reselected_and_panel_filtered():
    data = np.array([[7, 6, 12], [4, 6, 1], [9, 9, 2]])
    scores, top, count = minima(("one", "two", "hidden"), data, lambda k: k != "hidden")
    assert scores.tolist() == [6, 4, 9] and top == "two" and count == 2
    with pytest.raises(ValueError):
        minima(("x", "y", "z"), data, lambda k: False)
