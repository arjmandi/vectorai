import numpy as np
import pytest

from src.almond_panel import READERS, WIDTH, match, new_labels, unpack
from src.chervil_field import METHODS
from src.fennel import NAMES


def test_titles_are_joint():
    head = np.array([[4, 2], [5, 4]])
    v = np.array([[0, 1], [1, 1]])
    x = np.column_stack([head, v])
    match(head, v, x[::-1])
    with pytest.raises(ValueError):
        match(head, v[::-1], x)


def test_shape_and_direct_scope():
    labels = new_labels(READERS[2:])
    assert len(labels["names"]) == 4 * len(NAMES)
    assert np.all(labels["direct"][: len(NAMES)] == labels["direct"][-len(NAMES) :])
    x = np.zeros((4, 4 + 4 * WIDTH + 3 * len(labels["names"])), "i2")
    x[:, :4] = 2
    h, q, v = unpack(x, 4)
    assert q.shape == (4, 4, len(METHODS), 2, 2) and v.shape == (4, len(labels["names"]), 3)
    x[1, 5] = 1
    with pytest.raises(ValueError):
        unpack(x, 4)
