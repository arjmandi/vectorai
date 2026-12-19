import numpy as np
import pytest

from experiments.book_roots_stages import changed
from src.book_roots_direct import ADDED, ORIGINAL
from src.book_roots_stages import connect


def test_change_counts_order_and_membership_separately():
    a = np.array([1, 10, 17, 26, 33, 42])
    b = np.array([1, 10, 18, 25, 33])
    assert changed(a, b, 3, 2, 2) == [1, 1]


def test_connect_requires_equal_predictions():
    common = dict(
        book=np.array([24, 24]), required=np.array([1, 1]), eligible=np.array([True, True])
    )

    def inputs(labels):
        return dict(
            **common,
            labels=np.array(labels),
            hits=np.zeros((2, len(labels), 4), dtype="B"),
            top=np.zeros((2, len(labels), 3), dtype="H"),
        )

    old = inputs((*ORIGINAL, "another"))
    separate = inputs(ORIGINAL + ADDED)
    joined = connect(old, separate)
    assert joined["hits"].shape[1] == len(ORIGINAL) + len(ADDED) + 1
    separate["top"][0, 1, 1] = 1
    with pytest.raises(ValueError):
        connect(old, separate)
