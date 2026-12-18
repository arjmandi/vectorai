from types import SimpleNamespace

import numpy as np
import pytest

from src.heather import census, positions


def test_offsets_letters_spaces_and_shared_unicode():
    text = " a  b c "
    got = positions(text, [(0, 1), (1, 2), (2, 5), (4, 5), (5, 7), (7, 8)])
    assert got.tolist() == [-1, 0, 1, 1, 2, -1]
    with pytest.raises(ValueError):
        positions(text, [(0, 2), (1, 6), (5, 8)])


def test_same_source_prefix_once_through_multiple_suffixes():
    bank = {
        i: SimpleNamespace(ids=np.arange(i + 10, dtype="i"), token=np.array([0, 1, -1]), count=2)
        for i in range(3)
    }
    s = census(bank, [np.arange(i + 2) for i in range(3)], np.array([[2, 1], [0, 2]]), 2)
    assert s["pairs"] == 4 and s["unique"] == 3 and s["reuse"] == 2
    assert s["prefill"] == 45 and s["shared"] == 33 and s["omitted"] == 3
    assert s["fixed"] == 6 and s["questions"] == 14
