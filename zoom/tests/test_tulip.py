import numpy as np
import pytest

from src.tulip import SUFFIX, grid, package, unpack


def test_grid_keeps_endpoint_and_every_sentence_on_or_between_steps():
    b = np.array([0, 8, 14, 22, 43, 59])
    x = grid(6, 43, b, 8)
    y = grid(6, 43, b, 16)
    assert x == [6, 8, 14, 22, 30, 38, 43] and set(y) <= set(x)
    assert grid(7, 8, b) == [7, 8]
    with pytest.raises(ValueError):
        grid(0, 0, b)


def test_packed_sources_are_independent():
    values = [[4, 7, *SUFFIX], [4, 7, 9, *SUFFIX], [4, 7, *SUFFIX]]
    d = package(values, key=np.array([3, 5, 7]))
    assert values == unpack(d)
    d["ptr"][1] = 0
    with pytest.raises(ValueError):
        unpack(d)
