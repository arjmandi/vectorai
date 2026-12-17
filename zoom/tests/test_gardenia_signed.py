import numpy as np
import pytest

from src.azalea_path import couple
from src.gardenia_signed import Signed


def test_crossing_penalty():
    x = Signed.make([[0, 1], [1, 2], [0, 2]], [3, 4, -10])
    got = x.solve([0, 1, 2])
    assert list(got.gain) == [0, 4, 4] and list(got.spent) == [0, 1, 1]
    all_ = np.ones(2, bool)
    assert x.solve([2], required=all_).gain[0] == -3
    assert couple(x, (0, 1, 2)).lower == 8


def test_breaks_and_compressed_states():
    s = Signed.make([[0, 1], [1, 3], [2, 3], [1, 2], [9, 13], [9, 13]], [3, -7, 4, 3, 7, -1])
    v = s.solve([6], required=np.array([0, 1, 0, 0], bool))
    assert tuple(s.decode(v.take[0])) == ((0, 2), (9, 13))
    assert v.gain[0] == 12 and v.spent[0] == 6
    neg = s.solve([4], allowed=np.array([0, 1, 0, 0], bool))
    assert neg.gain[0] == 3
    with pytest.raises(ValueError):
        s.solve([1], required=np.ones(4, bool))


def test_zero_and_huge():
    d = Signed.make(np.empty((0, 2), "i8"), np.array([], "i8"))
    assert not d.solve([0, 2, 8]).take.size
    assert couple(d, (0, 2, 8)).upper == 0
    f = Signed.make([[2**49, 2**49 + 3], [0, 1]], [1, -1])
    assert list(f.solve([1, 3]).gain) == [0, 1]
    with pytest.raises(ValueError):
        Signed.make([[0, 1]], [2**59]).solve([10])
