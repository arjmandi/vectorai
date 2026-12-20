import numpy as np
import pytest
from relation_repairs import counts, near, probes


def examples(test):
    base = np.array([0, 5, 0])
    truth = np.array([1, 5, 2])

    def read(x):
        return dict(ok=int(test(x)), span=[1, 2])

    a, b, s, e, n = probes(base, truth, (1, 2), read)
    assert n == 4
    np.testing.assert_array_equal(base, [0, 5, 0])
    np.testing.assert_array_equal(truth, [1, 5, 2])
    return counts([dict(stable=True, clean=b, base=a, single=s, area=e)])


def test_interaction():
    res = examples(lambda x: x[0] == 1 and x[2] == 2)
    assert res["eligible"] == 1 and res["fixed_0"] == 0 and res["fixed_8"] == 1
    assert res["single_fix"] == 0 and res["isolated_damage"] == 1
    assert res["several_required"] == 1


def test_one_suffices():
    res = examples(lambda x: x[0] == 1 or x[2] == 2)
    assert res["single_fix"] == 1 and res["isolated_damage"] == 0 and res["same_switch"] == 0


def test_remote_switch():
    res = examples(lambda x: x[0] == 1)
    assert res["same_switch"] == res["switch_elsewhere"] == 1
    assert res["switch_beyond_8"] == 0
    assert [near(j, 4, 7) for j in (0, 3, 4, 5, 6, 7, 9)] == [4, 1, 0, 0, 0, 1, 3]


def test_invalid_ranges():
    x = np.arange(4)
    with pytest.raises(ValueError):
        probes(x, x[:3], (0, 1), len)
    with pytest.raises(ValueError):
        probes(x, x, (1, 5), len)
