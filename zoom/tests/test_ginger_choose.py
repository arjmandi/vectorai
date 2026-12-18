import numpy as np

from src import anise, fennel
from src.chervil_field import METHODS
from src.ginger_choose import ANSWER, CUE, DIRECT, INDEX, LABELS, NESTED, TARGET, THREE, P, merge


def test_decisions_are_separate_from_display():
    assert METHODS[ANSWER] == "field_half"
    assert METHODS[INDEX[TARGET]] == "average_half"
    assert LABELS[TARGET] == "three_average_half_mixed_joint"
    assert len(set(LABELS)) == len(LABELS) == 316
    assert P == 136 and len(METHODS) == 41
    assert NESTED[TARGET] and THREE[TARGET] and not CUE[TARGET] and not DIRECT[TARGET]
    for i, (c, method) in enumerate(anise.OPTIONS, P):
        assert THREE[i] == (c.limits == "three")
        assert DIRECT[i] == c.control
        assert NESTED[i] == (method != "free")
        assert CUE[i] == (c.task == "cue")
        assert INDEX[i] == c.policy.index
    assert np.array_equal(NESTED[:P], fennel.NESTED)


def test_padding_never_spends_an_extra_word():
    base = np.full((P, 3, 3, 2), -1, "i")
    extended = np.full((len(anise.OPTIONS), 3, 6, 2), -1, "i")
    base[0, :, 0] = [1, 49]
    extended[-1, -1, -1] = [99, 104]
    run = merge(base, extended)
    assert (run[0, :, 0] == [1, 49]).all()
    assert (run[:P, :, 3:] == -1).all()
    assert (run[-1, -1, -1] == [99, 104]).all()
    assert np.diff(run, axis=3).sum() == 3 * 48 + 5
