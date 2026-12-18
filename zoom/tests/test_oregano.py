import numpy as np
import pytest

from src.almond_fit import example
from src.almond_labels import labels
from src.oregano import batch, inputs, roles
from tests.test_almond import annotation, fake


def test_separate_candidate_and_role_boundaries():
    z = roles([(1, 2), (3, 3), (6, 8)], 10)
    assert np.array_equal(z.sum(0), [1, 1, 2, 2])
    assert z[1, 0] and z[8, 1] and z[3, 2] and z[3, 3] and z[6, 2] and z[2, 3]
    assert not roles([], 10).any()
    assert roles([(3, 3)], 6)[3].tolist() == [True, True, False, False]
    with pytest.raises(ValueError):
        roles([(1, 2), (2, 3)], 9)
    with pytest.raises(ValueError):
        roles([(1, 31)], 32)


def test_partial_is_not_a_positive_and_padding_explicit():
    x = fake()
    y = labels(x, [annotation("q", [(2, 3), (3, 4)]), annotation("p", [], idx=-1)])
    ptr = np.array([0, 2, 3])
    e = example(x, y, ptr, 0)
    s, c = inputs(x, y, ptr, 0, e)
    assert list(s.k) == [2, 0, 0, 0] and s.target[0].sum() == 4
    assert c["lists"] == c["copies"] == 1
    x, (mask, gold, count) = batch([s], [0], minimum=25)
    assert mask.shape == (1, 4, 32, 2)
    assert x[2][:, 0].all() and not x[2][:, 8:].any()
    assert count[0, 0] == 2 and not mask[0, 2:].any() and not gold[0, 1:].any()
