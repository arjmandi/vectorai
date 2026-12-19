import numpy as np
import pytest

from src.switch_support import (
    contributions,
    extra_alternatives,
    largest,
    partitions,
    population,
    possible,
)


def test_upper_components_can_come_from_different_answers():
    x = np.array([[[1.0, 0.0], [0.5, 1.0], [0.4, 1.0]]])
    a = largest(x, np.array([[True, True, False]]))
    assert a.tolist() == [[1.0, 1.0]]
    assert not (x == a).all(2).any()
    assert not largest(x, np.zeros((1, 3), bool)).any()


def test_never_select_unpaid():
    compact = np.array([[0.2, 0], [0.5, 0]])
    terminal = np.array([[[0.2, 0], [0.3, 1], [1.0, 1]], [[0.5, 0], [1.0, 1], [1.0, 1]]])
    paid = np.array([[[0.3, 1], [1.0, 1]], [[1, 1], [1, 1]]])
    mask = np.array([[True, False], [False, False]])
    prefix, any_reply = possible(compact, terminal, paid, np.array([1, 0]), mask)
    assert np.array_equal(prefix, any_reply) and prefix.tolist() == [[0.3, 1], [0.5, 0]]
    with pytest.raises(ValueError):
        possible(compact, terminal, paid, np.array([2, 0]), mask)


def test_overlapping_difficult_groups_keep_both():
    a = np.array([False, True, False, True])
    b = np.array([False, False, True, True])
    g = partitions(a, b)
    v = np.array([[0.1, 1.0], [0.25, 1.0], [0.5, 0.0], [0.15, 0.0]])
    z = population(np.array([0, 1, 1, 2]), g, v, 3)
    np.testing.assert_allclose(contributions(z).sum(0), [1.0, 2.0, 0.4, 0.65])


def test_replacement_does_not_count_as_address_expansion():
    v = np.array([[0.55, 0], [0.35, 1]])
    raw = np.array([[[0.75, 0], [0.95, 1]], [[0.15, 1], [1.0, 0]]])
    seen = np.array([[True, False], [True, False]])
    u = extra_alternatives(v, seen, raw, np.array([False, True]))
    assert u["same"].tolist() == [[0.75, 0], [0.35, 1]]
    assert u["new"].tolist() == [[0.95, 1], [1.0, 1]]
    assert u["locator"].tolist() == [[0.55, 0], [1.0, 1]]
