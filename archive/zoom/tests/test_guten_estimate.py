from types import SimpleNamespace

import numpy as np
import pytest

from src.guten_estimate import Examples, candidates, choice, condition, join_outputs
from src.guten_subject import Subject


def test_candidate_score():
    a = np.array([[1.0, 10.0, 20.0], [0, 20, 110]])
    x = SimpleNamespace(x=np.ones((2, 3, 1)), names=("ok",), anchor=a)
    data = dict(
        left=np.broadcast_to([0, 5, 20], (2, 3)),
        right=np.broadcast_to([5, 14, 140], (2, 3)),
        parent=np.zeros((2, 3), int),
    )
    truth = Subject(240, ([(1, 3, 0), (46, 62, 0)], []))
    rul, active, off = candidates(x, truth, data)
    assert np.array_equal(active, [[1, 0, 1], [0, 0, 0]])
    assert np.array_equal(rul["middle"].y, active.flatten())
    assert np.array_equal(rul["rank"].y, [0.5, 0, 0.5])
    assert np.array_equal(off[0, 2], [26, 42])
    assert np.array_equal(rul["center"].y, [1, 1, 1, 0, 0, 0])
    q = Examples.join([rul["rank"]] * 3)
    assert np.array_equal(q.counts, [3, 3, 3])


def test_log_choice():
    from src.guten_clauses import Clauses

    x = np.arange(5)[:, None]
    p = Clauses(
        np.array([[0, 1], [0, 2], [2, 4], [12, 13], [15, 16]]),
        np.array([0, 0, 1, 2, 2]),
        np.array([2, 1, 2]),
        ("index",),
        x,
    )
    y = condition(p, np.array([[0, 1], [2, 4], [13, 15]]))
    assert y.y[0] > y.y[1] and np.array_equal(y.counts, [2, 2])
    assert np.array_equal(y.x[:, 0], [0, 1, 3, 4])
    assert np.allclose(y.y[::2] + y.y[1::2], 1)
    with pytest.raises(ValueError):
        Examples(y.x, y.names, 2 * y.y, y.counts).audit()


def test_shift_and_causality():
    z = np.array([[3.0, 2, 1, 4], [7, 7, -4, -1]])
    v = join_outputs(dict(middle=z, center=z - 5, rank=z + 3))
    assert np.allclose(v["blend"], z + 1.5)
    assert np.allclose(v["mix"], z + 0.2)
    a, p = choice(v["mix"], keep=2)
    assert np.array_equal(a, [[3, 0], [0, 1]]) and np.allclose(p.sum(1), 1)
    b, r = choice(z + 10, keep=2)
    assert np.array_equal(b, a) and np.allclose(p, r)
    with pytest.raises(ValueError):
        choice(z, keep=5)
