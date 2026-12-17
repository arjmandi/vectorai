import numpy as np
import pytest

from experiments.guten_certificate import decode, encode
from src.guten_inspect import Atoms, Problem, inspect


def test_recover_all_observations_and_absence():
    q = Problem([0, 8, 750093], [6, 10, 750110], [11, 2, 2**40], 1000000)
    answers = [
        Atoms(np.array([[0, 2], [4, 6]]), np.array([3, 5])),
        Atoms(np.empty((0, 2), int), np.empty(0, int)),
        Atoms(np.array([[750000, 750203]]), np.array([2**39 + 113])),
    ]
    data = encode(q, answers)
    p, replies = decode(data, q.n)
    for x, y in zip(replies, answers, strict=True):
        assert np.array_equal(x.spans, y.spans) and np.array_equal(x.weight, y.weight)
    a = inspect(p, replies.__getitem__)
    b = inspect(q, answers.__getitem__)
    assert a.order == b.order and a.answer.same(b.answer)
    data["amount"][0, 0] = 0
    with pytest.raises(ValueError):
        decode(data, q.n)
