from types import SimpleNamespace

import numpy as np
import pytest

from src.gardenia_read import batches, issue, verify
from src.guten import Shelf


def test_order_ideal():
    verify(np.array([[0, 1], [1, 2], [0, 2], [3, 4]]))
    for v in ([[0, 2]], [[0, 1], [1, 2], [0, 1]], [[2, 1]], [[1, 4], [1, 2], [3, 4]]):
        with pytest.raises(ValueError):
            verify(np.array(v))


def test_inputs():
    shelf = Shelf.build(["First group of words.", "Group two."])
    z = dict(ptr=np.array([0, 2, 3]), intervals=np.array([[0, 2], [4, 6], [1, 4]]))

    class Tok:
        def encode_batch(self, items):
            assert list(items) == [
                ("Q1", "First group"),
                ("Q1", "Group two."),
                ("Q2", "group of words."),
            ]
            return [SimpleNamespace(ids=[1, 2], sequence_ids=[0, 1]) for _ in items]

    calls, sig = issue(shelf, ["Q1", "Q2"], z, Tok())
    assert (
        len(calls) == 3
        and len(sig) == 64
        and [k.at for b in batches(calls) for k in b] == [0, 1, 2]
    )
    z["intervals"][0] = [0, 5]
    with pytest.raises(ValueError):
        issue(shelf, ["Q1", "Q2"], z, Tok())
