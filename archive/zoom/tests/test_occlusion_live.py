from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.edge_reader import Packed
from src.occlusion_live import choose, deliver, flat, read_keys, visible_bytes


def sample():
    b = Packed((0, 4, 3, 7, 2), ((1,), (2,), (3,)), (-1, 0, 1, 2, -1), 5)
    keys = np.array([1, 4, 17, 31, 34], dtype="i")
    p = SimpleNamespace(
        ptr=np.array([0, 2, 4, 5]), keys=keys, raw=np.array([0.5, -1.0, -0.8, 4.0, -5.0])
    )
    return SimpleNamespace(
        eligible=np.ones(3, bool),
        proposals=p,
        blocks=[b],
        offsets=[0],
        membership=[0, 3],
        sentences=[0, 1, 2],
    )


def test_stored_view():
    book = sample()
    predicted = np.array([True, True, True, False, True])
    ptr, keys, fees = deliver(None, book, np.zeros(3, bool), predicted)
    assert keys.tolist() == [4, 17, 31, 34]
    assert ptr.tolist() == [0, 1, 3, 4]
    assert (fees >= 0).all()
    assert visible_bytes(book.blocks) == 68
    assert flat([np.empty(0, "i"), np.array([5, 6])])[0].tolist() == [0, 0, 2]
    assert choose(book, "full", None, None, 1)[0].all()
    with pytest.raises(ValueError):
        choose(book, "full", None, None, 0.5)
    with pytest.raises(ValueError):
        deliver(None, book, np.zeros(3, bool), None)


def test_one_exact(monkeypatch):
    book = sample()

    class Reader:
        def start(self, t):
            assert t == book.blocks[0].tokens
            return t

    def read(reader, event, checkpoint, attention, depth):
        assert checkpoint == {12: book.blocks[0].tokens}
        assert depth == 12
        assert event.sentence == 0
        z = torch.full((2, 96), -1.0)
        z[0, 5] = 3.0
        return z

    monkeypatch.setattr("src.occlusion_live.read", read)
    ptr, keys, fees = deliver(Reader(), book, np.array([True, False, False]), np.zeros(5, bool))
    assert ptr.tolist() == [0, 1, 2, 2]
    assert keys.tolist() == [3 * 96 + 5, 31]
    with pytest.raises(ValueError):
        read_keys(np.ones(6), np.arange(2), 0)
