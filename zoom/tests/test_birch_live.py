from types import SimpleNamespace

import numpy as np
import pytest

from experiments.birch_board import mate
from experiments.birch_live import charge
from experiments.birch_live_grade import check_ranks
from src.birch import BASE, SHAPES, Count


def test_charge_with_skip():
    total = dict(calls=0, pairs=0, tokens=0, padded=0, batches=0, split=0)
    x = dict(history=np.zeros((30, 32), "i1"), work=np.zeros((30, 32, 2), "i4"))
    net = SimpleNamespace(name="reader", t=None, pad=0, predict=lambda x, y: x)
    reader = Count(net, SHAPES[BASE])
    assert not any(charge(reader, x, total).values())
    x["work"][0, 1] = [100, 1]
    with pytest.raises(ValueError):
        charge(reader, x, total)
    x["history"][0, 1] = 1
    x["history"][18, 1] = 1
    x["work"][18, 1] = [154, 1]
    reader.predict(np.ones((2, 160)), None)
    stats = dict(total, pairs=2, calls=2, tokens=254, padded=320, batches=1)
    cost = charge(reader, x, stats)
    assert cost["longest"] == 160 and cost["squares"] == 2 * 160**2
    assert cost["issued"] == 2 * SHAPES[BASE].work(160)
    assert cost["macs"] == SHAPES[BASE].work(100) + SHAPES[BASE].work(154)


def test_control():
    assert mate(("teacher", "fixed7")) is None
    for name in ("plain4", "dynamics6", "plain8"):
        pair = (name, "next_1_8_6")
        assert pair == mate(mate(pair))
    t = np.zeros((60, 30, 32), "i4")
    a = np.full((2, 30, 6, 32), 3, "i4")
    a[1, :, 3] = 0
    check_ranks(t, a, 1, 3)
    with pytest.raises(ValueError):
        check_ranks(t, a, 0, 3)
    with pytest.raises(ValueError):
        check_ranks(t[:12], a, 1, 3)
