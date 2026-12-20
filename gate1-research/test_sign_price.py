import numpy as np
import pytest
import wide_wire
from angular_wire import MAGIC
from contrast_frame import Frame
from contrast_wire import parse
from sign_price import price
from turn_wire import finish


def test_sign_price():
    p = np.asarray([[0.5, 0.5, 0], [0.75, 0.125, 0.125], [0, 1, 0]])
    g = np.asarray([[4, 5, 0], [4, 5, 6], [4, 5, 0]])
    x = np.asarray([4, 6, 5])
    s = price(p, g, x, 1.0)
    assert s["bits"] == 4.0 and (s["top1"], s["top2"], s["top4"]) == (2, 2, 3)
    with pytest.raises(ValueError):
        price(p, g, np.asarray([7, 4, 5]), 0.5)


def test_wide_round_trip(monkeypatch):
    header = [MAGIC, 1, 0, 0, 0, 320, 440, 408, 0, 252, 1248, 0, 0]
    b = finish(header, bytes(408))
    rng = np.random.default_rng(815)
    n = 320
    nb = np.asarray([2] * 24 + [1] * 16 + [0] * 280)
    labels = np.arange(n * 4).reshape(n, 4)
    bank = rng.normal(size=(n, 4, 32))
    truth = rng.integers(0, 1 << nb)
    state = bank[np.arange(n), truth]
    frame = Frame({}, nb, labels, bank, None, np.flatnonzero(nb), None, None)
    monkeypatch.setattr(wide_wire, "prepare", lambda *a: frame)
    data = wide_wire.write(b, None, "field", 64, state)
    assert len(data) == 448
    restored, _ = wide_wire.restore(data, None)
    np.testing.assert_array_equal(restored, labels[np.arange(n), truth])
    for j in (0, 5, 24, 80, 442, 447):
        part = bytearray(data)
        part[j] ^= 1
        with pytest.raises(ValueError):
            wide_wire.restore(bytes(part), None)
    with pytest.raises(ValueError):
        parse(data)
