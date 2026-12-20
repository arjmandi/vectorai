import numpy as np
import pytest
from angular_wire import MAGIC, inspect
from contrast_frame import Frame, evaluate
from contrast_wire import packet, parse
from turn_wire import finish


def test_variable_comparisons():
    rng = np.random.default_rng(349)
    n = 72
    nb = rng.integers(0, 4, size=n)
    lab = np.arange(8 * n).reshape(n, 8)
    bank = rng.normal(size=(n, 8, 32))
    picked = rng.integers(0, 1 << nb)
    data = bank[np.arange(n), picked]
    f = Frame({}, nb, lab, bank, None, np.flatnonzero(nb), None, None)
    out, code, _ = evaluate(f, h=data)
    assert np.array_equal(out, lab[np.arange(n), picked])
    assert len(code) == nb.sum()
    restored, again, _ = evaluate(f, payload=code)
    assert np.array_equal(restored, out) and np.array_equal(code, again)
    with pytest.raises(ValueError):
        evaluate(f, payload=code[:-1])
    with pytest.raises(ValueError):
        evaluate(f, payload=code, h=data)


def test_packed_length_and_corruption():
    fields = [MAGIC, 1, 0, 0, 0, 320, 440, 408, 0, 252, 1248, 0, 0]
    b = finish(fields, bytes(408))
    inspect(b)
    seq = np.arange(64) % 2
    w = packet(b, "field", 2, 64, seq)
    assert len(w) == 448
    base, key, n, k, bits = parse(w)
    assert (base, key, n, k) == (b, "field", 2, 64)
    assert np.array_equal(seq, bits)
    for j in (0, 5, 12, 16, 24, 30, 87, 447):
        part = bytearray(w)
        part[j] ^= 1
        with pytest.raises(ValueError):
            parse(bytes(part))
    with pytest.raises(ValueError):
        packet(b, "field", 1, 64, seq[:32])
    with pytest.raises(ValueError):
        parse(w + b" ")
