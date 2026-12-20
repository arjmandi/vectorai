import numpy as np
import pytest
from compact_wire import BITS, MODES_ALL, SAVED, SIZE, fields, header, pack, restore, unpack, write
from refresh_wire import restore as old
from test_refresh_wire import example


def test_shape():
    assert sum(BITS) == 64
    for x in [tuple(0 for b in BITS), tuple((1 << b) - 1 for b in BITS)]:
        assert unpack(pack(x)) == x
    for g, t in MODES_ALL:
        bits = fields(g, t, 4, 12, 1024, 511, 251, 260, 4048)
        f, m, s = header(bits + bytes(511 - len(bits)))
        assert (g, t) == (m, s) and f[5:11] == [1024, 531, 499, 251, 260, 4048]
    with pytest.raises(ValueError):
        fields("field", None, 4, 12, 1024, 511, 251, 260, 4096)
    with pytest.raises(ValueError):
        fields("field", None, 4, 12, 1024, 511, 251, 260, 3)
    with pytest.raises(ValueError):
        header(bytes(11))


@pytest.mark.parametrize(
    "method,setting",
    [
        ("field", None),
        ("single", None),
        ("phase", None),
        ("single", 0),
        ("field", -1),
        ("frozen", 256),
    ],
)
def test_budget(method, setting):
    w, p, public = example()
    data, r = write(w, p, public, method, 130, setting)
    assert len(data) == SIZE + r["regions"] + (r["prefix"] + r["interval"]) // 8 == 130
    expanded, pkt, prob, info = restore(data, p, public)
    assert w[32 : len(expanded)] == expanded[32:]
    if setting is None:
        from refresh_wire import write as longer

        ref, _ = longer(w, p, public, method, 130 + SAVED)
        y, z, _, meta = old(ref, p, public)
        assert expanded == y and meta == info
        np.testing.assert_array_equal(prob, z)
    for i in [0, 8, 11, len(data) - 1]:
        corrupt = bytearray(data)
        corrupt[i] ^= 1
        with pytest.raises(ValueError):
            restore(bytes(corrupt), p, public)
