import zlib

import pytest
from generic_wire import BITS, HEADER, OPTIONS, decode, encode, fields, unpack


def source():
    body = b"abcd" * 8 + bytes(range(50))
    f = HEADER.pack(b"VAM1", 1, 7, 1, 6, 40, len(body) + 32, len(body), 110, 32, 400, 2, 0)
    return f[:28] + zlib.crc32(body, zlib.crc32(f[:28])).to_bytes(4, "little") + body


@pytest.mark.parametrize("region,method", OPTIONS)
def test_preserve(region, method):
    before = source()
    data = encode(before, region, method)
    out = decode(data)
    assert out[32:] == before[32:]
    a, b = HEADER.unpack_from(before), HEADER.unpack_from(out)
    assert a[3:11] == b[3:11] and b[0] == b"VAO1" and b[2] == b[11] == 0
    assert b[12] == zlib.crc32(out[32:], zlib.crc32(out[:28]))
    with pytest.raises(ValueError):
        decode(data[:-1])
    for j in [0, 4, 8, len(data) - 1]:
        wrong = bytearray(data)
        wrong[j] ^= 1
        with pytest.raises(ValueError):
            decode(bytes(wrong))


def test_geometry():
    assert sum(BITS) == 64
    spec = tuple((1 << x) - 1 for x in BITS)
    assert unpack(fields(spec)) == spec
    with pytest.raises(ValueError):
        fields((*spec[:-1], 2))
    with pytest.raises(ValueError):
        encode(source()[:-1], "both", "raw")
