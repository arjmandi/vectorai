"""A three-level address record. Decoding uses only the Python standard library."""

import hashlib
from dataclasses import dataclass

MAGIC = b"VQ1\0"
LIMITS = (48, 112, 224)


def _digest(raw):
    return hashlib.sha256(raw).digest()[:16]


def _encode(v):
    if type(v) is not int or v < 0 or v > 0xFFFFFFFF:
        raise ValueError("Invalid address")
    out = bytearray()
    while v >= 128:
        out.append(128 + (v & 127))
        v >>= 7
    out.append(v)
    return bytes(out)


def _decode(raw, i):
    v = 0
    for shift in range(0, 35, 7):
        if i >= len(raw):
            raise ValueError("Truncated input")
        k = raw[i]
        v |= (k & 127) << shift
        i += 1
        if not (k & 128):
            if (not k and shift > 0) or v > 0xFFFFFFFF:
                raise ValueError("Invalid variable length integer")
            return v, i
    raise ValueError("Address too large")


def _check(body, layers):
    if not isinstance(body, str) or len(layers) != 3:
        raise ValueError("Expected text and three levels")
    prev = ()
    for cap, seq in zip(LIMITS, layers, strict=True):
        last = -1
        words = 0
        for a, b in seq:
            if not (0 <= a < b <= len(body) and a > last):
                raise ValueError("Out-of-range or overlapping interval")
            if (
                (a and not body[a - 1].isspace())
                or (b < len(body) and not body[b].isspace())
                or body[a].isspace()
                or body[b - 1].isspace()
            ):
                raise ValueError("Interval splits a source word")
            words += len(body[a:b].split())
            last = b
        if words > cap:
            raise ValueError("Word budget exceeded")
        if not all(any(left <= x and y <= right for left, right in seq) for x, y in prev):
            raise ValueError("Earlier address was lost")
        prev = seq


def pack(body, layers):
    """Use increasing half-open character offsets on an externally stored normalized body."""
    _check(body, layers)
    out = bytearray(MAGIC)
    out.extend(_digest(body.encode()))
    for seq in layers:
        out.extend(_encode(len(seq)))
        last = 0
        for a, b in seq:
            out.extend(_encode(a - last))
            out.extend(_encode(b - a))
            last = b
    return bytes(out) + _digest(out)


@dataclass(frozen=True)
class Card:
    body: str
    layers: tuple

    @classmethod
    def open(cls, body, encoded):
        if (
            not isinstance(body, str)
            or not isinstance(encoded, bytes)
            or not encoded.startswith(MAGIC)
        ):
            raise ValueError("Unknown format or source")
        data = encoded[:-16]
        if len(data) < 23 or _digest(data) != encoded[-16:]:
            raise ValueError("Corrupt plan")
        if _digest(body.encode()) != data[4:20]:
            raise ValueError("Wrong source")
        i = 20
        layers = []
        for cap in LIMITS:
            n, i = _decode(data, i)
            if n > cap:
                raise ValueError("Excessive number of intervals")
            seq = []
            last = 0
            for _ in range(n):
                gap, i = _decode(data, i)
                length, i = _decode(data, i)
                a = last + gap
                last = a + length
                seq.append((a, last))
            layers.append(tuple(seq))
        if i != len(data):
            raise ValueError("Unexpected trailing bytes")
        _check(body, layers)
        return cls(body, tuple(layers))

    def view(self, k):
        if type(k) is not int or k not in (0, 1, 2):
            raise ValueError("Expected 0, 1 or 2")
        return tuple(self.body[a:b] for a, b in self.layers[k])

    def display(self, k):
        return "\n[…]\n".join(self.view(k))
