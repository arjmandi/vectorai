"""Small exact model file for y' = a x + b y + c, y(x0) = y0.

This is a mathematical hypothesis. It cannot reconstruct the source PNG.
"""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from struct import Struct
from zlib import crc32

_LAYOUT = Struct("<4s5bI")


@dataclass(frozen=True)
class Affine:
    a: int
    b: int
    c: int
    x0: int
    y0: int

    def __post_init__(self):
        if not all(
            type(v) is int and -128 <= v <= 127 for v in (self.a, self.b, self.c, self.x0, self.y0)
        ):
            raise ValueError("model needs five signed bytes")
        if not -4 <= self.x0 <= 4 or not -3 <= self.y0 <= 3:
            raise ValueError("anchor outside the field")

    def dump(self):
        head = _LAYOUT.pack(b"VAF1", self.a, self.b, self.c, self.x0, self.y0, 0)[:-4]
        return head + crc32(head).to_bytes(4, "little")

    @classmethod
    def load(cls, blob):
        if len(blob) != _LAYOUT.size:
            raise ValueError("wrong model size")
        magic, a, b, c, x0, y0, check = _LAYOUT.unpack(blob)
        if magic != b"VAF1" or crc32(blob[:-4]) != check:
            raise ValueError("bad affine model or checksum")
        return cls(a, b, c, x0, y0)

    def components(self, x):
        """Return exact terms m, k, z such that y(x) = m + k exp(z)."""
        if not self.b:
            return (
                self.y0 + Fraction(self.a, 2) * (x * x - self.x0**2) + self.c * (x - self.x0),
                0,
                0,
            )
        u = Fraction(-self.a, self.b)
        w = (u - self.c) / self.b
        return u * x + w, self.y0 - u * self.x0 - w, self.b * (x - self.x0)


PICTURED = Affine(-1, 1, 0, 1, 1)


def interval(x, digits=30, model=PICTURED):
    """Enclose the analytic answer by rationals of width <= 10**(-digits)."""
    x = Fraction(x)
    if not -4 <= x <= 4 or digits < 0:
        raise ValueError("use -4 <= x <= 4 and a nonnegative digit count")
    base, k, z = model.components(x)
    if not k or not z:
        return base + k, base + k
    tolerance = Fraction(1, 10**digits)
    term, partial, n = Fraction(1), Fraction(1), 0
    while True:
        n += 1
        term *= z / n
        if n + 1 > abs(z):
            bound = abs(k * term) / (1 - abs(z) / (n + 1))
            if 2 * bound <= tolerance:
                mid = base + k * partial
                return mid - bound, mid + bound
        partial += term


def decimal_bounds(x, digits, model=PICTURED):
    """Round endpoints outward while retaining the requested width."""
    if digits < 0:
        raise ValueError("digits must be nonnegative")
    lo, hi = interval(x, digits + 1, model)
    scale = 10 ** (digits + 1)

    def format_tick(v):
        a, b = divmod(abs(v), scale)
        return ("-" if v < 0 else "") + str(a) + "." + str(Decimal(b)).zfill(digits + 1)

    return format_tick(int(lo * scale // 1)), format_tick(-int(-hi * scale // 1))
