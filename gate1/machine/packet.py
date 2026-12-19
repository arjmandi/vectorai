"""Portable variable-rate coefficients for the application-conditioned equation family."""

import struct
import zlib
from dataclasses import dataclass

import numpy as np

MAGIC = b"VAM1"
HEADER = struct.Struct("<4sBBBBIIIIII")
BASE = struct.Struct("<4sBBBBIIIII")
FAMILIES = ("ode", "direct")
MODES = 32
WIDTH = 24
BLOCK = 4
TILE = 16
HAAR = np.array(
    [
        [0.5, 0.5, 0.5, 0.5],
        [0.5, 0.5, -0.5, -0.5],
        [2**-0.5, -(2**-0.5), 0.0, 0.0],
        [0.0, 0.0, 2**-0.5, -(2**-0.5)],
    ]
)


@dataclass(frozen=True)
class Design:
    family: str
    flags: int

    def __post_init__(self):
        if self.family not in FAMILIES or not 0 <= self.flags < 16:
            raise ValueError("Invalid architecture")

    @property
    def memory(self):
        return bool(self.flags & 1)

    @property
    def global_graph(self):
        return bool(self.flags & 2)

    @property
    def heads(self):
        return 4 if self.flags & 4 else 1

    @property
    def hierarchy(self):
        return bool(self.flags & 8)

    @property
    def code(self):
        return f"{self.family}-{self.flags:02d}"


def groups(n):
    if not 1 <= n <= 2**22:
        raise ValueError("Invalid collection length")
    return ((n + TILE - 1) // TILE) * 4


def available(n, cap):
    size = min(cap - HEADER.size, groups(n) * MODES // 8)
    if size < 2:
        raise ValueError("Need a header and two nonempty payloads")
    return size


def order(n, cap, hierarchy):
    count = available(n, cap) * 8
    g = groups(n)
    limit = np.diff(np.arange(g + 1, dtype=np.int64) * count // g)
    live = np.arange(MODES)[None, :] < limit[:, None]
    ids = np.arange(g * MODES).reshape(g, MODES)
    if hierarchy:
        # All coarsest coefficients first across every tile. Interleave groups within level.
        ids = ids.reshape(-1, 4, MODES).transpose(1, 2, 0)
    else:
        ids = ids.T
    sequence = ids.ravel()
    return sequence[live.ravel()[sequence]]


def masks(n, cap, hierarchy):
    seq = order(n, cap, hierarchy)
    cut = (len(seq) // 16) * 8
    shape = (groups(n), MODES)
    out = np.zeros(shape, dtype=bool)
    out.flat[seq] = True
    first = np.zeros_like(out)
    first.flat[seq[:cut]] = True
    return first, out


def write(signs, n, cap, design, profile):
    if not 0 <= profile < 10:
        raise ValueError("Unknown use")
    seq = order(n, cap, design.hierarchy)
    if signs.shape != (groups(n), MODES):
        raise ValueError("Coefficient shape mismatch")
    selected = signs.ravel()[seq]
    if not np.all(abs(selected) == 1) or np.count_nonzero(signs) != len(seq):
        raise ValueError("Only active coefficients can carry signs")
    data = np.packbits(selected > 0, bitorder="little").tobytes()
    cut = len(data) // 2
    fields = (MAGIC, 1, FAMILIES.index(design.family), design.flags, profile, n, len(data), cut, 0)
    head = HEADER.pack(*fields, 0, 0)[:-8]
    # The first checksum includes only structural metadata and the delivered prefix.
    first_crc = zlib.crc32(data[:cut], zlib.crc32(head))
    full_crc = zlib.crc32(data[cut:], first_crc)
    return (
        head + struct.pack("<I", first_crc) + data[:cut] + struct.pack("<I", full_crc) + data[cut:]
    )


def read(wire):
    if len(wire) < BASE.size:
        raise ValueError("Missing header")
    magic, version, family, flags, profile, n, size, cut, reserved, base_crc = BASE.unpack_from(
        wire
    )
    if (
        magic != MAGIC
        or version != 1
        or family >= len(FAMILIES)
        or flags >= 16
        or profile >= 10
        or reserved
        or size < 2
        or size > groups(n) * MODES // 8
        or cut != size // 2
    ):
        raise ValueError("Invalid equation header")
    end = BASE.size + cut
    data = wire[BASE.size : end]
    if len(wire) not in (end, HEADER.size + size):
        raise ValueError("Incomplete packet")
    if zlib.crc32(data[:cut], zlib.crc32(wire[: HEADER.size - 8])) != base_crc:
        raise ValueError("Invalid base packet")
    if len(wire) > end:
        full_crc = struct.unpack_from("<I", wire, end)[0]
        data += wire[end + 4 :]
        if zlib.crc32(data[cut:], base_crc) != full_crc:
            raise ValueError("Invalid enhancement")
    design = Design(FAMILIES[family], flags)
    seq = order(n, HEADER.size + size, design.hierarchy)
    active = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    signs = np.zeros((groups(n), MODES))
    signs.flat[seq[: len(active)]] = active.astype(float) * 2 - 1
    return design, profile, n, signs


def prefix(wire):
    read(wire)
    return wire[: BASE.size + BASE.unpack_from(wire)[7]]
