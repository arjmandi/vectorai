"""Mixed-radix semantic coordinates and optional geometric residuals for nine-row scenes."""

import itertools
import struct
import zlib

import numpy as np

from interpreter import PEOPLE, RECIPIENTS

# Number positions in reading order. Four movements surround the two acquisitions.
LAYOUT = list(itertools.permutations(range(9), 3))  # give, denied, affirmed
ACTORS = list(
    itertools.permutations([PEOPLE.index(p) for p in ("Mary", "John", "Sandra", "Daniel")])
)
GIVERS = [(PEOPLE.index(a), RECIPIENTS.index(b)) for a, b in itertools.permutations(RECIPIENTS, 2)]
ITEMS = list(itertools.permutations(range(3)))
ROOMS = list(itertools.permutations(range(6)))
BASES = (504, 24, 12, 6, 720, 2, 2)
STYLE = (3, 5, 5, 4, 4, 5, 5)
HEADER = struct.Struct("<4sBBBB6I")
MAGIC = b"VSC1"


def positions(order):
    g, d, a = order
    rest = [j for j in range(9) if j not in order]
    return [g, *rest, d, a]


def expand(digits):
    order, people, giver, items, places, swap, late = digits
    p, q, r, s = ACTORS[people]
    a, b = GIVERS[giver]
    t, u, v = ITEMS[items]
    rooms = ROOMS[places]
    i, j = (q, p) if swap else (p, q)
    x, y = (q, p) if late else (p, q)
    result = np.empty((9, 5), int)
    result[positions(LAYOUT[order])] = [
        (4, a, -1, t, b),
        (0, p, rooms[0], -1, -1),
        (0, q, rooms[1], -1, -1),
        (2, i, -1, u, -1),
        (2, j, -1, v, -1),
        (0, x, rooms[2], -1, -1),
        (0, y, rooms[3], -1, -1),
        (1, r, rooms[4], -1, -1),
        (0, s, rooms[5], -1, -1),
    ]
    return result


def analyze(rows):
    verb, who, room, item, recipient = rows.T
    (g,) = np.flatnonzero(verb == 4)
    (d,) = np.flatnonzero(verb == 1)
    (a,) = np.flatnonzero((verb == 0) & ~np.isin(who, who[verb == 2]))
    pos = positions((g, d, a))
    j, k = pos[1:3]
    coords = (
        LAYOUT.index((g, d, a)),
        ACTORS.index(tuple(who[[j, k, d, a]])),
        GIVERS.index((who[g], recipient[g])),
        ITEMS.index(tuple(item[[g, *pos[3:5]]])),
        ROOMS.index(tuple(room[[j, k, *pos[5:]]])),
        int(who[pos[3]] == who[k]),
        int(who[pos[5]] == who[k]),
    )
    if not np.array_equal(rows, expand(coords)):
        raise ValueError("Outside scene grammar")
    return coords, pos


def radix(values, bases):
    value = 0
    for row in values:
        for x, b in zip(row, bases, strict=True):
            if not 0 <= x < b:
                raise ValueError("Bad digit")
            value = value * b + int(x)
    return value.to_bytes(width(len(values), bases), "little")


def width(n, bases):
    import math

    return ((math.prod(bases) ** n - 1).bit_length() + 7) // 8


def unradix(blob, n, bases):
    if len(blob) != width(n, bases):
        raise ValueError("Bad length")
    value = int.from_bytes(blob, "little")
    out = np.empty((n, len(bases)), int)
    for i in reversed(range(n)):
        for j in reversed(range(len(bases))):
            value, out[i, j] = divmod(value, bases[j])
    if value:
        raise ValueError("Bad high part")
    return out


def stream(x, bases):
    # Alternate dictionary of whole coordinate tuples, including paid order.
    palette, ids = np.unique(x, axis=0, return_inverse=True)
    table = (
        struct.pack("<H", len(palette))
        + radix(palette, bases)
        + radix(ids.reshape(-1, 1), (len(palette),))
    )
    return min(
        enumerate((radix(x, bases), table, zlib.compress(x.T.astype("<u2").tobytes(), 9))),
        key=lambda t: len(t[1]),
    )


def recover(blob, n, bases, code):
    if not n and not blob and not code:
        return np.empty((0, len(bases)), int)
    if code == 0:
        return unradix(blob, n, bases)
    if code == 1:
        (k,) = struct.unpack_from("<H", blob)
        if not 1 <= k <= n:
            raise ValueError("Bad palette")
        end = 2 + width(k, bases)
        return unradix(blob[2:end], k, bases)[unradix(blob[end:], n, (k,)).ravel()]
    if code != 2:
        raise ValueError("Bad stream")
    size = 2 * n * len(bases)
    d = zlib.decompressobj()
    raw = d.decompress(blob, size + 1)
    if len(raw) != size or not d.eof or d.unused_data or d.unconsumed_tail:
        raise ValueError("Bad compressed stream")
    v = np.frombuffer(raw, "<u2").reshape(len(bases), n).T.astype(int)
    if np.any(v >= bases):
        raise ValueError("Bad symbol")
    return v


def encode(digits, styles, cap, method=0):
    a, geometry = stream(digits, BASES)
    space = cap - HEADER.size - len(geometry)
    if space < 0:
        raise ValueError("Semantic budget exceeded")
    b, residual = stream(styles, STYLE)
    k = len(styles)
    if len(residual) > space:
        k = 0
        while k < len(styles) and width(k + 1, STYLE) <= space:
            k += 1
        b, residual = 0, radix(styles[:k], STYLE)
    body = geometry + residual
    parts = (MAGIC, 1, a, b, method, len(digits), k, len(geometry), len(body), 0)
    head = HEADER.pack(*parts, 0)[:-4]
    wire = head + struct.pack("<I", zlib.crc32(body, zlib.crc32(head))) + body
    assert len(wire) <= cap
    return wire.ljust(cap, b"\0"), dict(
        header=32,
        semantic=len(geometry),
        residual=len(residual),
        full_scenes=k,
        padding=cap - len(wire),
        coding=[a, b],
    )


def read(wire):
    if len(wire) < 32:
        raise ValueError("Truncated header")
    magic, v, a, b, method, n, k, m, size, reserved, check = HEADER.unpack_from(wire)
    body = wire[32 : 32 + size]
    if (
        magic != MAGIC
        or v != 1
        or reserved
        or method > 2
        or not 1 <= n <= 7281
        or k > n
        or m > size
        or size != len(body)
        or any(wire[32 + size :])
        or check != zlib.crc32(body, zlib.crc32(wire[:28]))
    ):
        raise ValueError("Invalid record")
    digits = recover(body[:m], n, BASES, a)
    styles = recover(body[m:], k, STYLE, b)
    fields = np.vstack([expand(row) for row in digits])
    pos = np.array([positions(LAYOUT[i]) for i in digits[:, 0]]) + 9 * np.arange(n)[:, None]
    return fields, pos, styles, method


def indices(fields, model):
    key = np.ravel_multi_index((fields + 1).T, (6, 8, 7, 4, 5))
    ids = model["lookup"][key]
    if (ids < 0).any():
        raise ValueError("Unknown fact combination")
    return ids


def prototypes(model, ids, types):
    base = model["residual"][types].astype(float)
    if "left" in model:
        base += (model["left"][ids].astype(float) @ model["right"].astype(float)).reshape(
            len(ids), 5, 24
        )
    return base


def initial(fields, pos, styles, model):
    ids = indices(fields, model)
    z = model["means"][ids].astype(float)
    stationary = pos[:, 7:].ravel()
    z[stationary] = model["stationary"][ids[stationary]]
    active = pos[: len(styles), :7].ravel()
    z[active] += prototypes(model, ids[active], fields[active, 0])[
        np.arange(len(active)), styles.ravel()
    ]
    return z


def solve(wire, prior, reference=False):
    fields, pos, styles, method = read(wire)
    z = initial(fields, pos, styles, prior)
    if method == 0:
        return z
    if method in (1, 2):
        import spectral as law

        family = "ode" if method == 1 else "direct"
        drive = z / law.A
        for _ in range(9):
            drive += (z - law.endpoint(drive, family)) / law.A
        return law.endpoint(drive, family, reference)
    raise ValueError("Unknown decoder")
