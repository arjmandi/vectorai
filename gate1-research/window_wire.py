"""Event coordinates, paid precision, and the 32-byte mixed-task wire layout."""

import struct
import zlib

import numpy as np
from memory_code import compress, decompress
from owner_code import PEERS, binary_width, ownership, priority, simplify
from trellis import best_path, restore

from interpreter import PEOPLE, RECIPIENTS

HEADER = struct.Struct("<4sBBBB10HI")
MAGIC = b"VWC1"
TASKS = (2, 5, 9)
ACTORS = np.array([PEOPLE.index(p) for p in RECIPIENTS] + [-1])
RECIP = np.array([RECIPIENTS.index(p) if p in RECIPIENTS else -1 for p in PEOPLE] + [-1])
METHODS = ("mean", "point", "frozen", "one", "tied", "stack", "ode", "deep")
PROFILES = ("priority", "meaning", "state")


def sites_by_task(rows, off):
    return [rows[a:b] for a, b in zip(off[:-1], off[1:], strict=True)]


def reduce_events(fields, off, p):
    blobs = []
    data = simplify(fields)
    patches = bytearray()
    last = np.full(3, -1, int)
    for i, (v, a, _r, o, b) in enumerate(fields):
        if o < 0:
            continue
        if v >= 3 and a != last[o]:
            patches.extend(struct.pack("<HB", i, int(a)))
            data[i, 1] = a
        last[o] = a if v == 2 else b
    coded = simplify(fields)
    for t, rows in zip(TASKS, sites_by_task(coded, off), strict=True):
        cells = p[f"cells{t}"]
        lookup = {tuple(c): j for j, c in enumerate(cells)}
        indices = np.array([lookup[tuple(c)] for c in rows])
        blobs.append(compress(indices, cells, p[f"coef{t}"]))
    return blobs, bytes(patches), data


def positions(sites, off):
    groups = sites_by_task(sites, off)
    keep = []
    other = []
    for i, t in enumerate(TASKS):
        a, b = priority(groups[i], t, True)
        keep.append(a + off[i])
        other.append(b + off[i])
    return np.concatenate([keep[2], keep[0], keep[1]]), np.concatenate(
        [other[2], other[0], other[1]]
    )


def write_rooms(rooms):
    acc = 0
    for r in rooms:
        if not 0 <= r < 6:
            raise ValueError("Invalid room")
        acc = acc * 6 + int(r)
    return acc.to_bytes(binary_width(len(rooms)), "little")


def read_rooms(b, n):
    code = int.from_bytes(b, "little")
    out = np.empty(n, int)
    for j in reversed(range(n)):
        code, out[j] = divmod(code, 6)
    if code:
        raise ValueError("Bad room digit")
    return out


def fit_count(budget, available):
    return min(available, int(8 * max(0, budget) / np.log2(6)))


def restore_sites(sites, method="scan"):
    v = sites.copy()
    hidden = np.flatnonzero((v[:, 0] >= 3) & (v[:, 1] < 0))
    if len(hidden):
        u = ownership(v, method)
        v[hidden, 1] = u.argmax(1)
    g = np.flatnonzero(v[:, 0] == 4)
    if len(g):
        v[g, 4] = PEERS[(RECIP[v[g, 1]] + v[g, 4]) % 4]
    return v


def estimates(sites, off, p):
    out = []
    for t, rows in zip(TASKS, sites_by_task(sites, off), strict=True):
        lookup = {tuple(c): j for j, c in enumerate(p[f"facts{t}"])}
        ids = [lookup[tuple(row)] for row in rows]
        out.append(p[f"means{t}"][ids])
    return np.vstack(out).astype("f4")


def rows_for(sites, off, profile):
    keep, other = positions(sites, off)
    if profile == "meaning":
        keep = np.r_[keep, other[other >= off[2]]]
        other = other[other < off[2]]
    return np.r_[keep, other], len(keep)


def header(off, lengths, method, profile, patch, count, bits, used, empty):
    return HEADER.pack(
        MAGIC,
        1,
        METHODS.index(method),
        PROFILES.index(profile),
        int(empty),
        *np.diff(off),
        *lengths,
        patch,
        count,
        bits,
        used,
        0,
    )[:-4]


def assemble(h, data, cap):
    out = h + struct.pack("<I", zlib.crc32(data, zlib.crc32(h))) + data
    if len(out) > cap:
        raise ValueError("Outside rate")
    return out.ljust(cap, b"\0")


def relabel(wire, method):
    size = HEADER.unpack_from(wire)[-2]
    h = wire[:5] + bytes([METHODS.index(method)]) + wire[6:28]
    return assemble(h, wire[32 : 32 + size], len(wire))


def room_vectors(sites, off, p, which):
    # Gather six prototypes per affected row without any source identities.
    lookup = np.zeros((3, 7, 6, 1536), np.float32)
    for k, t in enumerate(TASKS):
        for (v, a, r, _, _), x in zip(p[f"facts{t}"], p[f"means{t}"], strict=True):
            if v == 0 and r >= 0:
                lookup[k, a, r] = x
    g = np.searchsorted(off[1:], which, side="right")
    z = lookup[g, sites[which, 1]]
    assert (np.linalg.norm(z, axis=-1) > 0).all()
    return z


def fit(y, f, off, p, cap, profile, pre=None):
    blobs, patch, sites = reduce_events(f, off, p) if pre is None else pre
    lengths = list(map(len, blobs))
    room = cap - 32 - sum(lengths) - len(patch)
    if room < 0:
        h = header(off, [0, 0, 0], "mean", profile, 0, 0, 0, 0, True)
        return assemble(h, b"", cap), dict(
            empty=1,
            header=32,
            events=[0] * 3,
            patch=0,
            locations=0,
            residual=0,
            protected=0,
            bits=0,
            padding=cap - 32,
            overflow=-room,
        )
    order, protect = rows_for(sites, off, profile)
    max_count = fit_count(room, len(order))
    count = max_count if profile == "priority" else min(max_count, protect)
    exact, remaining = order[:count], order[count:]
    fixed = write_rooms(f[exact, 2])
    bits = min((room - len(fixed)) * 8, 3 * len(remaining)) if profile != "priority" else 0
    code = b""
    if bits:
        lookup = room_vectors(sites, off, p, remaining)
        err = ((lookup - y[remaining, None]) ** 2).sum(2)
        if profile == "meaning":
            err += 256 * (f[remaining, 2, None] != np.arange(6))
        code = best_path(err, bits)
    payload = b"".join(blobs) + patch + fixed + code
    h = header(off, lengths, "mean", profile, len(patch), count, bits, len(payload), False)
    return assemble(h, payload, cap), dict(
        empty=0,
        header=32,
        events=lengths,
        patch=len(patch),
        locations=len(fixed),
        residual=len(code),
        protected=count,
        bits=bits,
        padding=cap - 32 - len(payload),
        overflow=0,
    )


def parse_wire(wire):
    if len(wire) < 32:
        raise ValueError("Incomplete header")
    magic, v, m, p, empty, *nums = HEADER.unpack_from(wire)
    n = nums[:3]
    lengths = nums[3:6]
    patch, count, bits, used, check = nums[6:]
    blob = wire[32 : 32 + used]
    if (
        magic != MAGIC
        or v != 1
        or m >= len(METHODS)
        or p >= len(PROFILES)
        or empty > 1
        or min(n) < 1
        or sum(n) > 65535
        or patch % 3
        or count > sum(n)
        or (empty and used)
        or used != sum(lengths) + patch + binary_width(count) + (bits + 7) // 8
        or len(blob) != used
        or any(wire[32 + used :])
        or check != zlib.crc32(blob, zlib.crc32(wire[:28]))
    ):
        raise ValueError("Malformed event record")
    return METHODS[m], PROFILES[p], np.cumsum([0] + n), lengths, patch, count, bits, blob


def initial(wire, p):
    method, profile, off, lengths, patch, count, bits, blob = parse_wire(wire)
    n = off[-1]
    if not blob:
        return (
            np.broadcast_to(p["center"], (n, len(p["center"]))).copy(),
            off,
            np.zeros(n),
            method,
            profile,
        )
    rows = []
    k = 0
    for t, size, length in zip(TASKS, lengths, np.diff(off), strict=True):
        cells = p[f"cells{t}"]
        rows.append(cells[decompress(blob[k : k + size], int(length), cells, p[f"coef{t}"])])
        k += size
    sites = np.vstack(rows).astype(int)
    last = -1
    for i, person in struct.iter_unpack("<HB", blob[k : k + patch]):
        if not last < i < n or sites[i, 0] < 3 or person > 6:
            raise ValueError("Bad patch")
        sites[i, 1] = person
        last = i
    k += patch
    order, _ = rows_for(sites, off, profile)
    if count > len(order):
        raise ValueError("Invalid count")
    width = binary_width(count)
    exact = order[:count]
    other = order[count:]
    sites[exact, 2] = read_rooms(blob[k : k + width], count)
    sites = restore_sites(sites)
    x = estimates(sites, off, p)
    confidence = np.ones(n, dtype="f4")
    confidence[other] = 0.0
    if bits:
        ix = restore(blob[k + width :], len(other), bits)
        scale = min(0.995, 0.33 + 0.23 * bits / len(other)) if profile == "state" else 0.85
        x[other] += scale * (
            room_vectors(sites, off, p, other)[np.arange(len(other)), ix] - x[other]
        )
        confidence[other] = scale
    return x, off, confidence, method, profile
