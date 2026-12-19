"""Reserve protected evidence before spending bits on unrelated movement actors."""

import zlib

import numpy as np
from memory_code import decompress
from owner_code import PEERS, binary_width
from window_model import reconstruct
from window_wire import (
    HEADER,
    METHODS,
    RECIP,
    TASKS,
    assemble,
    estimates,
    fit_count,
    read_rooms,
    reduce_events,
    restore_sites,
    rows_for,
    write_rooms,
)

from record import pack, unpack

MAGIC = b"VRS1"


def optional(f, off):
    return int(off[1]) + np.flatnonzero(f[off[1] : off[2], 0] == 0)


def split(f, off):
    g = f.copy()
    g[optional(f, off), 1] = -1
    return g


def allocation(remaining, n, na, critical):
    count = min(critical, fit_count(remaining, n))
    actors = min(na, 4 * (remaining - binary_width(count)))
    if actors == na:
        count = fit_count(remaining - (actors + 3) // 4, n)
    return count, actors


def fit(f, off, p, cap, method="mean"):
    sites = split(f, off)
    blocks, patch, coarse = reduce_events(sites, off, p)
    where = optional(coarse, off)
    rooms, critical = rows_for(coarse, off, "meaning")
    size = 32 + sum(map(len, blocks)) + len(patch)
    if size > cap:
        raise ValueError("Events exceed the cap")
    count, kept = allocation(cap - size, len(rooms), len(where), critical)
    loc = write_rooms(f[rooms[:count], 2])
    actors = pack(RECIP[f[where[:kept], 1]], 2) if kept else b""
    body = b"".join(blocks) + patch + loc + actors
    h = HEADER.pack(
        MAGIC,
        1,
        METHODS.index(method),
        0,
        0,
        *np.diff(off),
        *map(len, blocks),
        len(patch),
        count,
        kept,
        len(body),
        0,
    )[:-4]
    blob = assemble(h, body, cap)
    return blob, dict(
        header=32,
        events=list(map(len, blocks)),
        patch=len(patch),
        rooms=len(loc),
        actors=len(actors),
        protected=critical,
        locations=count,
        movements=len(where),
        known=kept,
        shortfall=max(0, critical - count),
        deficit=max(0, size + binary_width(critical) - cap),
        omitted=len(where) - kept,
        padding=cap - 32 - len(body),
    )


def parse_wire(w):
    if len(w) < 32:
        raise ValueError("Truncated header")
    magic, v, m, x, y, *nums = HEADER.unpack_from(w)
    patch, count, actors, size, check = nums[6:]
    ns, lengths = nums[:3], nums[3:6]
    data = w[32 : 32 + size]
    if (
        magic != MAGIC
        or v != 1
        or m >= len(METHODS)
        or x
        or y
        or min(ns) < 1
        or sum(ns) > 65535
        or patch % 3
        or count > sum(ns)
        or actors > ns[1]
        or len(data) != size
        or size != sum(lengths) + patch + binary_width(count) + (actors + 3) // 4
        or any(w[32 + size :])
        or check != zlib.crc32(data, zlib.crc32(w[:28]))
    ):
        raise ValueError("Malformed reserve packet")
    return METHODS[m], np.cumsum([0] + ns), lengths, patch, count, actors, data


def initial(wire, p):
    import struct

    m, off, lengths, patch, count, actors, data = parse_wire(wire)
    k = 0
    pieces = []
    for t, b, n in zip(TASKS, lengths, np.diff(off), strict=True):
        cells = p[f"cells{t}"]
        pieces.append(cells[decompress(data[k : k + b], int(n), cells, p[f"coef{t}"])])
        k += b
    s = np.vstack(pieces).astype(int)
    last = -1
    for i, person in struct.iter_unpack("<HB", data[k : k + patch]):
        if not last < i < len(s) or s[i, 0] < 3 or person > 6:
            raise ValueError("Bad patch")
        s[i, 1] = person
        last = i
    k += patch
    where = optional(s, off)
    order, critical = rows_for(s, off, "meaning")
    if (count, actors) != allocation(len(wire) - 32 - k, len(order), len(where), critical):
        raise ValueError("Noncanonical precision")
    end = k + binary_width(count)
    s[order[:count], 2] = read_rooms(data[k:end], count)
    if actors:
        s[where[:actors], 1] = PEERS[unpack(data[end:], actors, 2)]
    omitted = where[actors:]
    # Dummy category is only a temporary index, replaced by the public unknown-actor mean.
    s[omitted, 1] = PEERS[0]
    sites = restore_sites(s)
    x = estimates(sites, off, p)
    if len(omitted):
        if (sites[omitted, 2] != -1).any():
            raise ValueError("Unexpected known movement location")
        x[omitted] = p["unseen"]
    c = np.ones(len(s), dtype="f4")
    c[order[count:]] = 0.0
    return x, off, c, m, "priority"


def solve(wire, p, net=None, **kwargs):
    return reconstruct(*initial(wire, p), p, net, **kwargs)
