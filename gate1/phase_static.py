"""Field-period source code and exact budget allocation, static comparator only."""

import struct
import zlib

import numpy as np
from record import pack, packed_bytes, unpack

HEADER = struct.Struct("<4sBBBBIIIIII")
MAGIC = b"VPS1"
SLOTS = 9
WIDTHS = (5, 7, 6, 3, 4)
FIELDS = len(WIDTHS)
SIZE = SLOTS * FIELDS
BASE = HEADER.size + SIZE * 2


def candidates(col):
    n = len(col)
    obs = np.eye(8, dtype=np.int32)[col]
    best = n + 1
    for p in range(1, n + 1):
        if n % p:
            continue
        hist = obs.reshape(-1, p, 8).sum(axis=0)
        sym = hist.argmax(axis=1)
        cost = n - int(hist.max(axis=1).sum())
        if cost < best:
            yield cost, sym
            best = cost
        if not best:
            return


def allocate(columns, limit):
    specs = [list(candidates(col)) for col in columns]
    limit = min(limit, sum(len(items[-1][1]) for items in specs))
    if limit < len(columns):
        raise ValueError("Insufficient control budget")
    inf = 10**8
    costs = np.full(limit + 1, inf, dtype=np.int64)
    costs[0] = 0
    history = []
    for options in specs:
        nxt = np.full_like(costs, inf)
        choices = np.full(len(nxt), -1, dtype=np.int32)
        for i, (dist, row) in enumerate(options):
            p = len(row)
            if p > limit:
                continue
            trial = costs[:-p] + dist
            keep = trial < nxt[p:]
            choices[p:][keep] = i
            nxt[p:][keep] = trial[keep]
        costs = nxt
        history.append(choices)
    pos = int(costs.argmin())
    loss = int(costs[pos])
    if loss >= inf:
        raise ValueError("Could not encode periodic control")
    parts = []
    for items, idx in zip(reversed(specs), reversed(history), strict=True):
        assert idx[pos] >= 0
        row = items[idx[pos]][1]
        parts.append(row)
        pos -= len(row)
    assert pos == 0
    return list(reversed(parts)), loss


def encode(fields, cap):
    if (
        fields.ndim != 2
        or len(fields) % SLOTS
        or fields.shape[1] != FIELDS
        or not 1 <= len(fields) <= 65535
    ):
        raise ValueError("Invalid observations")
    if (fields < -1).any() or (fields >= np.array(WIDTHS)).any():
        raise ValueError("Invalid field symbol")
    result, error = allocate((fields + 1).reshape(-1, SIZE).T, 8 * (cap - BASE) // 3)
    periods = np.array(list(map(len, result)), dtype="<u2")
    bits = pack(np.concatenate(result), 3)
    body = periods.tobytes() + bits
    head = HEADER.pack(MAGIC, 1, SLOTS, FIELDS, 3, len(fields), len(body), 0, 0, 0, 0)[:-4]
    check = zlib.crc32(body, zlib.crc32(head))
    wire = head + struct.pack("<I", check) + body
    assert len(wire) <= cap
    return wire.ljust(cap, b"\0"), error


def read(wire):
    magic, v, m, d, bits, n, length, a, b, c, check = HEADER.unpack_from(wire)
    end = HEADER.size + length
    body = wire[HEADER.size : end]
    if (
        magic != MAGIC
        or v != 1
        or m != SLOTS
        or d != FIELDS
        or bits != 3
        or n % SLOTS
        or not 0 < n <= 65535
        or a
        or b
        or c
        or len(body) != length
        or any(wire[end:])
        or check != zlib.crc32(body, zlib.crc32(wire[: HEADER.size - 4]))
    ):
        raise ValueError("Invalid static period record")
    periods = np.frombuffer(body[: 2 * SIZE], dtype="<u2").astype(int)
    if len(periods) != SIZE or np.any(periods == 0) or np.any((n // SLOTS) % periods):
        raise ValueError("Invalid periods")
    count = int(periods.sum())
    if length - 2 * SIZE != packed_bytes(count, bits):
        raise ValueError("Invalid length")
    codes = unpack(body[2 * SIZE :], count, bits).astype(int) - 1
    parts = np.split(codes, np.cumsum(periods)[:-1])
    out = np.stack([np.tile(row, n // SLOTS // len(row)) for row in parts], axis=1).reshape(
        n, FIELDS
    )
    if np.any(out >= np.array(WIDTHS)):
        raise ValueError("Invalid field")
    return out


def solve(wire, table):
    ids = read(wire)
    desired, inverse = np.unique(ids, axis=0, return_inverse=True)
    margin = (desired[:, None, :] == table["symbols"][None, :, :]).sum(axis=2)
    return table["centers"][margin.argmax(axis=1)[inverse]].astype(float)
