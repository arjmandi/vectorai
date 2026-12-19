"""Charge hard constraints first. Quantize the remaining locations as a sequence."""

import struct
import zlib

import numpy as np
from memory_code import HEADER, compress, decompress
from numpy.random import PCG64, Generator
from owner_code import METHODS, binary_width, priority, reconstruct, simplify

MAGIC = b"VTC1"
STATES = 1024


def transitions():
    rng = Generator(PCG64(817321))
    out = {}
    for b in range(4):
        r = 2**b
        choices = np.argsort(rng.integers(2**30, size=(STATES, 6)), axis=1)
        if r == 8:
            choices = np.column_stack([choices, choices[:, :2]])
        # Incoming branches indexed by destination then predecessor.
        source = np.arange(STATES * r).reshape(r, STATES).T // r
        label = choices[:, :r].reshape(r, STATES).T
        out[b] = (source.copy(), label.copy())
    return out


def schedule(n, bits):
    if n == 0:
        if bits:
            raise ValueError("Nonempty stream")
        return []
    if not 0 <= bits <= 3 * n:
        raise ValueError("Bad trellis rate")
    return np.diff(np.arange(n + 1) * bits // n)


def best_path(cost, bits):
    rates = schedule(len(cost), bits)
    lattice = transitions()
    d = np.full(STATES, np.inf)
    d[0] = 0
    trace = np.empty((len(cost), STATES), dtype=np.uint16)
    ix = np.arange(STATES)
    for i, b in enumerate(rates):
        parents, label = lattice[b]
        u = d[parents] + cost[i, label]
        choice = u.argmin(1)
        d = u[ix, choice]
        trace[i] = parents[ix, choice]
    state = int(d.argmin())
    value = 0
    for i in reversed(range(len(cost))):
        b = int(rates[i])
        value = (value << b) + (state % 2**b)
        state = int(trace[i, state])
    assert state == 0
    return value.to_bytes((bits + 7) // 8, "little")


def restore(blob, n, bits):
    if len(blob) != (bits + 7) // 8:
        raise ValueError("Wrong bit count")
    lattice = transitions()
    state = 0
    value = int.from_bytes(blob, "little")
    out = []
    for b in schedule(n, bits):
        r = 1 << int(b)
        value, branch = divmod(value, r)
        index = state * r + branch
        prev, state = divmod(index, STATES)
        out.append(lattice[b][1][state, prev])
    if value:
        raise ValueError("Invalid suffix")
    return np.array(out, int)


def encode(y, f, prior, method, cap, profile):
    task = int(prior["task"])
    sites = simplify(f)
    table = prior["cells"]
    keys = {tuple(c): j for j, c in enumerate(table)}
    body = compress([keys[tuple(c)] for c in sites], table, prior["coef"])
    exact, residual = priority(sites, task, True)
    value = 0
    for i in exact:
        value = value * 6 + int(f[i, 2])
    fixed = value.to_bytes(binary_width(len(exact)), "little")
    bits = min((cap - 32 - len(body) - len(fixed)) * 8, 3 * len(residual))
    if bits < 0:
        raise ValueError("Insufficient rate for mandatory locations")
    lookup = {tuple(k): v for k, v in zip(prior["facts"], prior["centers"], strict=True)}
    centers = np.array(
        [[lookup[(0, p, r, -1, -1)] for r in range(6)] for p in f[residual, 1]], float
    )
    geometry = ((y[residual, None] - centers) ** 2).sum(2)
    wrong = f[residual, 2, None] != np.arange(6)
    costs = geometry + (40 if profile == 0 else 0) * wrong
    code = best_path(costs, bits)
    blob = body + fixed + code
    head = HEADER.pack(
        MAGIC,
        1,
        task,
        METHODS.index(method),
        profile,
        len(f),
        len(body),
        len(fixed),
        bits,
        len(blob),
        0,
    )[:-4]
    wire = head + struct.pack("<I", zlib.crc32(blob, zlib.crc32(head))) + blob
    assert len(wire) <= cap
    return wire.ljust(cap, b"\0"), dict(
        header=32,
        base=len(body),
        mandatory=len(fixed),
        coded=len(code),
        bits=bits,
        protected=len(exact),
        remaining=len(residual),
        padding=cap - len(wire),
    )


def solve(wire, prior):
    if len(wire) < 32:
        raise ValueError("Truncated")
    magic, v, task, m, profile, n, size, fixed, bits, size_bytes, c = HEADER.unpack_from(wire)
    blob = wire[32 : 32 + size_bytes]
    if (
        magic != MAGIC
        or v != 1
        or task != int(prior["task"])
        or m >= len(METHODS)
        or profile > 1
        or not 1 <= n <= 65535
        or size_bytes != size + fixed + (bits + 7) // 8
        or len(blob) != size_bytes
        or any(wire[32 + size_bytes :])
        or c != zlib.crc32(blob, zlib.crc32(wire[:28]))
    ):
        raise ValueError("Invalid record")
    cells = prior["cells"]
    sites = cells[decompress(blob[:size], n, cells, prior["coef"])].astype(int)
    exact, residual = priority(sites, task, True)
    if fixed != binary_width(len(exact)):
        raise ValueError("Bad protected length")
    value = int.from_bytes(blob[size : size + fixed], "little")
    for i in reversed(exact):
        value, sites[i, 2] = divmod(value, 6)
    if value:
        raise ValueError("Bad protected data")
    sites[residual, 2] = restore(blob[size + fixed :], len(residual), bits)
    z = reconstruct(sites, METHODS[m], prior)
    # A cautious estimate closer to the conditional mean when many rooms are uncertain.
    if profile == 1 and len(residual):
        sites[residual, 2] = -1
        centers = {tuple(k): v for k, v in zip(prior["facts"], prior["centers"], strict=True)}
        mean = np.array([centers[tuple(c)] for c in sites[residual]], float)
        scale = min(0.99, 0.48 + 0.19 * bits / len(residual))
        z[residual] = mean + scale * (z[residual] - mean)
    return z
