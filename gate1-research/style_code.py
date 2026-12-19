"""Static control for the remaining bits after exact semantic coordinates."""

import math
import struct
import zlib

import numpy as np
from numpy.random import PCG64, Generator
from scene_codec import (
    BASES,
    HEADER,
    LAYOUT,
    STYLE,
    expand,
    indices,
    positions,
    prototypes,
    radix,
    unradix,
    width,
)

STATES = 2048
MAGIC = b"VST1"


def plan(scenes, bits):
    k = np.array(STYLE)
    if not 0 < bits < scenes * math.log2(math.prod(STYLE)):
        raise ValueError("invalid style budget")
    lo, hi = 1.0, 1.0e8
    for _ in range(70):
        a = (lo + hi) / 2
        p = (k - 1) / (a + k - 1)
        rate = np.log2(k) + p * np.log2(p / (k - 1)) + (1 - p) * np.log2(1 - p)
        if rate.sum() * scenes > bits:
            hi = a
        else:
            lo = a
    schedule = np.rint(np.cumsum(np.tile(rate, scenes))).astype(int)
    step = np.diff(np.r_[0, schedule])
    if not (schedule[-1] == bits and step.min() >= 0 and step.max() <= 3):
        raise ArithmeticError("bad schedule")
    return step, 1 - k * p / (k - 1)


def graph():
    rng = Generator(PCG64(804251))
    lattice = {}
    for j, k in enumerate(STYLE):
        order = np.argsort(rng.integers(2**30, size=(STATES, k)), axis=1)
        for b in range(4):
            branches = 1 << b
            parents = np.arange(STATES * branches).reshape(branches, STATES).T // branches
            code = order[:, np.arange(branches) % k].reshape(branches, STATES).T
            lattice[j, b] = (parents.copy(), code.copy())
    return lattice


def viterbi(cost, schedule):
    lattice = graph()
    scores = np.full(STATES, np.inf)
    scores[0] = 0
    trace = np.empty((len(cost), STATES), dtype="u2")
    ix = np.arange(STATES)
    for i, b in enumerate(schedule):
        parents, label = lattice[i % 7, int(b)]
        u = scores[parents] + cost[i, label]
        choice = u.argmin(1)
        scores = u[ix, choice]
        trace[i] = parents[ix, choice]
    state = int(scores.argmin())
    optimum = scores[state]
    value = 0
    for i in reversed(range(len(cost))):
        b = int(schedule[i])
        value = (value << b) + (state % (1 << b))
        state = int(trace[i, state])
    assert state == 0
    return value.to_bytes((int(sum(schedule)) + 7) // 8, "little"), optimum


def sequence(blob, schedule):
    lattice = graph()
    state = 0
    value = int.from_bytes(blob, "little")
    out = []
    for i, b in enumerate(schedule):
        r = 1 << int(b)
        value, branch = divmod(value, r)
        parent, state = divmod(state * r + branch, STATES)
        out.append(lattice[i % 7, int(b)][1][state, parent])
    if value:
        raise ValueError("nonzero unused bits")
    return np.array(out)


def components(digits, model):
    fields = np.vstack([expand(row) for row in digits])
    pos = (
        np.array([positions(LAYOUT[i]) for i in digits[:, 0]]) + 9 * np.arange(len(digits))[:, None]
    )
    ids = indices(fields, model)
    active = pos[:, :7].ravel()
    z = model["means"][ids].astype(float)
    stat = pos[:, 7:].ravel()
    z[stat] = model["stationary"][ids[stat]]
    pool = prototypes(model, ids[active], fields[active, 0])
    return z, active, pool


def encode(y, digits, styles, model, profile, cap):
    n = len(digits)
    semantics = radix(digits, BASES)
    bits = 8 * (cap - 32 - len(semantics))
    schedule, shrink = plan(n, bits)
    x, rows, pool = components(digits, model)
    if profile == 1:
        pool *= np.tile(shrink, n)[:, None, None]
    dist = np.sum((y[rows, None] - x[rows, None] - pool) ** 2, axis=-1)
    if profile == 0:
        wrong = styles.reshape(-1, 1) != np.arange(5)
        dist = wrong + dist / (1 + dist.max() * len(dist))
    codes, score = viterbi(dist, schedule)
    recovered = sequence(codes, schedule)
    np.testing.assert_allclose(dist[np.arange(len(dist)), recovered].sum(), score, atol=1.0e-7)
    body = semantics + codes
    head = HEADER.pack(MAGIC, 1, profile, 0, 0, n, len(semantics), bits, len(body), 0, 0)[:-4]
    data = head + struct.pack("<I", zlib.crc32(body, zlib.crc32(head))) + body
    assert len(data) == cap
    return data, dict(
        semantic=len(semantics),
        residual=len(codes),
        header=32,
        style_misses=int((styles.ravel() != recovered).sum()),
        shrink=shrink.tolist(),
    )


def solve(data, prior):
    if len(data) < 32:
        raise ValueError("short packet")
    magic, v, p, a, b, n, m, bits, size, z, crc = HEADER.unpack_from(data)
    blob = data[32:]
    if (
        magic != MAGIC
        or v != 1
        or p > 1
        or a
        or b
        or z
        or not 1 <= n <= 7281
        or m != width(n, BASES)
        or size != len(blob)
        or size * 8 != m * 8 + bits
        or crc != zlib.crc32(blob, zlib.crc32(data[:28]))
    ):
        raise ValueError("invalid packet")
    digits = unradix(blob[:m], n, BASES)
    schedule, shrink = plan(n, bits)
    labels = sequence(blob[m:], schedule)
    x, rows, pool = components(digits, prior)
    part = pool[np.arange(len(rows)), labels]
    if p == 1:
        part *= np.tile(shrink, n)[:, None]
    x[rows] += part
    return x
