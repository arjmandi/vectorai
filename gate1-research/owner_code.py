"""Candidate interaction law and direct prefix product, using only paid events."""

import struct
import zlib

import numpy as np
from memory_code import HEADER, compress, decompress

from interpreter import PEOPLE, RECIPIENTS

MAGIC = b"VOW1"
PEERS = np.array([PEOPLE.index(p) for p in RECIPIENTS])
METHODS = ("scan", "ode", "one", "off")


def binary_width(n):
    return ((6**n - 1).bit_length() + 7) // 8


def simplify(f):
    sites = f.copy()
    sites[:, 2] = -1
    sites[sites[:, 0] >= 3, 1] = -1
    # Relative transformation on recipient coordinates, one of three rotations.
    ix = np.flatnonzero(f[:, 0] == 4)
    if len(ix):
        loc = np.full(7, -1, int)
        loc[PEERS] = np.arange(4)
        sites[ix, 4] = (loc[f[ix, 4]] - loc[f[ix, 1]]) % 4
        if not (sites[ix, 4] > 0).all():
            raise ValueError("Invalid transfer")
    return sites


def priority(sites, task, split=False):
    # Recover deterministic importance from the coarse event stream, without questions.
    rank = np.full(len(sites), 3)
    latest = np.full(7, -1)
    held = np.full(3, -1)
    for i, (v, p, _, o, _b) in enumerate(sites):
        if v < 2:
            latest[p] = i
            if v == 1 or (task == 2 and p in held):
                rank[i] = 0
        if v == 2:
            held[o] = p
            if task == 2 and latest[p] != -1:
                rank[latest[p]] = 1
        if v == 3:
            held[o] = -1
    indices = np.flatnonzero(sites[:, 0] < 2)
    if split:
        return indices[rank[indices] < 3], indices[rank[indices] == 3]
    return indices[np.argsort(rank[indices], kind="stable")]


def encode(f, prior, method, cap, repair=False):
    task = int(prior["task"])
    data = simplify(f)
    table = prior["cells"]
    keys = {tuple(c): j for j, c in enumerate(table)}
    indices = [keys[tuple(c)] for c in data]
    body = compress(indices, table, prior["coef"])
    patches = bytearray()
    if repair:
        last = [-1] * 3
        for i, (v, p, _, o, b) in enumerate(f):
            if v >= 3 and last[o] != p:
                patches.extend(struct.pack("<HB", i, int(p)))
            if o >= 0:
                last[o] = int(p if v == 2 else b)
    order = priority(data, task)
    count = len(order)
    while count > 0 and binary_width(count) > cap - 32 - len(body) - len(patches):
        count -= 1
    value = 0
    for i in order[:count]:
        value = value * 6 + int(f[i, 2])
    digits = value.to_bytes(binary_width(count), "little")
    header = HEADER.pack(
        MAGIC,
        1,
        task,
        METHODS.index(method),
        int(repair),
        len(f),
        len(body),
        count,
        len(digits),
        len(patches),
        0,
    )[:-4]
    blob = body + digits + patches
    wire = header + struct.pack("<I", zlib.crc32(blob, zlib.crc32(header))) + blob
    if len(wire) > cap:
        raise ValueError("Coarse events alone exceed the budget")
    return wire.ljust(cap, b"\0"), dict(
        header=32,
        events=len(body),
        location_bytes=len(digits),
        locations=count,
        omitted=len(order) - count,
        pad=cap - len(wire),
        patch_bytes=len(patches),
    )


def read(wire, prior):
    if len(wire) < 32:
        raise ValueError("Short record")
    magic, v, task, m, flag, n, size, count, r, pad, check = HEADER.unpack_from(wire)
    blob = wire[32 : 32 + size + r + pad]
    if (
        magic != MAGIC
        or v != 1
        or task != int(prior["task"])
        or m >= len(METHODS)
        or flag > 1
        or pad % 3
        or (pad and not flag)
        or not 1 <= n <= 65535
        or count > n
        or r != binary_width(count)
        or len(blob) != size + r + pad
        or any(wire[32 + size + r + pad :])
        or check != zlib.crc32(blob, zlib.crc32(wire[:28]))
    ):
        raise ValueError("Invalid memory record")
    cells = prior["cells"]
    sites = cells[decompress(blob[:size], n, cells, prior["coef"])].astype(int)
    order = priority(sites, task)
    if len(order) < count:
        raise ValueError("Invalid room count")
    value = int.from_bytes(blob[size : size + r], "little")
    for i in reversed(order[:count]):
        value, sites[i, 2] = divmod(value, 6)
    if value:
        raise ValueError("Invalid location code")
    last = -1
    for i, person in struct.iter_unpack("<HB", blob[size + r :]):
        if not last < i < n or sites[i, 0] < 3 or person not in prior["people"]:
            raise ValueError("Invalid event correction")
        sites[i, 1] = person
        last = i
    return sites, METHODS[m]


def predecessor(sites):
    # Last six events per object. Routing is computed from the paid coarse stream.
    cache = [[] for _ in range(3)]
    before = np.full((len(sites), 6), -1, int)
    distance = np.zeros(len(sites), int)
    for i, (v, p, _r, o, _b) in enumerate(sites):
        if o < 0:
            continue
        if v >= 3 and p < 0:
            history = cache[o][-6:][::-1]
            if not history or sites[history[0], 0] == 3:
                raise ValueError("Missing prior ownership")
            before[i, : len(history)] = history
            distance[i] = distance[history[0]] + 1
        cache[o].append(i)
    return before, distance


def ownership(sites, method, reference=False, diagnostic=False):
    pred, dist = predecessor(sites)
    J = np.flatnonzero(dist)
    get = np.flatnonzero((sites[:, 0] >= 2) & (sites[:, 1] >= 0))
    h = np.zeros((len(sites), 7))
    h[get, sites[get, 1]] = 1
    if not len(J):
        return (h[J], dist) if diagnostic else h[J]
    if method == "scan":
        # Parallel prefix by transfer depth.
        for j in range(1, dist.max() + 1):
            idx = np.flatnonzero(dist == j)
            src = pred[idx, 0]
            h[idx] = h[src]
            for a in range(1, 4):
                sel = idx[sites[src, 4] == a]
                h[np.ix_(sel, PEERS)] = h[np.ix_(sel, np.roll(PEERS, a))]
        return (h[J], dist) if diagnostic else h[J]
    h[J] = 1 / 7
    depth = int(dist.max())
    horizon = 4 * (depth + 1)
    gap = np.log(32 * (depth + 1)) + 1
    links = pred[J]
    positions = -gap * np.arange(6)
    shifts = [(np.flatnonzero(sites[:, 4] == a), np.roll(PEERS, a)) for a in range(1, 4)]

    def rhs(state):
        values = h.copy()
        values[J] = state
        keys = values[links]
        for group, permutation in shifts:
            if len(group):
                values[np.ix_(group, PEERS)] = values[np.ix_(group, permutation)]
        values[sites[:, 0] == 3] = 0
        logits = positions + 0.5 * np.sum(np.roll(state, 1, axis=1)[:, None] * keys, axis=2)
        logits[links < 0] = -np.inf
        weights = np.exp(logits)
        weights /= weights.sum(axis=1, keepdims=True)
        return np.einsum("ij,ijk->ik", weights, values[links]) - state

    u = h[J].copy()
    if method == "one":
        u += rhs(u)
    elif method == "ode":
        if reference:
            from scipy.integrate import solve_ivp

            sol = solve_ivp(
                lambda t, x: rhs(x.reshape(-1, 7)).ravel(),
                (0, horizon),
                u.ravel(),
                t_eval=[horizon],
                rtol=2e-9,
                atol=1e-10,
                method="DOP853",
            )
            if not sol.success:
                raise ArithmeticError("Reference failed")
            u = sol.y[:, 0].reshape(-1, 7)
        else:
            dt = 0.5
            for _ in range(2 * horizon):
                a = rhs(u)
                b = rhs(u + dt * 0.5 * a)
                c = rhs(u + dt * 0.5 * b)
                d = rhs(u + dt * c)
                u += (dt / 6) * (a + 2 * b + 2 * c + d)
    elif method != "off":
        raise ValueError("Bad method")
    return (u, dist) if diagnostic else u


def solve(wire, prior, reference=False):
    sites, method = read(wire, prior)
    return reconstruct(sites, method, prior, reference)


def reconstruct(sites, method, prior, reference=False):
    hidden = np.flatnonzero((sites[:, 0] >= 3) & (sites[:, 1] < 0))
    # Maximum likelihood subject in the training support of the task.
    actors = prior["people"]
    if len(hidden):
        u = ownership(sites, method, reference)
        sites[hidden, 1] = actors[u[:, actors].argmax(1)]
    give = np.flatnonzero(sites[:, 0] == 4)
    if len(give):
        loc = np.full(7, -1, int)
        loc[PEERS] = np.arange(4)
        sites[give, 4] = PEERS[(loc[sites[give, 1]] + sites[give, 4]) % 4]
    keys = {tuple(c): i for i, c in enumerate(prior["facts"])}
    return prior["centers"][[keys[tuple(c)] for c in sites]].astype(float)
