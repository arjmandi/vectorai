"""Post-fit rounding under the same factor packet, with the frozen attribute hyperplanes."""

import struct
import zlib

import numpy as np
from factor_lab import fc, law

from machine import attributes
from record import pack


def directions(z, labels, head):
    """Signed Euclidean distances to competing decisions, with row and normal."""
    pieces = []
    start = 0
    for j, width in enumerate(attributes.WIDTHS):
        row = np.flatnonzero(labels[:, j] >= 0)
        if len(row):
            a = labels[row, j]
            b = np.broadcast_to(np.arange(width), (len(row), width))
            i, competing = np.where(b != a[:, None])
            v = head[:, start + a[i]].T - head[:, start + competing].T
            v = v / np.linalg.norm(v[:, :-1], axis=1, keepdims=True).clip(min=1e-12)
            r = row[i]
            margin = (v[:, :-1] * z[r]).sum(1) + v[:, -1]
            pieces.append((r, margin, v[:, :-1]))
        start += width
    return tuple(np.concatenate(x) for x in zip(*pieces, strict=True))


def bounds(wire):
    _, _, _, bits, _, _, rank, _, meta, length, _ = fc.HEADER.unpack_from(wire)
    scale = np.frombuffer(wire, dtype="<f2", offset=32 + meta + rank * 2, count=rank).astype(float)
    return scale, bits, (1 << (bits - 1)) - 1, meta + rank * 4, 32 + length


def encode(wire, code):
    _, bits, limit, offset, end = bounds(wire)
    if np.max(np.abs(code)) > limit:
        raise ValueError("outside signed alphabet")
    body = wire[32 : 32 + offset] + pack(code + limit, bits)
    assert len(body) == end - 32
    return (
        wire[:28] + struct.pack("<I", zlib.crc32(body, zlib.crc32(wire[:28]))) + body + wire[end:]
    )


def propose(q, scaled_basis, z, target, labels, head, limit):
    """Greedy integer moves, with the linear part exact and remaining field frozen."""
    row, margin, normals = directions(z, labels, head)
    if margin.min() >= 0:
        return q
    low = margin < 0.7
    row, margin, normals = row[low], margin[low], normals[low]
    # The full deployed decoder is re-evaluated before any proposal is accepted.
    action = (scaled_basis[row, :, None] * normals[:, None, :]).reshape(len(row), -1)
    orig = q.copy()
    residual = z - target
    for _ in range(24):
        if margin.min() >= 0.004:
            break
        proposal = margin[:, None, None] + action[:, :, None] * np.array([-1.0, 1.0])
        hinge = np.minimum(proposal - 0.004, 0)
        energy = np.sum(hinge * hinge, axis=0)
        cur = np.sum(np.minimum(margin - 0.004, 0) ** 2)
        delta = (2 * scaled_basis.T @ residual).ravel()
        norm = np.repeat((scaled_basis**2).sum(0), law.D)
        penalty = norm[:, None] + delta[:, None] * np.array([-1.0, 1.0])
        valid = np.abs(q.ravel()[:, None] + np.array([-1, 1])) <= limit
        criterion = np.where(valid & (energy < cur - 1e-15), energy + 1e-6 * penalty, np.inf)
        k, d = np.unravel_index(criterion.argmin(), criterion.shape)
        if not np.isfinite(criterion[k, d]):
            break
        movement = 2 * d - 1
        a, b = divmod(k, law.D)
        q[a, b] += movement
        residual[:, b] += movement * scaled_basis[:, a]
        margin = proposal[:, k, d]
    assert np.abs(q - orig).sum() <= 24
    return q


def repair(y, head, wire):
    g, ids, coef, family = fc.read(wire)
    labels = attributes.infer(y, head)[0]
    scale, _bits, limit, _off, _end = bounds(wire)
    q = np.rint(coef / scale[:, None]).astype(int)
    original = q.copy()
    assert encode(wire, q) == wire
    best = wire
    history = []
    best_wrong = len(y) + 1
    for t in range(5):
        z = law.endpoint(g.expand(ids, scale[:, None] * q), family)
        bad = np.flatnonzero((attributes.infer(z, head)[0] != labels).any(1))
        changes = int(np.count_nonzero(q != original))
        history.append(dict(wrong=len(bad), moves=changes, sse=float(np.sum((z - y) ** 2))))
        if len(bad) < best_wrong:
            best_wrong = len(bad)
            best = encode(wire, q)
        if not len(bad) or t == 4:
            break
        before = q.copy()
        for j in np.unique(bad % law.M):
            use = np.flatnonzero(ids % law.M == j)
            basis = g.matrix[:, ids[use] // law.M] * scale[None, use] * law.A
            sl = slice(int(j), None, law.M)
            q[use] = propose(q[use], basis, z[sl], y[sl], labels[sl], head, limit)
        if np.array_equal(q, before):
            break
    assert len(wire) == len(best)
    return best, history
