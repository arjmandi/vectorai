"""Combine critique context, local transport and exact lexical locations."""

import numpy as np
from scipy.signal import lfilter


def normal(u):
    v = np.asarray(u, dtype="f")
    if v.ndim != 2 or not np.isfinite(v).all():
        raise ValueError("One finite row per request")
    return (v - v.mean(1, keepdims=True)) / np.maximum(v.std(1, keepdims=True), 1.0e-6)


def follow(x, beta):
    if not 0 <= beta < 1:
        raise ValueError("Invalid transport")
    return lfilter([np.float32(1.0 - beta)], [1.0, -beta], x, axis=1).astype("f")


def directions(left, right, beta=0.56):
    """One exact first-order relaxation per uniformly spaced window step."""
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("Both sides must have equal shape")
    return 0.5 * (follow(left, beta) + follow(right[:, ::-1], beta)[:, ::-1])


def profiles(scores):
    """Five queries on each novel, rows index the requested gap."""
    a, b, l, r, plain = map(normal, scores.transpose(1, 0, 2))
    yield "full", a
    yield "near", b
    yield "left", l
    yield "right", r
    yield "plain", plain
    both = (a + b + plain) / 3.0
    yield "both", both
    direct = 0.5 * both + 0.25 * (l + r)
    yield "direct", direct
    yield "reversed", 0.5 * (both + directions(r, l))
    yield "transport", 0.5 * (both + directions(l, r))
    yield "broad", 0.5 * (both + directions(l, r, 0.83))


def diverse(centers, scores, k, radius):
    """Select high-scoring locations with no repeated neighborhoods, stable by input order."""
    y = np.asarray(scores)
    ids = np.broadcast_to(centers, y.shape)
    if y.ndim != 2 or k < 1 or radius < 0 or y.shape[1] < k or not np.isfinite(y).all():
        raise ValueError("Invalid depth or evidence scores")
    out = np.zeros((len(y), k), dtype=np.int32)
    # A lattice location has at most 2r lower-ranked neighbors when centers are unique.
    for i, (x, v) in enumerate(zip(ids, y, strict=True)):
        m = min(len(x), k * (2 * radius + 1))
        while True:
            if m == len(x):
                top = np.arange(m)
            else:
                cutoff = np.partition(v, -m)[-m]
                top = np.flatnonzero(v >= cutoff)
            order = top[np.argsort(-v[top], kind="stable")]
            omit = set()
            t = 0
            for j in order:
                loc = int(x[j])
                if loc in omit:
                    continue
                out[i, t] = loc
                t += 1
                if t == k:
                    break
                omit.update(range(loc - radius, loc + radius + 1))
            if t == k:
                break
            if m == len(x):
                raise ValueError("Insufficient distinct locations")
            m = min(len(x), m * 2)
    return out


def interpolate(pos, x):
    """Lift window coordinates to all legal centered five-sentence anchors."""
    if (
        pos.ndim != 1
        or x.ndim != 2
        or x.shape[1] != len(pos)
        or len(pos) < 1
        or (np.diff(pos) <= 0).any()
    ):
        raise ValueError("Invalid window coordinates")
    full = np.arange(pos[0], pos[-1] + 1)
    return full, np.stack([np.interp(full, pos, v) for v in x]).astype("f")


def deposit(ids, values, n):
    """Broad lexical prior only near a candidate, independent of title length."""
    weight = normal(values)
    strength = np.maximum(0.0, weight - 0.75)
    acc = np.zeros((len(ids), n - 4), "f")
    for offset, scale in zip([0, -1, 1, -2, 2], [1.0, 0.85, 0.85, 0.55, 0.55], strict=True):
        np.maximum.at(
            acc,
            (np.arange(len(ids))[:, None], np.clip(ids + offset - 2, 0, n - 5)),
            strength * scale,
        )
    return acc


def interleave(a, b, k, radius=2):
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError("Mismatched retrieved lists")
    x = np.stack((a, b), 2).reshape(len(a), -1)
    return diverse(x, np.broadcast_to(-np.arange(x.shape[1]), x.shape), k, radius)
