"""Replay each action from query projections only. Keep the two page records separate."""

import numpy as np

from .grid_limit import COARSE, KINDS, PROBE, enclosed
from .grid_limit_question import pooled, response
from .response_audit import BINS, CAP, check, validate


def modes(small=False):
    sizes = PROBE + (-1,) if small else COARSE + PROBE + (-1,)
    return [("direct", 0)] + [(s, k) for s in KINDS for k in sizes]


def logits(q, k, b):
    # Preserve the order and constants of the original compact procedure.
    row = (q @ k.T) * (1 / np.sqrt(32.0)) + b
    return row.max(axis=1, keepdims=True) - row


def each(ask, mem):
    validate(mem)
    q = ask["q"]
    ptr = ask["ptr"]
    check(ptr[0] == 0 and ptr[-1] == len(q) and (np.diff(ptr) > 0).all() and q.shape[1] == 384)
    for h, m in enumerate(mem):
        sl = slice(h * 32, h * 32 + 32)
        start = np.ascontiguousarray(q[:, sl], dtype="d")
        k, b, v = [u.astype("d") for u in (m.k, m.b, m.v)]
        yield sl, start, k, b, v


def bands(ask, mem, tables):
    ptr = ask["ptr"]
    a = {s: [[], []] for s in KINDS}
    for _, q, k, b, v in each(ask, mem):
        # Use the same tiling for fixed logit generation for every computation.
        gaps = np.concatenate([logits(q[i : i + 256], k, b) for i in range(0, len(q), 256)])
        for s in KINDS:
            table = (tables[s + "_lower"], tables[s + "_upper"])
            part = pooled(response(gaps, v, table), ptr)
            for i, z in enumerate(part):
                a[s][i].append(z)
    return {s: tuple(np.hstack(x) for x in z) for s, z in a.items()}


def replies(ask, mem, tables, request):
    ptr = ask["ptr"]
    n = len(ptr) - 1
    result = {label: np.empty((n, 384), dtype="d") for label in request}
    for sl, q, k, b, v in each(ask, mem):
        parts = {name: np.empty((len(q), 32), dtype="d") for name in request}
        for i in range(0, len(q), 256):
            where = slice(i, i + 256)
            gap = logits(q[where], k, b)
            loc = np.minimum(gap, CAP) * ((BINS - 1) / CAP)
            ix = np.minimum(loc.astype(np.int32), BINS - 2)
            dx = loc - ix
            for label, y in parts.items():
                s, r = label
                if s == "direct":
                    z = np.exp(-gap)
                else:
                    t = tables[s][r]
                    z = t[ix] * (1 - dx) + t[ix + 1] * dx
                z /= z.sum(axis=1, keepdims=True)
                y[where] = z @ v
        for label, y in parts.items():
            result[label][:, sl] = np.add.reduceat(y, ptr[:-1], axis=0) / np.diff(ptr)[:, None]
        del parts
    return result


def predictions(ask, mem, mass, bound, block=16, pilot=False):
    check(0 < block <= 64 and set(mass) == set(KINDS) and set(bound) == set(KINDS))
    todo = modes(pilot)
    for i in range(0, len(todo), block):
        part = replies(ask, mem, mass, todo[i : i + block])
        for (k, r), y in part.items():
            if k in KINDS and (r in PROBE or r == -1):
                enclosed(bound[k], y)
            yield k, r, y
