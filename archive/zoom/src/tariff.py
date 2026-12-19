"""Integer audit for adaptive and precommitted price envelopes."""

from fractions import Fraction

import numpy as np

from .carry import BIT, COMPAT, POWERS, STATES, incidence
from .native import extension

Q = 65536
GRID = (0, 1, 4, 8, 16, 32, 64, 128, 256)
TYPES = ("adaptive", "fixed")
REACH = np.array([4, 2, 1], np.int64)
EXIT = np.array([2, 1, 1], np.int64)
CAP = np.array([9, 18, 36])
COSTS = ("reviews", "extra", "required")


def integer(prior):
    if (
        prior.ndim != 2
        or prior.shape[1] != 8
        or not np.isfinite(prior).all()
        or np.any(prior < 0)
        or not np.allclose(prior.sum(1), 1.0, rtol=0, atol=1e-10)
    ):
        raise ValueError("Check prior")
    raw = prior.astype(float) * (Q - 8)
    base = np.floor(raw).astype("i") + 1
    extra = Q - base.sum(1)
    if np.any((extra < 0) | (extra > 8)):
        raise ValueError("Rounding changed total")
    perm = np.argsort(np.floor(raw) - raw, axis=1, kind="stable")
    base[np.arange(len(raw))[:, None], perm] += np.arange(8)[None, :] < extra[:, None]
    if not np.all(base.sum(1) == Q) or np.any(base <= 0):
        raise ArithmeticError("Invalid masses")
    return base


def plan(given, p, cost, words):
    inputs = given, p, cost, words
    if any(v.dtype.kind not in "ui" or np.any(v < 0) or np.any(v > 1_000_000) for v in inputs):
        raise ValueError("Invalid discrete input")
    return extension("tariff").plan(*(np.ascontiguousarray(v, "i") for v in inputs))


def decode(r):
    if r.dtype != np.uint8 or r.ndim != 3 or r.shape[1:] != (8, 3) or np.any(r >= 64):
        raise ValueError("Invalid tape")
    return (r[:, :, :, None] >> np.array([0, 2, 4], "u1")) & 3


def price(given, cost, words, routes):
    """Check all transcripts and charge observed review tokens and words in quarter units."""
    n = len(given)
    if (
        routes.shape != (n, 8, 3, 3)
        or routes.dtype != np.uint8
        or np.any(routes > 3)
        or cost.shape != (n, 3)
        or words.shape != (n, 512)
        or np.any(words < 1)
        or np.any(cost < 1)
    ):
        raise ValueError("Invalid route shape")
    known = np.zeros((n, 8), "u1")
    bill = np.zeros((n, 8, 3), np.int64)
    costs = np.pad(cost.astype(np.int64), ((0, 0), (1, 0)))
    view = np.zeros((n, 8, 512), bool)
    for t, bank in enumerate(incidence(given)):
        stop = np.zeros((n, 8), bool)
        for k in range(3):
            action = routes[:, :, t, k]
            bits = BIT[action]
            compatible = COMPAT[STATES, known]
            diff = action[:, :, None] != action[:, None, :]
            if (
                np.any(diff & ((compatible[:, :, None] & POWERS) != 0))
                or np.any((bits & known) != 0)
                or np.any(stop & (bits > 0))
            ):
                raise ArithmeticError("Disallowed test, restart or hidden reply")
            known |= bits
            stop |= bits == 0
            bill[:, :, 0] += REACH[t] * costs[np.arange(n)[:, None], action]
        visible = (bank[:, None, :] & COMPAT[STATES, known][:, :, None]) != 0
        base = (bank[:, None, :] & POWERS[None, :, None]) != 0
        view |= visible
        if np.any(view.sum(2) > CAP[t]) or np.any(base & ~view):
            raise ArithmeticError("Unsafe display")
        w = np.broadcast_to(words[:, None, :], view.shape)
        full = np.sum(w, axis=2, where=base, dtype=np.int64)
        expanded = np.sum(w, axis=2, where=view, dtype=np.int64)
        bill[:, :, 1] += EXIT[t] * (expanded - full)
        bill[:, :, 2] += EXIT[t] * full
    return bill


def steps(lines):
    last = Fraction(0)
    for j in range(1, len(lines)):
        a, b = map(int, lines[j - 1])
        c, d = map(int, lines[j])
        if c <= a or d >= b:
            raise ArithmeticError("A retained line is dominated")
        cross = Fraction(c - a, b - d)
        if cross <= last:
            raise ArithmeticError("Crossings out of order")
        yield cross
        last = cross


def cuts(trace):
    i = 0
    for j, s in enumerate(trace[:, :2]):
        for kind, n in zip(TYPES, s, strict=True):
            if n < 1:
                raise ValueError("Empty frontier")
            yield j, kind, slice(i, i + int(n))
            i += int(n)


def audit(given, p, cost, words, trace, line, tape):
    n = len(given)
    if (
        trace.shape != (n, 5)
        or trace.dtype.kind != "i"
        or np.any(trace < 1)
        or trace[:, 2].max() > 495
        or int(trace[:, :2].sum()) != len(line)
        or line.shape != (len(tape), 2)
        or line.dtype != np.int64
        or np.any(line < 0)
    ):
        raise ValueError("Invalid frontier")
    index = np.repeat(np.arange(n), trace[:, :2].sum(1))
    mode = np.repeat(np.tile([False, True], n), trace[:, :2].ravel())
    if np.any(tape[mode] != tape[mode, :1, :]):
        raise ArithmeticError("Fixed schedule changes with answers")
    rows = []
    for j in range(0, len(index), 256):
        pos = index[j : j + 256]
        rows.append(price(given[pos], cost[pos], words[pos], decode(tape[j : j + 256])))
    values = np.concatenate(rows)
    raw = np.einsum("ni,nij->nj", p[index].astype(np.int64), values[:, :, :2])
    if not np.array_equal(raw, line):
        raise ArithmeticError("Word or token accounting mismatch")
    for _, _, scope in cuts(trace):
        list(steps(line[scope]))
    return values


def winning(lines, ticks):
    """Prices in thirty-seconds. Choose the smaller displayed word bill on exact ties."""
    if ticks not in GRID:
        raise ValueError("Outside displayed grid")
    values = lines[:, 0] * 32 + lines[:, 1] * ticks
    return len(values) - 1 - int(np.argmin(values[::-1]))
