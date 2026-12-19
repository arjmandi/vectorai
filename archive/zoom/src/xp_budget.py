"""Positive-only whole-sentence decisions shared by the external pruner and controls."""

from itertools import product

import numpy as np

from .guten import WIDTHS
from .scope_pair import check

SIGNALS = ("prob", "share10", "share30", "native10", "native30")
AMOUNT = ("unit", "length")
SCALE = ("flat", "prior", "model")
QUANTUM = 1 << 24
STRATEGIES = ("nested", "independent")
NATIVE = ("native10", "native30")


def variants(book):
    multipliers = SCALE if book else SCALE[:1]
    return tuple("_".join((x, a, w)) for x, a, w in product(SIGNALS, AMOUNT, multipliers)) + (
        "count",
        "size",
    )


def labels(book):
    return tuple(f"{arm}__{policy}" for arm in STRATEGIES for policy in variants(book))


def gains(mass, lengths, rank, first, book):
    """mass has shape passage x possible sentence x signal, normalized by source characters."""
    m, n = mass.shape[:2]
    check(mass.shape == (m, n, len(SIGNALS)) and m == (5 if book else 1))
    check(lengths.shape == first.shape == (n,) and rank.shape == (m,))
    check(np.isfinite(rank).all() and (mass >= 0).all() and (mass.sum(axis=0) <= 1 + 1.0e-7).all())
    check((lengths > 0).all() and ((0 <= first) & (first < m)).all())
    priority = 1.0 / np.arange(1, m + 1, dtype=float)
    rerank = np.exp(rank.astype(float) - np.max(rank))
    multipliers = np.stack((np.ones(m), priority, rerank / rerank.sum()))[: 3 if book else 1]
    values = np.einsum("md,dns->smn", multipliers, mass)
    out = np.stack((values, values * lengths), axis=1).reshape(-1, n)
    c = priority[first]
    out = np.vstack((out, c, c * lengths))
    check(out.shape == (len(variants(book)), n))
    return np.where(out > 0, np.maximum(1, np.rint(out * QUANTUM)), 0).astype(np.int64)


def optimize(lengths, score, required, limit):
    """Suffix DP. A tie is won by the earlier selectable sentence, regardless of unused space."""
    rows, n = score.shape
    check(
        n > 0
        and score.dtype == np.int64
        and score.shape == required.shape
        and required.dtype == bool
    )
    check(lengths.shape == (n,) and lengths.dtype.kind in "iu" and (lengths > 0).all())
    check((score >= 0).all() and (score[required] > 0).all() and 0 <= limit <= WIDTHS[-1])
    check(int(score.max()) * n < 2**63)
    room = limit - (required @ lengths).astype(int)
    check((room >= 0).all())
    where = np.arange(rows)
    width = room.max() + 1
    best = np.zeros((rows, width), np.int64)
    pick = np.zeros((n, rows, width), bool)
    for i in range(n - 1, -1, -1):
        z = int(lengths[i])
        if z >= width:
            continue
        take = score[:, i, None] + best[:, :-z]
        win = (take >= best[:, z:]) & (score[:, i, None] > 0) & (~required[:, i, None])
        pick[i, :, z:] = win
        np.copyto(best[:, z:], take, where=win)
    target = best[where, room].copy()
    selected = required.copy()
    for i in range(n):
        include = pick[i, where, room]
        selected[:, i] |= include
        room[include] -= int(lengths[i])
    check((room >= 0).all() and (selected @ lengths <= limit).all())
    check(
        (selected >= required).all()
        and np.array_equal(target, (score * (selected & ~required)).sum(1))
    )
    return selected


def select(lengths, score):
    blank = np.zeros_like(score, bool)
    short = optimize(lengths, score, blank, WIDTHS[0])
    mid = optimize(lengths, score, short, WIDTHS[1])
    long = optimize(lengths, score, mid, WIDTHS[2])
    together = np.stack((short, mid, long), axis=1)
    free = np.stack((short, *(optimize(lengths, score, blank, b) for b in WIDTHS[1:])), axis=1)
    check(not (together[:, :-1] & ~together[:, 1:]).any())
    check(np.all((together * score[:, None]).sum(2) <= (free * score[:, None]).sum(2)))
    return np.vstack((together, free))


def recheck(lengths, score, answer):
    """Independent forward update with the earlier reader's arbitrary-precision tie key."""
    from .bluebell import choose

    check(answer.shape == (2 * len(score), 3, len(lengths)))
    for i, v in enumerate(score):
        live = np.flatnonzero(v > 0)
        costs = lengths[live].tolist()
        gains0 = v[live].tolist()
        for r in range(2):
            prior = ()
            for j, b in enumerate(WIDTHS):
                got = choose(costs, gains0, prior if r == 0 else (), b)
                check(
                    np.array_equal(live[list(got)], np.flatnonzero(answer[r * len(score) + i, j]))
                )
                prior = got
    return True


def development(counts, book):
    """A fixed setting per task and nesting rule. No access to test counts."""
    n = len(variants(book))
    check(counts.shape == (2 * n, 3) and counts.dtype.kind in "iu" and counts.min() >= 0)
    return tuple(
        max(
            range(base, base + n - 2),
            key=lambda j: (int(counts[j].sum()), int(counts[j].min()), -j),
        )
        for base in (0, n)
    )
