"""Repeat the fixed observation recipe on maximal source runs. See subview_offer.py."""

import numpy as np

from .overview import BUDGETS
from .subview_offer import Offers, group_reader, joins


def proposals(doc, obs, row, level):
    """Only address, length, scoring tokens and frozen upstream observations are used."""
    if row.identifier != doc.identifier:
        raise ValueError("Check paper identity")
    cap = BUDGETS[level]
    offers = row.views[level]
    n = len(offers)
    wordcount = np.array(list(map(len, offers)))
    if np.any(wordcount > cap) or not n:
        raise ValueError("Invalid offer size")
    ix = np.repeat(np.arange(n), wordcount)
    starts = np.cumsum(wordcount) - wordcount
    addr = np.array([i for v in offers for i in v], int)
    flat = np.full(len(doc.group.valid), -1)
    flat[doc.group.positions] = np.arange(len(doc.group.positions))
    source = flat[addr]
    if (source < 0).any() or (np.diff(addr)[np.diff(ix) == 0] <= 0).any():
        raise ValueError("Invalid source addresses")
    position = np.arange(len(addr)) - starts[ix]
    final = (position + 1) == wordcount[ix]
    heads = (position == 0) | (np.diff(addr, prepend=-2) > 1) if len(addr) else np.empty(0, bool)
    tails = final | np.roll(heads, -1)
    length = np.bincount(ix[heads], minlength=n)
    col = max(1, int(length.max()))
    if col > 16:
        raise ValueError("Unexpected number of quotation runs")
    unit = heads.cumsum() - 1 - (length.cumsum() - length)[ix]
    at = position - np.repeat(position[heads], position[tails] - position[heads] + 1)
    who = ix[heads]
    which = unit[heads]
    observations, rates = group_reader(doc.group.positions, obs, obs.labels(doc.group), level)
    canonical = obs.concept[source]
    pair, first, last = joins(canonical, ix, unit, (n, col))
    a = addr
    before = np.r_[0, np.diff(a)] if len(a) else np.empty(0)
    before = np.where(position > 0, before, 0)
    after = np.roll(before, -1)
    offered = observations[source]
    mass = rates[source]
    nt = doc.z[a]
    if np.any(nt != offered[:, 1]):
        raise ArithmeticError("Inconsistent normalized length")
    forward = (after == 1) & (~final)
    f = np.column_stack(
        [
            offered,
            first,
            last,
            first & last,
            first * mass,
            last * mass,
            before > 1,
            forward,
            mass * forward,
            mass * np.roll(mass, -1) * forward,
        ]
    )
    idx = np.flatnonzero(heads)
    amount = np.add.reduceat(nt, idx)
    words = at[tails] + 1
    means = np.add.reduceat(f, idx, axis=0) / words[:, None]
    first_pos = position[heads] / cap
    level_cols = np.eye(3)[np.full(len(who), level)]
    extra = np.column_stack(
        [
            words,
            amount,
            first_pos,
            level_cols,
            (wordcount[who] - position[tails] - 1) / cap,
            words / wordcount[who],
            (a[tails] - a[heads] + 1) / len(doc.group.valid),
            np.log1p(before[heads]),
            before[heads] > 1,
            first_pos == 0,
            final[tails],
            np.minimum.reduceat(mass, idx),
            np.maximum.reduceat(mass, idx),
            mass[heads],
            mass[tails],
            offered[heads, 4],
            offered[tails, 8],
            offered[tails, 9],
            mass[heads] * mass[tails],
            np.add.reduceat(mass, idx) / np.maximum(amount, 1),
            pair[who, which, which],
        ]
    )
    atom = np.column_stack([means, extra])
    if (
        not np.isfinite(atom).all()
        or abs(atom).max(initial=0) > 65000
        or amount.max(initial=0) > 32767
    ):
        raise ArithmeticError("Nonfinite or excessive source feature")
    pieces = np.zeros((n, col, atom.shape[1]), "f2")
    pieces[who, which] = atom
    size = np.zeros((n, col), "i2")
    size[who, which] = amount
    whole = np.column_stack([row.states[level].x, np.eye(3)[np.full(n, level)]])
    if not np.isfinite(whole).all() or np.any(length > 16):
        raise ArithmeticError("Invalid full offer")
    return Offers(length.astype("i"), whole.astype("f"), pieces, pair, size)
