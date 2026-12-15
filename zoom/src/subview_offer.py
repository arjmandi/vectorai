"""Map the offered words to their precomputed observations. Never import reference files."""

from dataclasses import dataclass

import numpy as np

from .edit_features import OBSERVED
from .overview import BUDGETS

WIDTH = 8


@dataclass
class Offers:
    count: np.ndarray
    whole: np.ndarray
    atom: np.ndarray
    pairs: np.ndarray
    size: np.ndarray

    def arrays(self):
        return vars(self)


def joins(concept, doc, unit, shape):
    """Repeated content connects consecutive occurrences of the same upstream concept."""
    index = np.lexsort((np.arange(len(doc)), concept, doc))
    a, b = index[:-1], index[1:]
    same = (doc[a] == doc[b]) & (concept[a] == concept[b])
    a, b = a[same], b[same]
    out = np.zeros((*shape, shape[1]), np.uint8)
    np.add.at(out, (doc[a], unit[a], unit[b]), 1)
    first = np.ones(len(doc), bool)
    last = first.copy()
    first[b] = False
    last[a] = False
    return out, first, last


def group_reader(pos, obs, sentences, level):
    """Source measurements at a fixed level. The same vector can appear in many offers."""
    word = obs.word.astype("f")
    loc = obs.sentence[sentences].astype("f")
    pred = np.stack([obs.predictions[k] for k in OBSERVED], axis=1).astype("f")
    focus = pred[:, :, level]
    order = focus[:, :, 0].mean(1)
    x = np.column_stack(
        [
            word[
                :,
                [
                    0,
                    1,
                    2,
                    3,
                    4,
                    5,
                    7,
                    8,
                    9,
                    10,
                    13,
                    14,
                    19,
                    20,
                    21,
                    22,
                    23,
                    24,
                    25,
                    26,
                    27,
                    28,
                    29,
                    30,
                    31,
                    32,
                    33,
                    -9,
                    -8,
                    -7,
                    -6,
                    -5,
                    -4,
                    -1,
                ],
            ],
            word[:, 34:-9],
            loc[:, :16],
            loc[:, -6:],
            focus.reshape(len(pos), -1),
            focus.std(axis=1),
            pred.mean(1).reshape(len(pos), -1),
            order**2,
            order**3,
            order * word[:, 19],
            order * word[:, 20],
            order * word[:, 24],
            order * loc[:, 7 + level],
        ]
    ).astype("f")
    return x, order


def proposals(doc, obs, row, level):
    """Only address, length, scoring tokens and frozen upstream observations are used."""
    if row.identifier != doc.identifier:
        raise ValueError("Check paper identity")
    cap = BUDGETS[level]
    offers = row.views[level]
    n = len(offers)
    w = cap // WIDTH
    wordcount = np.array(list(map(len, offers)))
    if np.any(wordcount > cap) or not n:
        raise ValueError("Width or number of offers outside bounds")
    length = (wordcount + WIDTH - 1) // WIDTH
    # Keep one empty row to make downstream padding well defined.
    col = max(int(length.max()), 1)
    ix = np.repeat(np.arange(n), wordcount)
    starts = np.cumsum(wordcount) - wordcount
    addr = np.array([i for v in offers for i in v], int)
    flat = np.full(len(doc.group.valid), -1)
    flat[doc.group.positions] = np.arange(len(doc.group.positions))
    source = flat[addr]
    if (source < 0).any() or (np.diff(addr)[np.diff(ix) == 0] <= 0).any():
        raise ValueError("Invalid source addresses")
    position = np.arange(len(addr)) - starts[ix]
    unit = position // WIDTH
    at = position % WIDTH
    final = (position + 1) == wordcount[ix]
    heads = at == 0
    tails = (at == WIDTH - 1) | final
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
    if not np.isfinite(whole).all() or np.any(length > w):
        raise ArithmeticError("Invalid full offer")
    return Offers(length.astype("i"), whole.astype("f"), pieces, pair, size)
