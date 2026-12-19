"""Lossless article totals for the additional constant-depth competitors."""

import numpy as np

from .accord import FIXED
from .beacon import locate, require
from .menu_bound import SCALE
from .yardstick import BASE, pack
from .yardstick_grade import totals

DEPTH = np.asarray([t[-1] for t in FIXED.values()])


def encode(book, y, items):
    """Include the original free and full reference so article alignment is testable."""
    code = [2 * locate(y), 2 * book.winner + 1]
    code.extend(items[key].code for key in FIXED)
    values = np.column_stack(code).astype(np.uint8)
    require(
        values.shape == (book.n, 450) and (values[:, 1:] % 2).all() and (values < 16).all(),
        "Expected two shared controls and 448 paid decisions",
    )
    # pack processes 45 responses in each small working block without reordering columns.
    shaped = values.reshape(book.n, 10, 5, 9).transpose(1, 0, 2, 3)
    counts, t = pack(book, shaped)
    validate(counts, t)
    return counts, t


def validate(counts, t):
    require(
        counts.shape == (len(t), 4)
        and len(t) > 0
        and counts.dtype == t.dtype == np.int64
        and t.shape[1:] == (2 + len(FIXED), 7)
        and counts.min() >= 0
        and 0 < counts[:, 0].sum() <= 30000
        and counts.max() <= 10570
        and (counts[:, 0] > 0).all()
        and (counts[:, 0] == counts[:, 1]).all()
        and (counts[:, 2:] <= counts[:, :1]).all()
        and t.min() >= 0
        and (t[..., 2] <= counts[:, 1, None]).all(),
        "Incompatible article dimensions",
    )
    for k, j in ((0, 0), (2, 3), (3, 5)):
        bound = counts[:, k, None] * BASE
        a, b = t[..., j], t[..., j + 1]
        require((a <= bound).all() and (b <= bound).all(), "Invalid grade word")
        v = a + b // BASE
        require(((v < bound) | ((v == bound) & (b % BASE == 0))).all(), "Excess quality")
    # At one read the terminal scores cannot change the paid winner.
    blocks = t[:, 2:].reshape(len(t), 8, 7, 8, 7)
    require(np.all(blocks[:, :, :, 0] == blocks[:, :, :1, 0]), "Distinct one-read replies")
    # With no rank bonus and all eight purchased, ordering is irrelevant.
    ids = [
        2 + i
        for i, (_, _, name, depth) in enumerate(FIXED.values())
        if name == "no_rank" and depth == 8
    ]
    require(np.all(t[:, ids] == t[:, ids[:1]]), "Unweighted full reply depends on order")


def columns(counts, t):
    validate(counts, t)
    n = int(counts[:, 0].sum())
    material = t.sum(0)
    ref = totals(material[1])
    return [
        [int(k) * n * SCALE, *[x - y for x, y in zip(ref, totals(r), strict=True)]]
        for k, r in zip(DEPTH, material[2:], strict=True)
    ]
