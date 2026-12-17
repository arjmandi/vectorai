"""Per-article outcomes, exact fixed comparisons and changes when the queue is resampled."""

import numpy as np

from .beacon import locate, require
from .capacity import CONTROL, EXTRA, ROUTES, STUDIES, TRIALS, VOTES
from .menu_bound import SCALE
from .native import extension
from .yardstick import BASE, split
from .yardstick_grade import totals

DEPTH = np.array([v[-1] for v in CONTROL.values()])


def validate(counts, table):
    require(
        counts.shape == (len(table), 4)
        and len(table) > 0
        and counts.dtype == table.dtype == np.int64
        and table.shape[1:] == (len(CONTROL) + 2, 7)
        and 0 <= counts.min() <= counts.max() <= 10570
        and (counts[:, 0] > 0).all()
        and (counts[:, 0] == counts[:, 1]).all()
        and (counts[:, 2:] <= counts[:, :1]).all()
        and 0 < counts[:, 0].sum() <= 30000
        and table.min() >= 0
        and (table[:, :, 2] <= counts[:, 1, None]).all(),
        "Invalid fixed results",
    )
    for k, j in ((0, 0), (2, 3), (3, 5)):
        upper = counts[:, k, None] * BASE
        a, b = table[..., j], table[..., j + 1]
        require((a <= upper).all() and (b <= upper).all(), "Invalid word")
        v = a + b // BASE
        require(((v < upper) | ((v == upper) & (b % BASE == 0))).all(), "Excess reward")
    q = table[:, 2:].reshape(len(counts), 8, len(EXTRA), 8, 7)
    require(
        np.all(q[:, :, :, 0] == q[:, :, :1, 0]) and np.all(q[:, :, :, 7] == q[:, :1, :, 7]),
        "Terminal rules changed first or last actions",
    )


def fixed_columns(counts, table):
    validate(counts, table)
    n = int(counts[:, 0].sum())
    scores = table.sum(0)
    ref = totals(scores[1])
    return [
        [int(d) * n * SCALE, *[a - b for a, b in zip(ref, totals(row), strict=True)]]
        for d, row in zip(DEPTH, scores[2:], strict=True)
    ]


def encode(book, y, codes):
    n = book.n
    require(
        codes.shape == (len(CONTROL), n)
        and codes.dtype == np.uint8
        and (codes < 16).all()
        and (codes % 2 == 1).all(),
        "Wrong fixed responses",
    )
    matrix = np.vstack([2 * locate(y), 2 * book.winner + 1, codes]).T
    _, idx = np.unique(book.article, return_inverse=True)
    order = np.argsort(idx, kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(idx))[:-1]]

    def add(x):
        return np.add.reduceat(x[order], start, axis=0)

    denominator = add(book.flags.astype(np.int64))
    quality = split(book.quality)
    blocks = []
    for a in range(0, len(CONTROL) + 2, 32):
        label = matrix[:, a : a + 32]
        ii = np.arange(n)[:, None]
        f = quality[ii, label]
        source = book.truth[ii, label].astype(np.int64)
        blocks.append(
            np.concatenate(
                (
                    add(f),
                    add(source)[:, :, None],
                    add(f * book.flags[:, None, None, 2]),
                    add(f * book.flags[:, None, None, 3]),
                ),
                axis=2,
            )
        )
    t = np.concatenate(blocks, axis=1)
    validate(denominator, t)
    return denominator, t


def adjust(owner, shifts, counts, weights, budget):
    """The central prefix is already graded. Add only the calls gained or lost on a new draw."""
    n = len(owner) // 8
    require(
        owner.ndim == 1
        and owner.dtype.kind in "iu"
        and owner.shape == (n * 8,)
        and counts.shape == (weights.shape[1],)
        and owner.min() >= 0
        and owner.max() < len(counts)
        and np.array_equal(np.bincount(owner, minlength=len(counts)), 8 * counts)
        and shifts.shape == (n * 8, 4)
        and weights.ndim == 2
        and np.isfinite(weights).all()
        and (weights == weights.astype(np.int32)).all()
        and weights.min() >= 0
        and weights.max() <= 1024
        and counts.sum() == n
        and n <= 100000
        and type(budget) is int
        and 0 <= budget <= 16,
        "Invalid weighted events",
    )
    w = np.ascontiguousarray(weights, dtype=np.int32)
    cut = n * budget // 16
    bought = w @ np.bincount(owner[:cut], minlength=len(counts))
    total = w @ counts
    extra = total * budget // 16 - bought
    delta = extension("capacity").shift(owner, shifts, w, extra, cut)
    require(np.all(np.abs(delta) <= np.abs(extra[:, None]) + 1e-8), "Impossible per-call change")
    return np.column_stack([extra, delta])


def attribution(book, event, scheme, weights):
    name, vote = TRIALS[scheme]
    route, budget, width = STUDIES[name]
    require(not width, "A split queue needs a new group definition")
    order = event["order"][tuple(ROUTES).index(route)]
    code = event["code"][VOTES.index(vote)]
    n = book.n
    require(
        order.shape == (8 * n,)
        and np.array_equal(np.sort(order), np.arange(8 * n))
        and code.shape == (n, 9)
        and code.dtype == np.uint8
        and code.max() < 16,
        "Incorrect event dimensions",
    )
    _, idx = np.unique(book.article, return_inverse=True)
    i = np.arange(book.n)[:, None]
    q = book.quality[i, code]
    delta = np.diff(q)
    hit = np.diff(book.truth[i, code].astype(float))
    data = np.stack(
        (delta, hit, delta * book.flags[:, 2, None], delta * book.flags[:, 3, None]), axis=2
    )
    result = adjust(idx[order // 8], data.reshape(-1, 4)[order], np.bincount(idx), weights, budget)
    require(not result[0].any(), "The reference draw must reproduce the archived allocation")
    return result
