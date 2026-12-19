"""All fixed depths at each initial order and each terminal multiplier."""

import numpy as np

from .beacon import full_fees, locate, require
from .nearby import VIEWS
from .overtake import BONUS, PREMIUMS, strength
from .overtake_trial import BENCH
from .rank_forecast import opening
from .tilt import weights
from .trail import Access, history

PROFILES = tuple((view, u, v) for view in VIEWS for u, v in PREMIUMS)
CONFIG = tuple(
    (view, u, v, z, k) for view, u, v in PROFILES for z in range(len(BONUS)) for k in range(9)
)
EXTRA = tuple("static_" + "_".join(map(str, v)) for v in CONFIG)
NAMES = (*BENCH, *EXTRA)
DEPTH = np.array([int(key[-1]) for key in EXTRA])
BASE = 1 << 48


def generate(y, p, u, v, request):
    """The ranking is fully committed before the first purchase. Each prefix stays available."""
    n = len(p)
    require(
        p.shape == (n, 8) and np.isfinite(p).all() and (p > 0).all() and (p < 1).all(),
        "Invalid source forecast",
    )
    w = weights(opening(y), u, v)
    prior = p / np.maximum(1.0, p.sum(1, keepdims=True))
    order = np.argsort(-w * prior, axis=1, kind="stable").astype(np.uint8)
    code = np.empty((n, len(BONUS), 9), np.uint8)
    code[:, :, 0] = 2 * locate(y)[:, None]
    win = np.full((n, len(BONUS)), 8)
    high = np.full((n, len(BONUS)), -np.inf)
    fee = full_fees(y)
    i = np.arange(n)
    for k, j in enumerate(order.T, 1):
        a = request(i, j)
        require(
            a.shape == (n, 7) and np.isfinite(a).all() and np.array_equal(a[:, 6], fee[i, j]),
            "Uncharged observation",
        )
        score = y["prior"][i, j].astype(float) + 1.5 * strength(a)
        offered = score[:, None] + np.log(w[i, j, None]) * np.asarray(BONUS)
        take = (offered > high) | ((offered == high) & (j[:, None] < win))
        win = np.where(take, j[:, None], win)
        high = np.maximum(high, offered)
        code[:, :, k] = 2 * win + 1
    return order, code


def replay(y, p, u, v, raw):
    gate = Access(raw)
    rank, code = generate(y, p, u, v, gate)
    require(
        gate.round == 8
        and np.all(gate.mask == 255)
        and np.array_equal(gate.receipts, raw[:, :, 6].sum(1)),
        "Receipt mismatch",
    )
    return rank, code


def validate(y, raw, orders, codes, anchor=None, old=None, profiles=PROFILES):
    """Reconstruct every prefix by direct subset scoring, without the running recurrence."""
    n = len(raw)
    require(
        orders.shape == (len(profiles), n, 8)
        and codes.shape == (len(profiles), n, len(BONUS), 9)
        and orders.dtype == codes.dtype == np.uint8
        and np.all(np.sort(orders, axis=-1) == np.arange(8))
        and np.all(codes[:, :, :, 0] == 2 * locate(y)[None, :, None]),
        "Invalid depths",
    )
    prior = y["prior"].astype(float) + 1.5 * strength(raw)
    rank = opening(y)
    checked = 0
    for j, (view, u, v) in enumerate(profiles):
        start = np.argsort(orders[j], axis=1)
        w = weights(rank, u, v)
        for z, gamma in enumerate(BONUS):
            score = prior + gamma * np.log(w)
            for k in range(1, 9):
                guess = np.where(start < k, score, -np.inf).argmax(1)
                require(
                    np.array_equal(2 * guess + 1, codes[j, :, z, k]), "Ineligible winning quote"
                )
            if z == 0:
                require(
                    np.array_equal(codes[j, :, 0, 8], 2 * prior.argmax(1) + 1), "Wrong reference"
                )
        if anchor is not None and (view, u, v) == (anchor.view, anchor.u, anchor.v):
            for label, t in (("plain", 0), ("bonus", anchor.tilt)):
                for depth in range(9):
                    receipt = old[f"nearest_{label}_{depth}"]
                    require(
                        np.array_equal(history(receipt.act.trace)[:, :depth], orders[j, :, :depth])
                        and np.array_equal(receipt.code, codes[j, :, t, depth]),
                        "Changed old control",
                    )
                    checked += 1
    return checked


def split(values):
    """Two signed-safe words per grade. Summing at most 10,570 unit grades fits int64."""
    x = np.asarray(values, dtype=float)
    require(
        np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1, "Grade outside the unit interval"
    )
    scaled = np.ldexp(x, 48)
    first = np.floor(scaled).astype(np.int64)
    tail = np.ldexp(scaled - first, 48)
    second = tail.astype(np.int64)
    require(
        (tail == second).all() and second.min() >= 0 and second.max() < BASE,
        "Insufficient precision",
    )
    return np.stack((first, second), -1)


def pack(book, codes):
    """Absolute per-article totals only. Retain the full quality of all input doubles."""
    n = book.n
    require(
        n <= 10570
        and codes.shape[1:] == (n, len(BONUS), 9)
        and codes.dtype == np.uint8
        and codes.max() < 16,
        "Wrong actions",
    )
    groups, index = np.unique(book.article, return_inverse=True)
    order = np.argsort(index, kind="stable")
    sizes = np.bincount(index)
    first = np.r_[0, np.cumsum(sizes)[:-1]]

    def add(x):
        return np.add.reduceat(x[order], first, axis=0)

    counts = add(book.flags.astype(np.int64))
    quality = split(book.quality)
    blocks = []
    for panel in codes:
        j = panel.reshape(n, -1)
        f = quality[np.arange(n)[:, None], j]
        source = book.truth[np.arange(n)[:, None], j]
        block = np.concatenate(
            (
                add(f),
                add(source.astype(np.int64))[:, :, None],
                add(f * book.flags[:, None, None, 2]),
                add(f * book.flags[:, None, None, 3]),
            ),
            axis=2,
        )
        blocks.append(block)
    result = np.concatenate(blocks, 1)
    require(
        counts.shape == (len(groups), 4) and result.shape == (len(groups), len(codes) * 45, 7),
        "Wrong totals",
    )
    return counts, result
