"""Fixed depths at every new address ranking with and without a final vote."""

import numpy as np

from .beacon import full_fees, locate, require
from .overtake import BONUS, PREMIUMS, strength
from .rank_forecast import opening
from .rescue import flow
from .rescue_policy import added, winners
from .scout import FIXED as BEFORE
from .tilt import weights
from .trail import Access

SETS = ((0.0, 0), (0.75, 0), (0.0, 1), (0.75, 1), (1.0, 1))
PROFILES = tuple((a, c, u, v) for a, c in SETS for u, v in PREMIUMS)
CONFIG = tuple(
    (a, c, u, v, t, k) for a, c, u, v in PROFILES for t in range(len(BONUS)) for k in range(9)
)
EXTRA = tuple(
    "lift_fixed_" + "_".join(map(str, (int(4 * a), c, u, v, t, k))) for a, c, u, v, t, k in CONFIG
)
FIXED = (*BEFORE, *EXTRA)


def generate(y, p, c, u, v, weak, request):
    n = len(p)
    w = weights(opening(y), u, v)
    prior = p / np.maximum(1.0, p.sum(1, keepdims=True))
    require(p.shape == (n, 8) and ((p > 0) & (p < 1)).all() and c in (0, 1), "Unknown ranking")
    order = np.argsort(-w * prior, axis=1, kind="stable").astype(np.uint8)
    code = np.empty((n, len(BONUS), 9), np.uint8)
    code[:, :, 0] = 2 * locate(y)[:, None]
    fee = full_fees(y)
    i = np.arange(n)
    win = np.full((n, len(BONUS)), -np.inf)
    where = np.full((n, len(BONUS)), 8)
    for k, j in enumerate(order.T):
        t = request(i, j)
        require(
            t.shape == (n, 7) and np.isfinite(t).all() and np.array_equal(t[:, 6], fee[i, j]),
            "Unpaid reply",
        )
        v0 = y["prior"][i, j].astype(float) + 1.5 * strength(t)
        scores = v0[:, None] + np.log(w[i, j, None]) * np.asarray(BONUS)
        if c:
            scores += added(weak.after(i, j, t))[:, None]
        # The prefix winner is fixed here, before reading any later position.
        take = (scores > win) | ((scores == win) & (j[:, None] < where))
        where = np.where(take, j[:, None], where)
        win = np.maximum(win, scores)
        code[:, :, k + 1] = 2 * where + 1
    return order, code


def make(y, rich, weak, raw):
    outputs = []
    for a, c, u, v in PROFILES:
        p = flow(weak.source, rich.values["source"], a)
        gate = Access(raw)
        outputs.append(generate(y, p, c, u, v, weak, gate))
        require(
            gate.round == 8
            and np.all(gate.mask == 255)
            and np.array_equal(gate.receipts, raw[:, :, 6].sum(1)),
            "Incomplete controls",
        )
    return tuple(map(np.stack, zip(*outputs, strict=True)))


def validate(y, raw, orders, codes, update):
    n = len(raw)
    require(
        orders.shape == (len(PROFILES), n, 8)
        and codes.shape == (len(PROFILES), n, len(BONUS), 9)
        and orders.dtype == codes.dtype == np.uint8
        and np.all(np.sort(orders, axis=-1) == np.arange(8))
        and np.all(codes[:, :, :, 0] == 2 * locate(y)[None, :, None])
        and update.shape == (n, 8)
        and np.isfinite(update).all(),
        "Wrong entries",
    )
    val = y["prior"].astype(float) + 1.5 * strength(raw)
    rank = opening(y)
    for k, (_, c, u, v) in enumerate(PROFILES):
        w = weights(rank, u, v)
        pos = np.argsort(orders[k], axis=1)
        for t, gamma in enumerate(BONUS):
            score = val + gamma * np.log(w) + c * update
            for depth in range(1, 9):
                guess = np.where(pos < depth, score, -np.inf).argmax(1)
                require(np.array_equal(2 * guess + 1, codes[k, :, t, depth]), "Wrong fixed prefix")
            if not t:
                require(
                    np.array_equal(2 * winners(score, orders[k]) + 1, codes[k, :, t, 1:]),
                    "Changed unmodified order",
                )
