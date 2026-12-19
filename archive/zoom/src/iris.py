"""Choose an address and allocate one purchased crop per query, before any responses."""

from hashlib import sha256

import numpy as np

from .allowance import SCALE, choose
from .beacon import require
from .margin import MODELS
from .rank_forecast import opening
from .tilt import weights

BUDGET = (96, 120, 144)
PRIMARY = 120
BLOCK = 128
WIDTHS = ("w64", "w96", "w128", "full")
ORDER = ("retrieval", "locate", "source", "early", "late", "bonus8", "bonus32")
PLANS = tuple((name, cap) for cap in BUDGET for name in MODELS)
STATIC = ("preview", *(f"{order}_{w}_{k}" for order in ORDER for w in WIDTHS for k in range(1, 9)))
POLICY = tuple(f"{k}_{n}" for k, n in PLANS)
FULL = "retrieval_full_8"
MATCH = "source_full_1"


def orders(y, values):
    h = y["prior"].shape
    require(
        values.shape == h and h[1] == 8 and np.all((0.0 < values) & (values < 1.0)),
        "Unusable scores",
    )
    earlier = opening(y)

    def rank(x):
        return np.argsort(-x, axis=1, kind="stable")

    a = weights(earlier, 2, 8)
    b = weights(earlier, 2, 32)
    return np.stack(
        (
            np.broadcast_to(np.arange(8), h),
            earlier,
            rank(values),
            rank(values * a),
            rank(values * b),
        )
    )


def allocation(estimate, fee, cap, check=False):
    a = np.asarray(estimate)
    c = np.asarray(fee)
    n = len(c)
    require(
        a.shape == (n, 3)
        and np.isfinite(a).all()
        and (a >= 0).all()
        and (a <= 1.0 + 1e-10).all()
        and c.shape == (n, 4)
        and c.dtype.kind == "i"
        and c.min() >= 5
        and c.max() <= 384
        and np.all(c[:, 1:] >= c[:, :-1])
        and type(cap) is int
        and cap > 0,
        "Wrong damage or prices",
    )
    v = np.rint(-SCALE * np.column_stack((a, np.zeros(n)))).astype(int)
    # List full first to take it when the nominally cropped input is identical.
    width = np.zeros(n, np.uint8)
    rounds = 0
    transitions = 0
    total = 0
    checks = 0
    for start in range(0, n, BLOCK):
        sl = slice(start, start + BLOCK)
        quota = cap * len(c[sl])
        args = v[sl, ::-1], c[sl, ::-1], quota
        reply = choose(*args, "core")
        if check:
            other = choose(*args, "full")
            require(other.gain == reply.gain and other.spent <= quota, "Optimizer changed")
            checks += 1
        w = 3 - reply.actions
        i = np.arange(len(w))
        require(
            np.array_equal(w.shape, (len(c[sl]),))
            and np.all((w >= 0) & (w <= 3))
            and v[sl][i, w].sum() == reply.gain
            and c[sl][i, w].sum() == reply.spent <= quota
            and np.all((w == 3) | (c[sl][i, w] < c[sl][:, -1])),
            "Not a canonical bill",
        )
        width[sl] = w
        transitions += reply.transitions
        rounds += 1
        total += reply.spent
    return width, dict(
        quota=cap,
        requests=n,
        blocks=rounds,
        checked=checks,
        states=transitions,
        billed=total,
        digest=sha256(width.tobytes()).hexdigest(),
    )


def propose(model, cuts, sites):
    answers = model.forecast(cuts, sites)
    require(
        tuple(answers) == MODELS and np.array_equal(cuts.index // 8, np.arange(len(cuts.index))),
        "Changing price inputs",
    )
    all_actions = []
    receipts = []
    for name, b in PLANS:
        k, stats = allocation(answers[name], cuts.paid, b, name == "field")
        all_actions.append(k)
        receipts.append(dict(method=name, **stats))
    return np.stack(all_actions), receipts
