"""Grade a sealed one-shot policy and compare it with mixtures that see all the grades."""

import numpy as np

from .beacon import locate, profile, require, strength
from .beacon_stats import draws, interval
from .horizon_stats import buy, hull
from .iris import BLOCK, BUDGET, FULL, MATCH, ORDER, PLANS, POLICY, PRIMARY, STATIC, WIDTHS
from .margin import MODELS
from .opportunity import fees
from .rank_forecast import opening
from .tilt import weights

UNIT = 1 << 36
NAMES = (*STATIC, *POLICY)
LABELS = (
    "n",
    "late",
    "hard",
    "bill",
    "reads",
    "f1",
    "source",
    "late_f1",
    "hard_f1",
    "n64",
    "n96",
    "n128",
    "nfull",
)
QUALITY = ("f1", "source", "late_f1", "hard_f1")
SUBSET = ("n", "n", "late", "hard")
REFERENCE = tuple(f"source_{w}_1" for w in WIDTHS)


def records(y, rank, actions, replies, truth):
    """Integer totals. At fixed depth k all columns use the frozen prefix, irrespective of replies."""
    n = len(y["question"])
    rows = np.arange(n)
    cost = fees(y["lengths"], y["question"])
    require(
        rank.shape == (5, n, 8)
        and actions.shape == (len(PLANS), n)
        and rank.dtype.kind in "iu"
        and actions.dtype.kind in "iu"
        and np.all(np.sort(rank, axis=-1) == np.arange(8))
        and (rank[0] == np.arange(8)).all()
        and np.array_equal(rank[1], opening(y))
        and actions.min() >= 0
        and actions.max() <= 3
        and np.isfinite(replies).all()
        and np.array_equal(replies[..., 6], cost),
        "Invalid forecasts or order",
    )
    origin = rank[2, :, 0]
    article = np.unique(truth["cluster"], return_inverse=True)[1]
    src = truth["source"].astype(int)
    late, hard = profile(y, src)
    quality = truth["grade"][..., 1].astype(float) * UNIT
    require(
        quality.shape == (n, 8, 5)
        and (quality >= 0).all()
        and (quality <= UNIT).all()
        and np.all(quality == np.rint(quality))
        and n * UNIT < 2**53,
        "Need a different exact scale",
    )
    table = []

    def report(addr, w, spent, length):
        q = quality[rows, addr, w]
        data = (
            np.ones(n),
            late,
            hard,
            spent,
            np.full(n, length),
            q,
            src[rows, addr],
            late * q,
            hard * q,
            *(w == h for h in range(1, 5)),
        )
        table.append(np.stack([np.bincount(article, weights=x) for x in data]).astype(np.int64))

    zero = np.zeros(n, int)
    report(locate(y), zero, zero, 0)
    scores = y["prior"][:, :, None] + 1.5 * (
        replies[..., 2].astype(float) - 0.5 * replies[..., 3].astype(float)
    )
    full = 4 * np.ones((n, 8), int)
    for k in range(len(ORDER)):
        order = rank[k if k < 5 else k - 2]
        position = np.argsort(order, axis=1)
        bonus = 1.5 * np.log(weights(rank[1], 2, 8 if k == 5 else 32)) if k >= 5 else 0.0
        for mode in range(4):
            w = np.where(cost[:, :, mode] == cost[:, :, 3], full, mode + 1)
            key = np.take_along_axis(scores, (w - 1)[:, :, None], 2)[:, :, 0] + bonus
            for length in range(1, 9):
                mask = position < length
                addr = np.argmax(np.where(mask, key, -np.inf), axis=1)
                paid = (cost[:, :, mode] * mask).sum(1)
                report(addr, w[rows, addr], paid, length)
                if length == 8 and mode == 3 and k < 5:
                    require(
                        np.array_equal(addr, np.argmax(strength(y, replies[:, :, 3, :7]), axis=1)),
                        "Different full answer",
                    )
    for (_, cap), w in zip(PLANS, actions, strict=True):
        paid = cost[rows, origin, w]
        require(
            np.all((w == 3) | (paid < cost[rows, origin, 3]))
            and np.all(
                np.add.reduceat(paid, np.arange(0, n, BLOCK))
                <= cap * np.diff(np.r_[np.arange(0, n, BLOCK), n])
            ),
            "Budget or tie",
        )
        report(origin, 1 + w, paid, 1)
    return np.stack(table)


def validate(t):
    require(
        t.ndim == 3
        and t.shape[:2] == (len(NAMES), len(LABELS))
        and t.shape[2] > 0
        and t.dtype.kind == "i"
        and t.min() >= 0,
        "Missing totals",
    )
    raw = dict(zip(LABELS, t.transpose(1, 0, 2), strict=True))
    for k in ("n", "hard", "late"):
        require(np.all(raw[k] == raw[k][:1]) and (raw[k] <= raw["n"]).all(), "Groups changed")
    n = raw["n"]
    require(
        n.min() > 0
        and n[0].sum() * UNIT < 2**53
        and np.all(raw["reads"] <= 8 * n)
        and np.all(raw["bill"] >= 5 * raw["reads"])
        and np.all(raw["bill"] <= 384 * raw["reads"])
        and np.all(raw["f1"] <= n * UNIT)
        and np.all(raw["source"] <= n)
        and np.all(raw["late_f1"] <= np.minimum(raw["f1"], raw["late"] * UNIT))
        and np.all(raw["hard_f1"] <= np.minimum(raw["f1"], raw["hard"] * UNIT))
        and np.all(raw["bill"][0] == 0)
        and np.all(raw["reads"][0] == 0),
        "Inconsistent totals",
    )
    awarded = sum(raw[k] for k in LABELS[-4:])
    require((awarded[0] == 0).all() and np.array_equal(awarded[1:], n[1:]), "No width")
    for k, name in enumerate(STATIC[1:], 1):
        require((raw["reads"][k] == int(name.split("_")[-1]) * n[k]).all(), "Changed depth")
    for j, (_, cap) in enumerate(PLANS, len(STATIC)):
        require(
            np.array_equal(raw["reads"][j], n[j])
            and raw["bill"][j].sum() <= cap * n[j].sum()
            and np.array_equal(raw["source"][j], raw["source"][NAMES.index(MATCH)]),
            "Address or allowance changed",
        )
    return raw


def mixtures(bills, values, budgets, names):
    """All totals are exact integers. Adding one to every price admits the free action."""
    require(
        bills.shape == values.shape == (len(budgets), len(names))
        and budgets.ndim == 2
        and bills.min() >= 0
        and values.min() >= 0
        and all(a.dtype.kind == "i" for a in (bills, values, budgets)),
        "Integer objectives required",
    )
    out = np.empty(budgets.shape, float)
    first = []
    kinds = [set() for _ in range(budgets.shape[1])]
    for i, c in enumerate(budgets):
        edge = hull(zip(bills[i] + 1, values[i], names, strict=True))
        for j, b in enumerate(c):
            m = buy(edge, b + 1)
            out[i, j] = m.success
            kinds[j].add((m.left, m.right))
            if not i:
                first.append(m)
    return out, first, [len(s) for s in kinds]


def study(panel, t, reps=20000):
    raw = validate(t)
    count = raw["n"][0].sum()
    weights = draws([t.shape[2]], reps, seed=961102)
    total = weights @ raw["n"][0]

    def scores(k):
        a = []
        for key, sel in zip(QUALITY, SUBSET, strict=True):
            den = weights @ raw[sel][0]
            require(den.min() > 0, "Empty subgroup")
            a.append((weights @ raw[key][k]) / den / (1 if key == "source" else UNIT))
        return np.stack(a, 1)

    f = scores(NAMES.index(FULL))
    h = scores(NAMES.index(MATCH))
    rows = []
    pairs = []
    for j, name in enumerate(NAMES):
        a = {k: int(v[j].sum()) for k, v in raw.items()}
        record = dict(
            panel=panel,
            method=name,
            n=count,
            late=a["late"],
            hard=a["hard"],
            reads=a["reads"] / count,
            tokens=a["bill"] / count,
            **{k: a[k] for k in LABELS[-4:]},
        )
        for key, sel in zip(QUALITY, SUBSET, strict=True):
            record[key] = a[key] / a[sel] / (1 if key == "source" else UNIT)
        rows.append(record)
    prim = [NAMES.index("field_" + str(q)) for q in BUDGET]
    expenses = np.rint(weights @ raw["bill"][prim].T).astype(np.int64)
    baselines = {}
    controls = []
    for label, options in (("fixed", STATIC), ("width", REFERENCE)):
        idx = [NAMES.index(k) for k in options]
        cost = np.rint(weights @ raw["bill"][idx].T).astype(np.int64)
        value = np.rint(weights @ raw["f1"][idx].T).astype(np.int64)
        v, cert, changes = mixtures(cost, value, expenses, options)
        baselines[label] = v / total[:, None] / UNIT
        for g, b in enumerate(BUDGET):
            m = cert[g]
            controls.append(
                dict(
                    panel=panel,
                    cap=b,
                    group=label,
                    alternatives=len(idx),
                    budget=int(expenses[0, g]),
                    actual=m.cost - 1,
                    left=m.left,
                    right=m.right,
                    right_weight=m.weight,
                    distinct=changes[g],
                    score=baselines[label][0, g],
                )
            )
    for g, b in enumerate(BUDGET):

        def add(key, other, value, b=b):
            pairs.append(
                dict(
                    panel=panel,
                    cap=b,
                    primary=int(b == PRIMARY),
                    measure=key,
                    reference=other,
                    **interval(value),
                )
            )

        data = {name: scores(NAMES.index(f"{name}_{b}")) for name in MODELS}
        focal = data["field"]
        for k, key in enumerate(QUALITY):
            add(key, FULL, focal[:, k] - f[:, k])
            add(key, MATCH, focal[:, k] - h[:, k])
        for label, v in baselines.items():
            add("f1", label, focal[:, 0] - v[:, g])
        alts = np.stack([m[:, 0] for k, m in data.items() if k != "field"], 1)
        add("f1", "adaptive", focal[:, 0] - alts.max(1))
        add("f1", "box", focal[:, 0] - data["box"][:, 0])
    return rows, controls, pairs
