"""Integer comparisons for the value of knowing when to open or stop a reader."""

from fractions import Fraction

import numpy as np

from .beacon import require
from .channel import pack_policy, unpack_policy
from .menu_bound import Problem, check
from .sweep import GATE, MODES, PROFILES, UNIT, F
from .sweep_check import scaled

KINDS = ("opening", "stopping", "both")
CASES = tuple((m, k) for m in MODES for k in KINDS)
NAMES = ("f1", "source", "late", "hard")


def issued(t, mode, kind, a):
    """Validate a policy against the paid prefix and the exact fixed part of each decision."""
    require((mode, kind) in CASES, "Unknown class")
    require(
        set(a) == {"profile", "gate", "opening", "fee", "depth", "terminal"}
        and all(type(a[key]) is int for key in ("profile", "gate", "opening", "fee")),
        "Missing policy fields",
    )
    g, p, b = a["gate"], a["opening"], a["fee"]
    depth = np.asarray(a["depth"])
    j = np.asarray(a["terminal"])
    for v in (depth, j):
        require(
            v.shape == (t.n,) and v.dtype.kind in "iu" and v.min() >= 0 and v.max() <= 8,
            "Invalid return or depth",
        )
    j = j.astype(int)
    depth = depth.astype(int)
    if kind == "opening":
        require(g == p == -1 and 0 <= b < t.width, "Wrong continuation price")
        require(((depth == 0) | (depth == (t.cut > b).sum(1))).all(), "Changed stopping")
    elif kind == "stopping":
        require(
            b == -1 and 0 <= g < len(GATE) and 0 <= p <= int(t.start[:, g].max()) + 1,
            "Wrong opening price",
        )
        require(((depth > 0) == (t.start[:, g] < p)).all(), "Changed opening")
    else:
        require(g == p == b == -1, "Both choices should be free")
    i = np.arange(t.n)
    options = np.where(depth == 0, 1, t.eligible(mode)[i, depth - 1])
    require(((options & (1 << j)) > 0).all(), "Ineligible return")
    score = t.grade[i, j].sum(0).tolist()
    return [int(depth.sum()) * UNIT, *[-100 * v for v in score]]


def exact(t, mode, kind, denominator, prices):
    """Compute an independent integer minimum over all allowable choices in one profile."""
    require((mode, kind) in CASES, "Wrong class")
    a, b, c, d = prices
    unit = F * denominator
    base = 0
    events = [0] * t.width if kind == "opening" else []
    cuts = t.cut.tolist()
    advantage = []
    for i, (values, masks) in enumerate(
        zip(t.grade.tolist(), t.eligible(mode).tolist(), strict=True)
    ):
        pay = [a * x + b * y + c * z + d * w for x, y, z, w in values]
        loss = [-pay[0]]
        for k, bits in enumerate(masks, 1):
            best = max(pay[j] for j in range(k + 1) if bits & (1 << j))
            loss.append(k * unit - best)
        if kind == "both":
            base += min(loss)
        elif kind == "opening":
            # Sweep fees up from zero. At each change, fall back to the next shorter prefix.
            k = 8
            while not cuts[i][k - 1]:
                k -= 1
            prev = min(loss[0], loss[k])
            base += prev
            while k > 1:
                b_index = cuts[i][k - 1]
                k -= 1
                current = min(loss[0], loss[k])
                events[b_index] += current - prev
                prev = current
        else:
            base += loss[0]
            advantage.append(min(loss[1:]) - loss[0])
    if kind == "opening":
        best = base
        for change in events[1:]:
            base += change
            best = min(best, base)
        return best
    if kind == "both":
        return base
    best = base
    for ranks in t.start.T.tolist():
        total = base
        order = sorted(range(t.n), key=ranks.__getitem__)
        for j, i in enumerate(order):
            total += advantage[i]
            if j == t.n - 1 or ranks[order[j + 1]] != ranks[i]:
                best = min(best, total)
    return best


def verify(tables, counts, record):
    mode, kind = record["mode"], record["kind"]
    require(
        (mode, kind) in CASES and set(record) == {"mode", "kind", "actions", "weights", "prices"},
        "Invalid proof",
    )
    mix, prices = unpack_policy(record)
    require(
        pack_policy(mix, prices) == {k: record[k] for k in ("weights", "prices")}
        and len(mix) == 1
        and set(mix[0]) == set(range(len(record["actions"]))),
        "Wrong support",
    )
    n = counts[0]
    cost = [8 * n * UNIT, 0, 0, 0, 0]
    columns, rows = [], []
    mass = [Fraction(0)] * 9
    for j, w in sorted(mix[0].items()):
        entry = record["actions"][j]
        if entry is None:
            row = cost
            c, u, v, gate, opening, fee = "reference", 0, 0, "all", -1, -1
            vec = [0] * 8 + [n]
        else:
            idx = entry["profile"]
            require(type(idx) is int and 0 <= idx < len(tables), "Unknown profile")
            row = issued(tables[idx], mode, kind, entry)
            c, u, v = PROFILES[idx]
            gate = GATE[entry["gate"]] if entry["gate"] >= 0 else "oracle"
            opening, fee = entry["opening"], entry["fee"]
            vec = np.bincount(entry["depth"], minlength=9).tolist()
        for k, count in enumerate(vec):
            mass[k] += count * w / n
        columns.append(row)
        rows.append(
            dict(
                mode=mode,
                kind=kind,
                clock=c,
                u=u,
                v=v,
                gate=gate,
                opening=opening,
                fee=fee,
                share=float(w),
                reads=row[0] / (UNIT * n),
                **{k: -x / (UNIT * y) for k, x, y in zip(NAMES, row[1:], counts, strict=True)},
                **{f"depth{k}": q for k, q in enumerate(vec)},
            )
        )
    answer = check(Problem([columns], tuple(x * F for x in counts)), mix, prices)
    denom, p = scaled(prices)
    deduction = sum(x * y for x, y in zip(counts, p, strict=True)) * F
    lower = [Fraction(8 * n * UNIT * denom - deduction, UNIT * n * denom)]
    all_prices = []
    for (c, u, v), t in zip(PROFILES[: len(tables)], tables, strict=True):
        price = exact(t, mode, kind, denom, p)
        best = Fraction(100 * price - deduction, UNIT * n * denom)
        lower.append(best)
        all_prices.append(
            dict(
                mode=mode,
                kind=kind,
                clock=c,
                u=u,
                v=v,
                lower=float(best),
                numerator=best.numerator,
                denominator=best.denominator,
            )
        )
    high = answer.high / (UNIT * n)
    low = min(lower)
    require(
        0 <= low <= answer.low / (UNIT * n) <= high
        and sum(mass) == 1
        and sum(k * x for k, x in enumerate(mass)) == high,
        "Inconsistent bound",
    )
    bound = dict(
        mode=mode,
        kind=kind,
        n=n,
        active=answer.active,
        exact=int(high == low),
        lower=float(low),
        upper=float(high),
        gap=float(high - low),
        above_one=int(low > 1),
        within_one=int(high <= 1),
        low_num=low.numerator,
        low_den=low.denominator,
        high_num=high.numerator,
        high_den=high.denominator,
        **{f"price_{k}": float(x) for k, x in zip(NAMES, prices, strict=True)},
        **{k: float(-x / (UNIT * y)) for k, x, y in zip(NAMES, answer.losses, counts, strict=True)},
        **{f"depth{k}": float(w) for k, w in enumerate(mass)},
    )
    return bound, rows, all_prices
