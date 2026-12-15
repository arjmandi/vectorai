"""Nested views of complete support sets. One entry always denotes one original span."""

import numpy as np

from .claim_mask import Requirements, gap_best, integers
from .native import extension

CAPS = {"word": (48, 112, 224), "span": (1, 2, 4, 8)}
DIRECT = (
    "raw_order",
    "peak",
    "prefix",
    "per_word",
    "root",
    "log_per_word",
    "short",
    "mean",
    "mean_reverse",
    "independent",
    "independent_reverse",
)
MAIN = "chain"
AUX = ("chain_reverse", "independent_single", "chain_single", "mean_single")


def add_best(payment, cost, caps, lock=None):
    v = np.asarray(payment, float)
    if v.ndim != 1 or not v.size:
        raise ValueError("one payment per span")
    c = integers(cost, 1, 2**31 - 1, len(v))
    k = integers(caps, 0, 2**31 - 1)
    k = np.minimum(k, min(int(c.sum(dtype=np.int64)), 2**31 - 1))
    m = np.zeros(len(v), np.int32) if lock is None else integers(lock, -1, 1, len(v))
    return extension("claim_add").run(v, c, m, k)


def ordered_view(order, cost, caps, strict=False):
    """Grow the previous view, rescanning skipped items in the same ranking."""
    if strict:
        path = np.cumsum(cost[order])
        a = np.zeros((len(caps), len(cost)), bool)
        a[:, order] = path <= np.asarray(caps)[:, None]
        return a
    z = np.zeros(len(cost), bool)
    out = []
    total = 0
    for b in caps:
        for i in order:
            if not z[i] and total + cost[i] <= b:
                z[i] = True
                total += cost[i]
                if total == b:
                    break
        out.append(z.copy())
    return np.stack(out)


def optimize(solve, caps, n, policy):
    if policy.endswith("_single"):
        return solve(caps, None)
    a = np.empty((len(caps), n), bool)
    lock = np.zeros(n, np.int32)
    reverse = policy.endswith("_reverse")
    for j in reversed(range(len(caps))) if reverse else range(len(caps)):
        a[j] = solve([caps[j]], lock)[0]
        lock[:] = np.where(a[j], 0, -1) if reverse else a[j]
    return a


def solve_chain(p, q, cost, caps, rule="chain", engine="auto"):
    # The direct recurrence usually wins for short, costly runs. Count possible
    # purchased predecessors without considering probabilities or labels.
    if engine == "auto":
        w = np.r_[0, np.cumsum(cost)]
        width = np.arange(len(cost)) - np.searchsorted(w, w[1:] - max(caps)) + 1
        engine = "gap" if width.mean() < 48 else "envelope"
    if engine == "gap":

        def step(k, m):
            return gap_best(p, q, cost, k, m).shown
    elif engine in ("envelope", "all"):
        law = Requirements(p, q, cost)

        def step(k, m):
            return law.best(k, m, prune=engine != "all").shown
    else:
        raise ValueError("Unknown algorithm")
    return optimize(step, caps, len(cost), rule)


def by_price(p, q, cost, caps):
    curve = Requirements(p, q, cost).prices()
    if not np.all(curve.shown[:-1] <= curve.shown[1:]):
        raise ArithmeticError("Non-nested price optima")
    ix = np.searchsorted(curve.costs, caps, side="right") - 1
    return curve.shown[ix], len(curve.costs)


def render(rule, p, q, margin, raw, cost, caps):
    if rule.startswith("chain"):
        return solve_chain(p, q, cost, caps, rule)
    if rule == "price":
        return by_price(p, q, cost, caps)[0]
    if rule.startswith("mean") or rule.startswith("independent"):
        credit = margin if rule.startswith("mean") else -np.log1p(-margin)

        def choose(k, m):
            return add_best(credit, cost, k, m)[1]

        return optimize(choose, caps, len(cost), rule)
    if rule == "short":
        order = np.argsort(cost, kind="stable")
    else:
        if rule == "per_word":
            score = margin / cost
        elif rule == "root":
            score = margin / np.sqrt(cost)
        elif rule == "log_per_word":
            score = -np.log1p(-margin) / cost
        elif rule == "raw_order":
            score = raw
        elif rule in ("peak", "prefix"):
            score = margin
        else:
            raise ValueError("Unknown display rule")
        order = np.argsort(-score, kind="stable")
    return ordered_view(order, cost, caps, strict=rule == "prefix")


def many(book, data, rule, axis):
    caps = CAPS[axis]
    cost = book.words if axis == "word" else np.ones(len(book.words), int)
    masks = np.empty((len(caps), len(book.words), len(book.keys)), bool)
    parts = [np.ascontiguousarray(data[k].T) for k in ("p", "q", "prob", "raw")]
    for j in range(len(book.keys)):
        for row in book.rows:
            masks[:, row, j] = render(rule, *(v[j, row] for v in parts), cost[row], caps)
    if not rule.endswith("_single") and np.any(masks[:-1] & ~masks[1:]):
        raise ArithmeticError("Displayed span withdrawn")
    return masks


def restricted(book, shown, scores, sign):
    """Use only the original local readouts at the selected positions."""
    out = np.zeros((len(shown), len(book), len(book.keys)), np.int8)
    for i, r in enumerate(book.rows):
        x = np.where(shown[:, r], scores[r], -np.inf)
        maximum = x.max(axis=1)
        w = np.exp(x - np.maximum(maximum[:, None], -100))
        pos = (w * sign[r]).sum(axis=1)
        out[:, i] = np.where(maximum < 0, 0, np.where(pos >= 0, 1, 2))
    return out
