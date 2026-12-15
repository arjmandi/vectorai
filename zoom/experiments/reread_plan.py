"""Question-only plans. No access to expensive outputs, current labels, or future blocks."""

import numpy as np

from src.reread import schedule

from .reread_fit import forecast

CUTS = (1, 3, 5, 8)
LEVELS = np.array([0, 1, 2, 4, 6, 8, 12, 16, 24, 32])
CAPS = (1, 2, 4)
BLOCK = 32
CONFIGS = {
    "joint": ("local", "predicted", "both"),
    "common": ("local", "common", "both"),
    "present": ("local", "independent", "both"),
    "class": ("separate", "predicted", "both"),
    "pooled": ("pooled", "predicted", "both"),
    "fraction": ("local", "predicted", "fraction"),
    "complete": ("local", "predicted", "complete"),
}


def utility(v, goal):
    if goal == "both":
        return v[..., -1, 0] + 0.5 * v[..., 1].mean(-1)
    if goal == "fraction":
        return v[..., 1].mean(-1)
    if goal == "complete":
        return v[..., -1, 0]
    raise ValueError(goal)


def purchase(net, goal, prices):
    single = utility(net.gains(), goal)
    # Original odds break ties among sites with identical information densities.
    order = np.lexsort((-net.w, -single / prices), axis=1)
    return order, single


def simple(w, prices):
    x = np.log(w)
    direct = np.argsort(-w, axis=1, kind="stable")
    v = np.take_along_axis(x, direct, axis=1)
    gap = v[:, 7] - v[:, 8]
    midpoint = 0.5 * (v[:, 7] + v[:, 8])
    density = np.exp(-np.abs(x - midpoint[:, None]))
    margin = density / prices
    boundary = np.argsort(-margin, axis=1, kind="stable")
    u = w / np.square(1 + w)
    uncertain = np.argsort(-u / prices, axis=1, kind="stable")
    # Declining benefits for a direct, query-level gap control.
    weights = np.exp(-gap[:, None] - np.arange(w.shape[1])[None] / 8)
    return {
        "rank": (direct, np.take_along_axis(weights, np.argsort(direct, axis=1), axis=1)),
        "edge": (boundary, density),
        "uncertain": (uncertain, u),
    }


def increments(order, single):
    # The additive control ignores interactions between purchased items.
    row = np.take_along_axis(single, order, axis=1)
    total = np.column_stack([np.zeros(len(row)), row.cumsum(1)])
    return total[:, LEVELS]


def plan(net, goal, order, single, mode):
    if mode == "batch":
        values = utility(net.values(order, LEVELS), goal)
        if np.diff(values, axis=1).min() < -1e-8:
            raise ArithmeticError("Additional information lowered the optimal expected value")
        return values - values[:, :1]
    if mode == "sum":
        return increments(order, single)
    raise ValueError(mode)


def allocate(order, price, benefit, cap):
    use = np.zeros_like(order, dtype=bool)
    remaining = quota = 0
    for start in range(0, len(order), BLOCK):
        s = slice(start, start + BLOCK)
        # A sum of 32 heuristic boundary scores can exceed the solver's
        # integer range. One shared multiplier preserves relative utilities.
        scale = max(1.0, float(np.max(np.abs(benefit[s]))) / 12)
        solution = schedule(order[s], LEVELS, price[s], benefit[s] / scale, cap)
        remaining += solution.foregone
        quota += solution.quota
        use[s] = solution.paid
    if price[use].sum() + remaining != quota:
        raise ArithmeticError("Work was charged twice or omitted")
    return use, quota


def strategy(pred, price, name, mode):
    if name in CONFIGS:
        case, profile, goal = CONFIGS[name]
        model = forecast(pred, case, profile)
        order, single = purchase(model, goal, price)
        v = plan(model, goal, order, single, mode)
    else:
        order, single = simple(pred["odds"], price)[name]
        model = forecast(pred, "local", "predicted")
        if mode == "batch":
            v = plan(model, "both", order, None, "batch")
        elif mode == "simple":
            v = increments(order, single)
        else:
            raise ValueError(mode)
    return model, order, v
