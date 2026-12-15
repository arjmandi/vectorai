"""Nested answers with one strict word bill per document and display size."""

from dataclasses import dataclass
from operator import index

import numpy as np

from .claim_mask import integers
from .native import extension
from .show_evidence import CAPS, add_best

LIMITS = np.array(CAPS["word"], "i")
SCALE = 2**24
WAYS = {"narrow": (0, 1, 2), "broad": (2, 1, 0), "middle": (1, 0, 2)}
MODES = {"round": 0, "core": 1, "full": 2}
POWER = {
    "elastic": 1.0,
    "sum": 0.0,
    "log": 0.0,
    "quarter": 0.25,
    "half": 0.5,
    "two": 2.0,
    "four": 4.0,
}
TOPIC = ("length", "frequency", "sqrtlength", "sqrtfrequency")
SHARES = ("equal", "mass", "expense", "mention", *TOPIC)
DIRECT = (*SHARES, "density", "slope", *(k for k in POWER if k != "elastic"))
CHECK = ("round", "wide", "reserve", *WAYS)


@dataclass
class Screen:
    mask: np.ndarray
    per: np.ndarray
    value: int
    spent: int
    upper: int
    denom: int
    numerator: int
    lower: int
    items: int
    kept: int
    active: int
    states: int

    @property
    def loss(self):
        return (self.upper - self.value * self.denom) / (self.denom * SCALE)

    @property
    def price(self):
        return self.numerator / (self.denom * SCALE)


def priced(w, cost, limits, budget, gamma, lock=None, mode="core"):
    w = np.asarray(w, float)
    if w.ndim != 2 or not w.size or mode not in MODES:
        raise ValueError("Check gain matrix or allocation mode")
    n, k = w.shape
    c = integers(cost, 1, 2**31 - 1, n)
    bound = integers(limits, 0, 8192, k)
    if lock is None:
        lock = np.zeros(w.shape, "i")
    elif np.shape(lock) != w.shape:
        raise ValueError("Invalid locked positions")
    else:
        lock = integers(np.asarray(lock).ravel(), -1, 1, n * k).reshape(n, k)
    result = Screen(
        *extension("elastic").solve(w, c, lock, bound, index(budget), float(gamma), MODES[mode])
    )
    if (
        np.any(result.per > bound)
        or not np.array_equal(c.astype(np.int64) @ result.mask, result.per)
        or int(result.per.sum()) != result.spent
        or result.spent > budget
        or np.any(result.mask & (lock < 0))
        or np.any((~result.mask) & (lock > 0))
        or result.loss < 0
    ):
        raise ArithmeticError("Inconsistent source view")
    return result


def weight(p):
    p = np.asarray(p, float)
    if p.ndim != 2 or not p.size or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        raise ValueError("Expected marker probabilities")
    return -np.log1p(-np.minimum(p, np.nextafter(1.0, 0.0)))


def shares(name, p, c, w, learned):
    if name in TOPIC:
        u = learned[name]
    elif name == "equal":
        u = np.ones(p.shape[1])
    elif name == "mass":
        u = p.sum(0)
    elif name == "expense":
        u = c @ p
    elif name == "mention":
        u = -np.expm1(-w.sum(0))
    else:
        raise ValueError(name)
    u = np.asarray(u, float)
    if u.shape != (p.shape[1],) or not np.isfinite(u).all() or u.min() < 0:
        raise ValueError("Bad statement weights")
    return u / u.sum() if u.sum() else np.full(u.shape, 1.0 / len(u))


def profile(w, c, limits):
    """Solve each local statement at its assigned widths, from broadest to most concise."""
    n, m = w.shape
    masks = np.empty((len(limits), n, m), bool)
    for j in range(m):
        lock = None
        for t in reversed(range(len(limits))):
            mask = add_best(w[:, j], c, [limits[t, j]], lock)[1][0]
            masks[t, :, j] = mask
            lock = np.where(mask, 0, -1)
    return masks


def direct(p, c, w, cash, limits, name, learned):
    if name in SHARES:
        r = shares(name, p, c, w, learned)
        widths = np.minimum(limits, np.floor(cash[:, None] * r).astype("i"))
        return profile(w, c, widths)
    if name not in ("density", "slope"):
        raise ValueError(name)
    v = p if name == "density" else w
    order = np.argsort(-(v / c[:, None]).ravel(), kind="stable")
    selected = np.zeros_like(w, bool)
    amount = np.zeros(p.shape[1], int)
    shows = []
    smallest = int(c.min())
    for t, b in enumerate(cash):
        left = int(b - amount.sum())
        for h in order:
            if left < smallest:
                break
            i, j = divmod(h, p.shape[1])
            if not selected[i, j] and c[i] <= left and amount[j] + c[i] <= limits[t, j]:
                selected[i, j] = True
                left -= c[i]
                amount[j] += c[i]
        shows.append(selected.copy())
    return np.stack(shows)


def reserve(p, fixed):
    floor = np.zeros_like(p, bool)
    present = fixed[0].any(0)
    top = np.where(fixed[0], p, -np.inf).argmax(0)
    floor[top[present], np.flatnonzero(present)] = True
    return floor


def trajectory(w, c, cash, limits, gamma, base=None, mode="core", orders=WAYS):
    """Return all valid starting directions and the single-level upper bound."""
    n, k = w.shape
    if base is None:
        base = np.zeros((n, k), bool)

    def window(t, below=None, above=None):
        low = base if below is None else below.mask
        high = np.ones_like(base) if above is None else above.mask
        if np.any(low & ~high):
            raise ArithmeticError("Incompatible nesting constraints")
        lock = np.where(low, 1, np.where(high, 0, -1))
        return priced(w, c, limits[t], cash[t], gamma, lock, mode)

    initial = {t: window(t) for t in {WAYS[k][0] for k in orders}}
    paths = {}
    for name in orders:
        order = WAYS[name]
        picked = {order[0]: initial[order[0]]}
        for t in order[1:]:
            a = max((i for i in picked if i < t), default=-1)
            b = min((i for i in picked if i > t), default=3)
            picked[t] = window(t, picked.get(a), picked.get(b))
        paths[name] = [picked[i] for i in range(3)]

    def total(steps):
        return sum(s.value for s in steps)

    winner = max(paths, key=lambda k: total(paths[k]))
    best = paths[winner]
    envelope = total(initial.values()) if len(initial) == 3 and mode != "round" else None
    if envelope is not None and total(best) > envelope:
        raise ArithmeticError("Impossible to beat independent screens")
    return (
        winner,
        paths,
        initial,
        dict(
            way=winner,
            value=total(best) / SCALE,
            ceiling=np.nan if envelope is None else envelope / SCALE,
            gap=np.nan if envelope is None else (envelope - total(best)) / SCALE,
            residual=sum(row.loss for row in best),
            items=sum(row.items for row in best),
            kept=sum(row.kept for row in best),
            active=sum(row.active for row in best),
            states=sum(row.states for row in best),
        ),
    )


def measure(mask, c):
    return (mask * c[None, :, None]).sum(1, dtype=np.int64)


def valid(mask, c, cash, limits):
    uses = measure(mask, c)
    if (
        mask.dtype != bool
        or (mask[:-1] & ~mask[1:]).any()
        or np.any(uses.sum(1) > cash)
        or np.any(uses > limits)
    ):
        raise ValueError("Overdrawn or retracted quotation")
    return uses


def compare(p, cost, names, learned=None, fixed=None):
    """One document. No specialist outputs from unpurchased windows are inputs."""
    w = weight(p)
    n, k = w.shape
    c = integers(cost, 1, 2**31 - 1, n)
    hard = np.broadcast_to(LIMITS[:, None], (3, k))
    if fixed is None:
        fixed = profile(w, c, hard)
    if fixed.shape != (3, n, k):
        raise ValueError("Expected three local reference views")
    bill = valid(fixed, c, hard.sum(1), hard).sum(1)
    limits = 4 * hard
    out = {"fixed": fixed}
    logs = {}
    if set(names).intersection(("elastic", *WAYS)):
        key, cases, independent, report = trajectory(w, c, bill, limits, 1.0)
        logs["elastic"] = report
        for name, case in cases.items():
            out[name] = np.stack([v.mask for v in case])
        out["elastic"] = out[key]
        out["independent"] = np.stack([independent[t].mask for t in range(3)])
    for name in names:
        if name in out:
            continue
        if name in POWER or name in ("reserve", "round", "wide"):
            mode = "round" if name == "round" else "core"
            floor = reserve(p, fixed) if name == "reserve" else None
            b = np.broadcast_to(bill[:, None], limits.shape) if name == "wide" else limits
            win, paths, _, z = trajectory(
                p if name == "sum" else w, c, bill, b, POWER.get(name, 1.0), floor, mode
            )
            out[name] = np.stack([d.mask for d in paths[win]])
            logs[name] = z
        else:
            out[name] = direct(p, c, w, bill, limits, name, learned)
    for name in names:
        if name != "independent":
            valid(out[name], c, bill, bill[:, None] if name == "wide" else limits)
    return out, logs


def display(book, p, names, learned=None, log=False):
    if p.shape != (book.ptr[-1], len(book.keys)):
        raise ValueError("Check statement scores")
    requested = list(dict.fromkeys(names))
    response = {k: np.empty((3, *p.shape), bool) for k in requested}
    reports = []
    for i, r in enumerate(book.rows):
        out, traces = compare(p[r], book.words[r], requested, learned)
        for k in requested:
            response[k][:, r] = out[k]
        if log:
            reports.extend(dict(doc=i, method=k, **v) for k, v in traces.items())
    return response, reports
