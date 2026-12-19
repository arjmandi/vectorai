"""Calibrate rates for a fixed or a question-dependent number of candidates."""

from dataclasses import dataclass
from math import ceil

import numpy as np

from .fans import FULL, NAMES, Gate, Rule
from .gauge import K

SCALE = 4096
MAX_PRICE = 1 << 22
OUT = MAX_PRICE + 1
CAP = 512
PORTIONS = (0.96, 0.992)
CONTIGUOUS = ("first", "ordered", "tail")
POOLED = ("pool", "inflated", "radius")
FAMILIES = ("full", "contiguous", "representative", *POOLED, "primary", "fixed", "changing")


@dataclass(frozen=True)
class Policy:
    rule: Rule
    gate: Gate

    @property
    def name(self):
        return f"{self.rule.key}__{self.gate.key}"

    def eligible(self, group):
        kind = self.rule.kind
        if group not in FAMILIES:
            raise ValueError("Check family")
        if group == "contiguous":
            return kind in CONTIGUOUS
        if group == "primary":
            return kind in POOLED
        if group in ("fixed", "changing"):
            return kind in POOLED and bool(np.isfinite(self.rule.cut)) == (group == "changing")
        return kind == group


CONTROLS = tuple(Policy(FULL, Gate(count=n)) for n in (32, 64, 128))


def parse(name):
    key, token = name.split("__")
    if token.startswith("fixed"):
        gate = Gate(count=int(token[5:]))
    elif token.startswith("margin"):
        gate = Gate(units=int(token[6:]))
    else:
        raise ValueError("Malformed purchase")
    result = Policy(NAMES[key], gate)
    if result.name != name or gate.units > MAX_PRICE:
        raise ValueError("Malformed policy")
    return result


def requirements(y, direct):
    """Minimum admissible width or integer price for each direct address."""
    if (
        y.ndim != 1
        or len(y) < K
        or len(y) > 65535
        or y.dtype != np.float64
        or not np.isfinite(y).all()
        or direct.shape != (K,)
        or direct.dtype.kind not in "ui"
        or direct.min() < 0
        or direct.max() >= len(y)
        or len(set(direct)) != K
    ):
        raise ValueError("Invalid targets")
    order = np.argsort(-y, kind="stable")
    inverse = np.empty(len(y), "i")
    inverse[order] = np.arange(1, len(y) + 1)
    ranks = inverse[direct]
    fixed = np.maximum(ranks, K)
    v = y[direct]
    sd = float(y.std())
    anchor = float(y[order[K - 1]])
    if not np.isfinite(sd):
        raise ValueError("Unbounded scores")
    # Binary search in the exact service comparison, including the price at equality.
    left = np.full(K, -1, np.int32)
    right = np.full(K, MAX_PRICE, np.int32)
    for _ in range(23):
        mid = np.maximum((left + right) // 2, 0)
        ok = v >= anchor - (mid / SCALE) * sd
        right = np.where(ok, mid, right)
        left = np.where(ok, left, mid)
    # The spread of standardized values is at most 2*sqrt(number of rows).
    if sd > 0 and np.any(v < anchor - (right / SCALE) * sd):
        raise ArithmeticError("Price ceiling reached")
    if np.any((right > 0) & (v >= anchor - ((right - 1) / SCALE) * sd)):
        raise ArithmeticError("Nonminimal price")
    return np.stack((np.where(ranks > CAP, OUT, fixed), np.where(ranks > CAP, OUT, right)))


def select_rates(rule, costs):
    if (
        costs.ndim != 3
        or costs.shape[1:] != (2, K)
        or not len(costs)
        or costs.dtype.kind not in "iu"
        or costs.min() < 0
        or costs.max() > OUT
    ):
        raise ValueError("One price per winner and policy required")
    for mode in range(2):
        c = costs[:, mode, :]
        worst = c.max(axis=1)
        price = max(
            int(np.sort(x)[ceil(len(x) * p) - 1])
            for x, p in zip((worst, c.ravel()), PORTIONS, strict=True)
        )
        ok = price < OUT
        if not ok:
            price = CAP if mode == 0 else MAX_PRICE
        gate = Gate(count=price) if mode == 0 else Gate(units=price)
        yield (
            Policy(rule, gate),
            dict(
                admissible=int(ok),
                ordered=int((worst <= price).sum()),
                retained=int((c <= price).sum()),
                omitted=int((c > price).sum()),
            ),
        )


def winners(totals):
    """One deterministic choice per comparison. No graded data enters the menu."""
    rows = {}
    for v in totals:
        policy = parse(v["method"])
        if policy in rows:
            raise ValueError("Repeated choice")
        a, b = float(v["exact"]), float(v["overlap"])
        t = float(v["seconds"])
        if not 0 <= a <= b <= 1 or not 0 < t < np.inf:
            raise ValueError("Invalid measurements")
        rows[policy] = (max(0.0, PORTIONS[0] - a) + max(0.0, PORTIONS[1] - b), t, policy.name)
    if not all(p in rows for p in CONTROLS):
        raise ValueError("Missing controls")
    return {f: min((p for p in rows if p.eligible(f)), key=rows.get) for f in FAMILIES}
