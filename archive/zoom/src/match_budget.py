"""Head budgets and exact grouping. All units are physical cache positions, before padding."""

import json
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .folio_data import BASE, digest

PROFILE = BASE / "optimized_agnostic.json"
PROFILE_HASH = "89cfc50cd9c708759ecb44c0ed7c2db3883fabe48f9e4ccca20c0011adf53762"


def schedule(path=PROFILE):
    raw = path.read_bytes()
    if digest(raw) != PROFILE_HASH:
        raise ValueError("Check Qwen3-4B allocation file")
    items = json.loads(raw, parse_float=Fraction)
    order = [f"L{i}H{j}" for i in range(36) for j in range(8)]
    if set(items) != set(order) or min(items.values()) <= 0 or abs(sum(items.values()) - 1) > 1e-12:
        raise ValueError("Unexpected published proportions")
    return [items[k] for k in order]


def quotas(weights, total):
    if not weights or total < 1 or min(weights) < 0 or sum(weights) <= 0:
        raise ValueError("Check attainable quotas")
    values = [Fraction(x) for x in weights]
    s = sum(values)
    exact = [v * total / s for v in values]
    m = [int(x) for x in exact]
    rest = total - sum(m)
    order = sorted(range(len(m)), key=lambda i: (m[i] - exact[i], i))
    for j in order[:rest]:
        m[j] += 1
    if sum(m) != total:
        raise ArithmeticError("Lost slots")
    return m


def allocation(energy, total, minimum):
    """Energy per head in descending priority order. Its width is also the cap per head."""
    s = np.asarray(energy, dtype=float)
    if (
        s.ndim != 2
        or minimum < 0
        or min(s.shape) < 1
        or minimum > s.shape[1]
        or not np.isfinite(s).all()
    ):
        raise ValueError("Invalid energies")
    if s.min() < 0 or np.any(np.diff(s, axis=1) > 0) or not minimum * s.shape[0] <= total <= s.size:
        raise ValueError("Check descending order, target or limits")
    pending = s[:, minimum:]
    rest = total - minimum * len(s)
    n = np.full(len(s), minimum, dtype=int)
    if rest:
        order = np.argsort(-pending.ravel(), kind="stable")[:rest]
        n += np.bincount(order // pending.shape[1], minlength=len(s))
    if n.sum() != total or n.max() > s.shape[1]:
        raise ArithmeticError("Bad allocation")
    return n.tolist()


@dataclass(frozen=True)
class Group:
    heads: tuple
    width: int

    @property
    def slots(self):
        return len(self.heads) * self.width


def partition(sizes, fee):
    """Fewest groups break objective ties. Equal lengths are sorted by original index."""
    if not sizes or min(sizes) < 1 or fee < 0 or not np.isfinite(fee):
        raise ValueError("Expect positive sizes and a nonnegative fee")
    order = sorted(range(len(sizes)), key=lambda i: (sizes[i], i))
    m = [int(sizes[j]) for j in order]
    best = [(0, 0, -1)]
    for j in range(1, len(m) + 1):
        best.append(
            min((best[i][0] + (j - i) * m[j - 1] + fee, best[i][1] + 1, i) for i in range(j))
        )
    result = []
    j = len(m)
    while j:
        i = best[j][2]
        result.append(Group(tuple(order[i:j]), m[j - 1]))
        j = i
    return tuple(reversed(result))


def audit(sizes, fee, boundary=24):
    if sizes.ndim != 2 or min(sizes.shape) < 1 or boundary < 0:
        raise ValueError("Expect integer length per layer and head")
    costs = []
    groups = []
    for i, layer in enumerate(sizes):
        widths = (layer + boundary).tolist()
        items = partition(widths, fee)
        cost = sum(z.slots for z in items)
        groups.extend(items)
        costs.append(
            dict(
                layer=i,
                fee=fee,
                smallest=min(widths),
                largest=max(widths),
                useful=sum(widths),
                slots=cost,
                calls=len(items),
                max_group=max(len(z.heads) for z in items),
            )
        )
    return costs


def public_budget(size):
    return np.array(quotas(schedule(), 288 * size), dtype=int).reshape(36, 8)
