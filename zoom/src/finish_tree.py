"""Refine unresolved integer certificates by splitting one paragraph's set of windows.

Search heuristics can use floating point. The saved leaves can be checked with a
separate traversal using integer bounds and require no neural model or solver.
"""

from dataclasses import dataclass

import numpy as np

from .finish_certificate import Enclosure, candidate_points
from .finish_field import Catalog, Field, Menu


def slices(menus, low, high):
    result = []
    for m, i, j in zip(menus, low, high, strict=True):
        if not 0 <= i < j <= len(m.fee):
            raise ValueError("Check paragraph range")
        result.append(Menu(m.left[i:j], m.right[i:j], m.fee[i:j], m.cover[i:j], m.size))
    return result


def tighten(menus, budget, low, high):
    """Remove only choices too expensive even with every other paragraph at its minimum."""
    fee = [int(m.fee[i]) for m, i in zip(menus, low, strict=True)]
    left = budget - sum(fee)
    if left < 0:
        raise ValueError("Infeasible branch")
    return tuple(
        min(j, int(np.searchsorted(m.fee, cost + left, side="right")))
        for m, cost, j in zip(menus, fee, high, strict=True)
    )


def check_input(menus, budget):
    if not 1 <= len(menus) <= 2048 or not isinstance(budget, int) or not 0 <= budget <= 4096:
        raise ValueError("Invalid budget or paragraph count")
    for m in menus:
        if (
            not 1 <= len(m.fee) <= 100000
            or len(m.fee) != len(m.cover)
            or m.fee.ndim != 1
            or m.fee.dtype.kind not in "ui"
            or np.any(m.fee[1:] <= m.fee[:-1])
            or m.fee.min() < 0
            or m.cover.ndim != 1
            or not np.isfinite(m.cover).all()
            or m.cover.min() < 0
            or m.cover.max() > 1
        ):
            raise ValueError("Require strictly increasing integer costs")


def fork(low, high, index, cut):
    if (
        type(index) is not int
        or type(cut) is not int
        or not 0 <= index < len(low)
        or not low[index] < cut < high[index]
    ):
        raise ValueError("Nonpartition")
    bottom = (*high[:index], cut, *high[index + 1 :])
    top = (*low[:index], cut, *low[index + 1 :])
    return (low, bottom), (top, high)


def activations(menus, idx):
    return [float(m.cover[t]) for m, t in zip(menus, idx, strict=True)]


@dataclass(frozen=True)
class Result:
    plan: tuple
    lower: int
    upper: int
    competitor: int
    full: int
    scale: int
    leaves: int

    @property
    def exact(self):
        return self.competitor <= self.lower

    @property
    def gap(self):
        return max(self.competitor - self.lower, 0)


def signature(field, menus, choice):
    """Equality is sufficient for a tie, even when two windows have different sources."""
    from fractions import Fraction

    e = [Fraction(1), Fraction(0), Fraction(0), Fraction(0), Fraction(0)]
    base = Fraction(0)
    for w, r, a in zip(field.w, field.linear, activations(menus, choice), strict=True):
        x = Fraction(a)
        z = Fraction(float(w)) * x
        base += Fraction(float(r)) * x
        for i in range(4, 0, -1):
            e[i] += e[i - 1] * z
    return base, tuple(value for value, factor in zip(e[1:], field.root, strict=True) if factor)


def outcome(records, scale, field, menus):
    if not len(records):
        raise ValueError("Missing feasible leaf")
    best = max(range(len(records)), key=lambda i: records[i][1].lower)
    selected, status = records[best]
    outside = max(s.rival for _, s in records)
    winner = None
    for i, (other, s) in enumerate(records):
        if i != best:
            if s.upper > status.lower:
                if winner is None:
                    winner = signature(field, menus, selected)
                if signature(field, menus, other) == winner:
                    continue
            outside = max(outside, s.upper)
    return Result(selected, status.lower, status.upper, outside, status.full, scale, len(records))


def verify(field, menus, budget, tree, bits=40):
    """Validate all leaves and every partition in a preorder proof."""
    check_input(menus, budget)
    enc = Enclosure(field, bits)
    pending = [((0,) * len(menus), tuple(len(m.fee) for m in menus))]
    records = []
    for node in tree:
        if not pending or len(node) != 2:
            raise ValueError("Spare or invalid node")
        lo, high = pending.pop()
        hi = tighten(menus, budget, lo, high)
        if type(node[0]) is int:
            a, b = fork(lo, hi, *node)
            pending.extend([b, a])
        else:
            local, point = node
            if len(local) != len(menus) or any(type(a) is not int for a in local):
                raise ValueError("Check local choice")
            offers = slices(menus, lo, hi)
            status = enc.verify(offers, local, budget, [point])
            records.append((tuple(a + i for a, i in zip(local, lo, strict=True)), status))
    if pending:
        raise ValueError("Uncovered branches")
    return outcome(records, enc.unit, field, menus)


def search(field, menus, budget, leaves=128, bits=40, coarse=None, allowance=0):
    """Explore a compact partition. Never erase an unresolved leaf or its upper bound."""
    check_input(menus, budget)
    if type(leaves) is not int or leaves < 1 or type(allowance) is not int or allowance < 0:
        raise ValueError("Check search depth")
    enc = Enclosure(field, bits)
    pending = [((0,) * len(menus), tuple(len(m.fee) for m in menus))]
    records = []
    nodes = []
    lower = 0
    hint = tuple(map(int, coarse)) if coarse is not None else None
    if hint is not None:
        if (
            any(not 0 <= a < len(m.fee) for a, m in zip(hint, menus, strict=True))
            or sum(int(m.fee[a]) for a, m in zip(hint, menus, strict=True)) > budget
        ):
            raise ValueError("Infeasible first guess")
        lower = enc.interval(activations(menus, hint))[0]
    while pending:
        lo, high = pending.pop()
        hi = tighten(menus, budget, lo, high)
        menu = slices(menus, lo, hi)
        store = Catalog(menu)
        t = store.optimize(field, budget, 10, 0.00005)
        selected = tuple(map(int, t.selected[-1]))
        value = enc.interval(activations(menu, selected))[0]
        if (
            hint is not None
            and all(a <= j < b for j, a, b in zip(hint, lo, hi, strict=True))
            and value <= lower
        ):
            selected = tuple(j - a for j, a in zip(hint, lo, strict=True))
        global_plan = tuple(a + i for a, i in zip(selected, lo, strict=True))
        val = np.array(activations(menu, selected))
        points = [np.maximum(val, 2.0**-22), candidate_points(t)[0]]
        evidence = None
        point = None
        for x in points:
            proof = enc.verify(menu, selected, budget, [x])
            if evidence is None or proof.rival < evidence.rival:
                evidence, point = proof, x
            if evidence.rival <= max(lower, evidence.lower) + allowance:
                break
        if evidence.lower > lower:
            lower = evidence.lower
            hint = global_plan
        if (
            evidence.rival <= lower + allowance
            or len(records) + len(pending) + 2 > leaves
            or all(b == a + 1 for a, b in zip(lo, hi, strict=True))
        ):
            records.append((global_plan, evidence))
            nodes.append([list(selected), point.tolist()])
            continue
        # The linear maximizing plan identifies which unresolved alternative matters most.
        g = field.gradient(point)[1]
        linear = Field(field.w, g, np.zeros(4))
        alt = store.optimize(linear, budget, 1).selected[0]
        changes = np.abs(val - np.array(activations(menu, alt))) * g
        if changes.max() > 0.0:
            index = int(np.argmax(changes))
            cut = lo[index] + int((selected[index] + int(alt[index]) + 1) // 2)
        else:
            index = max(range(len(lo)), key=lambda i: hi[i] - lo[i])
            cut = (hi[index] + lo[index]) // 2
        a, b = fork(lo, hi, index, cut)
        pending.extend([b, a])
        nodes.append([index, cut])
    return nodes, outcome(records, enc.unit, field, menus)
