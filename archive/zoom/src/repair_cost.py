"""Minimum cost of reproducing an exact winning address under a fixed aggregation rule."""

from dataclasses import dataclass

import numpy as np


def winner(z, tie, select):
    chosen = z[np.arange(len(z)), select]
    return np.lexsort((tie, -chosen))[0]


def minimum(scores, correct, costs, tie):
    """Choose one version per competing answer, accepted if the winner has the target address.

    Early tie order wins. Costs are nonnegative integers. Return None if no choice
    succeeds. Rows can have several versions at the same score or source address.
    """
    s, c, t, b = map(np.asarray, (scores, costs, tie, correct))
    if (
        s.ndim != 2
        or c.shape != s.shape
        or not s.size
        or b.shape != s.shape
        or b.dtype != bool
        or c.dtype.kind not in "iu"
        or c.min() < 0
        or t.shape != (len(s),)
        or t.dtype.kind not in "iu"
        or len(set(t.tolist())) != len(t)
        or not np.isfinite(s).all()
    ):
        raise ValueError("Check alternatives, address mask, prices and strict tie order")
    n, m = s.shape
    # From weakest priority to strongest. Other rows can use any previous version.
    order = sorted(
        ((i, k) for i in range(n) for k in range(m)), key=lambda p: (s[p], -int(t[p[0]]))
    )
    spent = 0
    missing = n
    floor = [None] * n
    best = None
    for j, (i, k) in enumerate(order):
        q = int(c[i, k])
        if b[i, k] and missing == int(floor[i] is None):
            price = q + spent - (floor[i] or 0)
            if best is None or price < best[0]:
                best = price, j
        if floor[i] is None or floor[i] > q:
            missing -= int(floor[i] is None)
            spent += q - (floor[i] or 0)
            floor[i] = q
    if best is None:
        return None
    price, last = best
    pick = np.full(n, -1, "i")
    for i, k in order[:last]:
        if pick[i] < 0 or c[i, k] < c[i, pick[i]]:
            pick[i] = k
    i, k = order[last]
    pick[i] = k
    if (
        pick.min() < 0
        or sum(int(c[r, v]) for r, v in enumerate(pick)) != price
        or winner(s, t, pick) != i
    ):
        raise ArithmeticError("Impossible repair witness")
    return price, pick


@dataclass(frozen=True)
class Gate:
    kind: str
    threshold: float = 0.0
    gap: float = 0.0

    def repair(self, raw):
        if raw.ndim != 2 or raw.shape[1] != 6 or not np.isfinite(raw).all() or self.gap < 0:
            raise ValueError("Expected finite ranked answers")
        if self.kind == "always":
            return np.ones(len(raw), bool)
        if self.kind == "never":
            return np.zeros(len(raw), bool)
        if self.kind not in ("gap", "strength", "magnitude"):
            raise ValueError("Invalid rule")
        strength = raw[:, 3] - 0.5 * raw[:, 4]
        ok = raw[:, 5] >= self.gap
        if self.kind == "strength":
            ok &= strength >= self.threshold
        elif self.kind == "magnitude":
            ok &= abs(strength) >= self.threshold
        return ~ok


def options():
    yield Gate("never")
    yield Gate("always")
    for gap in (0.0, 0.5, 1.0, 2.0, 4.0):
        if gap:
            yield Gate("gap", gap=gap)
        for t in (-4.0, 0.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 20.0):
            yield Gate("strength", t, gap)
            if t > 0:
                yield Gate("magnitude", t, gap)


def estimate(raw, depth, lens, padding, rule):
    """Rows in the original call order. Reopening retains the parent batch's padded width."""
    if (
        depth < 1
        or depth > 12
        or lens.shape != padding.shape
        or lens.shape != (len(raw),)
        or np.any((padding < lens) | (lens < 1))
    ):
        raise ValueError("Check purchased token counts")
    act = rule.repair(raw)
    mac = 12 * padding.astype("d") + 2 * padding.astype("d") ** 2 / 384
    return act, dict(
        teacher=int(act.sum()),
        new_tokens=int(lens[act].sum()),
        new_padded=int(padding[act].sum()),
        work=depth / 12 + mac[act].sum() / mac.sum(),
        raw=depth / 12 + lens[act].sum() / lens.sum(),
    )
