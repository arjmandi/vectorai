"""Reprice fixed mixtures on every replicated queue, in both directions."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from .guten import check
from .native import extension

EPS = (0.0, 0.01)
BILLS = (1472, 1504, 1535)
PANEL = 2048
VERIFY = (0, 488, 7055, 10000)
BLOCK = 12
GAP = 1e-7
MARGIN = 2e-9


def costs(counts):
    n = counts[:, 0].astype(int)
    return np.column_stack(
        [np.broadcast_to(EPS, (len(n), 2)), 2 * (n[:, None] * BILLS // PANEL) / n[:, None]]
    )


def linear(gap, cost, cap, reverse):
    """Independent full SciPy solve and extraction of dual prices."""
    n = len(cost)
    c = np.array(cost, dtype=float)
    a = -gap.T
    eq = np.ones(n)
    bound = np.full(4, cap, dtype=float)
    if reverse:
        a = np.vstack([np.column_stack([a, -np.ones(4)]), np.r_[c, 0.0]])
        bound = np.r_[np.zeros(4), cap]
        eq = np.r_[eq, 0.0]
        c = np.r_[np.zeros(n), 1.0]
    result = linprog(
        c,
        A_ub=a,
        b_ub=bound,
        A_eq=eq[None],
        b_eq=[1.0],
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
    )
    check(result.success, str(result.message))
    w = np.maximum(result.x[:n], 0.0)
    w /= w.sum()
    inds = np.flatnonzero(w)
    check(len(inds) <= 6)
    row = np.zeros(24)
    row[:6] = -1
    row[: len(inds)] = inds
    row[6 : 6 + len(inds)] = w[inds]
    mult = np.maximum(-result.ineqlin.marginals[:4], 0.0)
    if reverse:
        mult /= max(1.0, mult.sum())
    factor = min(0.0, result.ineqlin.marginals[4]) if reverse else -1.0
    intercept = float(np.min(-cost * factor - gap @ mult))
    row[12:18] = np.r_[intercept, mult, factor if reverse else 0.0]
    row[18] = intercept + (factor * cap if reverse else -mult.sum() * cap)
    miss = max(0.0, -(w @ gap).min())
    bill = w @ cost
    row[19] = miss if reverse else bill
    row[20] = max(0.0, (bill if reverse else miss) - cap)
    row[21:] = [result.nit, 0, 2]
    check(abs(row[19] - result.fun) < GAP)
    return row


def verify(gap, cost, cap, rows):
    """Rebuild the primal from at most six columns. Check the dual on every column."""
    draws, programs = cap.shape
    check(rows.shape == (draws, programs, 24) and np.isfinite(rows).all())
    reverse = np.arange(programs) >= len(EPS)
    j = rows[:, :, :6].astype(int)
    w = rows[:, :, 6:12]
    check(np.array_equal(rows[:, :, :6], j) and (j >= -1).all() and (j < len(cost)).all())
    check((w >= 0).all() and not np.any(w[j < 0]))
    check(np.max(np.abs(w.sum(2) - 1)) <= 1e-12)
    achieved = (w[:, :, :, None] * gap[np.arange(draws)[:, None, None], j]).sum(2)
    miss = np.maximum(0.0, -achieved.min(2))
    bill = (w * cost[j]).sum(2)
    primal = np.where(reverse, miss, bill)
    violation = np.maximum(0.0, np.where(reverse, bill, miss) - cap)
    check(violation.max() < MARGIN and np.max(np.abs(rows[:, :, 19] - primal)) < 1e-10)
    check(np.max(np.abs(rows[:, :, 20] - violation)) < 1e-10)
    intercept = rows[:, :, 12]
    mult = rows[:, :, 13:17]
    scale = rows[:, :, 17]
    check((mult >= 0).all() and np.all(scale <= 0) and np.all(scale[:, ~reverse] == 0))
    check((mult[:, reverse].sum(2) <= 1 + 1e-12).all())
    dual = intercept + np.where(reverse, scale, -mult.sum(2)) * cap
    check(np.max(np.abs(dual - rows[:, :, 18])) < 1e-10)
    check(np.max(np.abs(dual - primal)) < GAP)
    # A matrix product uses a different summation order from the native search.
    signed = np.where(reverse, scale, -1.0)
    worst = np.empty_like(dual)
    for begin in range(0, len(cost), 16384):
        tail = slice(begin, begin + 16384)
        values = gap[:, tail] @ mult.transpose(0, 2, 1)
        values += cost[None, tail, None] * signed[:, None]
        best = values.max(1) + intercept
        worst[:] = np.maximum(best, worst) if begin else best
    check(np.max(worst) < MARGIN and np.min(worst) > -GAP)
    return worst


def price(gap, cost, ref, cap, independent=()):
    check(gap.shape == (len(cap), len(cost), 4) and cap.shape[1] >= len(EPS))
    check(np.isfinite(gap).all() and np.isfinite(cap).all() and np.isfinite(cost).all())
    check((cost >= 0).all() and np.min(cost) == 0 and np.min(cap) >= 0)
    check(0 <= ref < len(cost) and (gap[:, ref] == 0).all())
    rows = extension("sundew").price(gap, cost, ref, cap, len(EPS))
    for i, k in zip(*np.where(rows[:, :, 23] == 0), strict=True):
        rows[i, k] = linear(gap[i], cost, cap[i, k], k >= len(EPS))
    worst = verify(gap, cost, cap, rows)
    checks = []
    for i in independent:
        for j in range(cap.shape[1]):
            control = linear(gap[i], cost, cap[i, j], j >= len(EPS))
            delta = abs(control[19] - rows[i, j, 19])
            check(delta < GAP and control[20] < MARGIN and abs(control[18] - control[19]) < GAP)
            checks.append((i, j, control[19], delta))
    return rows, worst, checks


@dataclass
class Panel:
    keep: np.ndarray
    raw: np.ndarray
    cost: np.ndarray
    ref: int

    @classmethod
    def from_all(cls, board, limit, ref):
        cost = board[:, 0, 6] / limit[0, 0]
        check(np.array_equal(board[:, :, 6], cost[:, None] * limit[:, 0]))
        check(np.array_equal(cost, cost.astype(int)) and cost[ref] == 8)
        keep = []
        for i in np.unique(cost):
            j = np.flatnonzero(cost == i)
            b = np.ascontiguousarray(board[j, :, :4])
            v = b.reshape(len(j), -1).view("V" + str(b.itemsize * 4 * len(limit))).ravel()
            _, idx, back = np.unique(v, return_index=True, return_inverse=True)
            check(np.array_equal(b, b[idx[back.ravel()]]))
            keep.extend(j[idx])
        keep = np.sort(keep)
        raw = np.ascontiguousarray(board[keep, :, :4])
        z = np.flatnonzero((cost[keep] == 8) & np.all(raw == board[ref, :, :4], axis=(1, 2)))
        check(len(z) >= 1)
        return cls(keep, raw, cost[keep], int(z[0]))

    def run(self, w, counts):
        valid = np.all(counts > 0, axis=1)
        ids = np.flatnonzero(valid)
        out = np.zeros((len(w), len(EPS) + len(BILLS), 24))
        audit = np.zeros(out.shape[:2])
        tests = []
        caps = costs(counts)
        flat = self.raw.transpose(1, 0, 2).copy().reshape(w.shape[1], -1)
        for offset in range(0, len(ids), BLOCK):
            indices = ids[offset : offset + BLOCK]
            q = (w[indices] @ flat).reshape(len(indices), len(self.raw), 4)
            q /= counts[indices, None, :]
            q -= q[:, self.ref : self.ref + 1].copy()
            selection = [i for i, k in enumerate(indices) if k in VERIFY]
            rows, residual, checked = price(q, self.cost, self.ref, caps[indices], selection)
            tests.extend((indices[i], j, x, d) for i, j, x, d in checked)
            pos = rows[:, :, :6].astype(int)
            rows[:, :, :6] = np.where(pos >= 0, self.keep[pos], -1)
            out[indices] = rows
            audit[indices] = residual
            if offset % (BLOCK * 50) == 0:
                print(
                    "priced",
                    offset + len(indices),
                    len(ids),
                    int((out[:, :, 23] == 2).sum()),
                    flush=True,
                )
        return dict(
            programs=out,
            valid=valid,
            check=np.array(tests),
            residual=audit,
            keep=self.keep,
            limits=caps,
            counts=counts.astype(int),
        )
