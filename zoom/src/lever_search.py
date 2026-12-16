"""Propose a feasible lottery for each hindsight control. Replay all prices independently."""

from fractions import Fraction

import numpy as np

from .beacon import require
from .channel import pack_policy
from .lever import CASES, NAMES, issued
from .menu_bound import Problem
from .menu_search import solve
from .sweep import UNIT, F
from .sweep_search import restricted


def best_open(t, q):
    # At any positive depth, the decision to enter compares its final value with depth zero.
    delta = np.diff(np.minimum(q[:, :1], q), axis=1)
    sums = np.bincount(t.cut.ravel(), weights=delta.ravel(), minlength=t.width + 1)
    prices = np.cumsum(sums[:0:-1])[::-1]
    b = int(prices.argmin())
    k = (t.cut > b).sum(1)
    depth = np.where(q[np.arange(t.n), k] < q[:, 0], k, 0)
    return float(prices[b] + q[:, 0].sum()), depth, -1, -1, b


def best_stop(t, q):
    where = 1 + np.argmin(q[:, 1:], axis=1)
    delta = q[np.arange(t.n), where] - q[:, 0]
    values = []
    for g, groups in enumerate(t.start.T):
        sums = np.cumsum(np.bincount(groups + 1, weights=delta))
        opening = int(sums.argmin())
        values.append((float(sums[opening]), g, opening))
    advantage, gate, op = min(values)
    depth = np.where(t.start[:, gate] < op, where, 0)
    return float(q[:, 0].sum() + advantage), depth, gate, op, -1


class Pricing:
    def __init__(self, data, mode, kind):
        require((mode, kind) in CASES, "Bad controls")
        self.mode = mode
        self.kind = kind
        self.data = data
        self.values = [t.grade / F for t in data]
        self.masks = [t.eligible(mode) for t in data]
        self.rows = np.arange(data[0].n)

    def plan(self, idx, mu):
        t = self.data[idx]
        gain = self.values[idx] @ np.asarray(mu, float)
        masks = self.masks[idx]
        terminal = np.zeros((t.n, 9), np.uint8)
        q = np.empty_like(gain)
        q[:, 0] = -gain[:, 0]
        if self.mode == "direct":
            terminal[:, 1:] = np.log2(masks).astype(np.uint8)
        elif self.mode in ("any", "keep"):
            keep = int(self.mode == "keep")
            prev = 1 - keep
            for k in range(1, 9):
                prev = np.where(gain[:, k] > gain[self.rows, prev], k, prev)
                terminal[:, k] = prev
        else:
            legal = (masks[:, :, None] & (1 << np.arange(9, dtype=np.uint16))) != 0
            terminal[:, 1:] = np.where(legal, gain[:, None, :], -np.inf).argmax(2)
        q[:, 1:] = np.arange(1, 9) - gain[self.rows[:, None], terminal[:, 1:]]
        if self.kind == "opening":
            price, depth, g, op, b = best_open(t, q)
        elif self.kind == "stopping":
            price, depth, g, op, b = best_stop(t, q)
        else:
            depth = q.argmin(1)
            g = op = b = -1
            price = float(q[self.rows, depth].sum())
        a = dict(
            profile=idx,
            gate=g,
            opening=op,
            fee=b,
            depth=depth.astype(np.uint8),
            terminal=terminal[self.rows, depth],
        )
        return price, a


def generate(data, counts, mode, kind, limit=200):
    pricing = Pricing(data, mode, kind)
    n = counts[0]
    budget = tuple(v * F for v in counts)
    columns = [[8 * n * UNIT, 0, 0, 0, 0]]
    actions = [None]
    found = {tuple(columns[0])}
    logs = []
    for step in range(limit):
        top, mu = restricted(columns, budget)
        deduction = float(mu @ np.asarray(budget, float)) / UNIT
        best = 8 * n
        before = len(columns)
        for idx, t in enumerate(data):
            price, act = pricing.plan(idx, mu)
            best = min(best, price)
            if price > top + deduction + 1e-7:
                continue
            row = issued(t, mode, kind, act)
            actual = (row[0] + mu @ np.array(row[1:], float)) / UNIT
            require(abs(price - actual) < 1e-6 * (1 + abs(price)), "Inconsistent search price")
            if tuple(row) not in found:
                found.add(tuple(row))
                columns.append(row)
                actions.append(act)
        lower = best - deduction
        logs.append(
            dict(
                mode=mode,
                kind=kind,
                iteration=step,
                columns=before,
                feasible=top / n,
                proposed=lower / n,
                **dict(zip(NAMES, mu, strict=True)),
            )
        )
        if len(columns) == before or top - lower <= 1e-8:
            break
    else:
        raise ArithmeticError("Search not converged")
    task = Problem([columns], budget)
    cert, y, p = solve(task, unit=UNIT)
    if not cert.exact:
        from .channel_polish import optimize

        cert, y, p, _ = optimize(task, y)
    require(cert.exact, "Restricted mixture not exact")
    take = []
    mix = {}
    for j, w in sorted(y[0].items()):
        mix[len(take)] = Fraction(w)
        act = actions[j]
        if act is not None:
            act = {**act, "depth": act["depth"].tolist(), "terminal": act["terminal"].tolist()}
        take.append(act)
    return dict(mode=mode, kind=kind, actions=take, **pack_policy([mix], p)), logs
