"""Conditioned upper bounds for every decision above a target score.

The usual solver can discard every display worse than its own best. That
discard is too aggressive when another level may require a runner-up.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Reserve:
    forced: np.ndarray
    plans: np.ndarray
    scores: np.ndarray
    visits: int
    paths: int
    leaves: int
    prunes: int
    locks: int
    residual: float
    capped: int

    @property
    def upper(self):
        return float(self.forced.max())


def envelope(
    t,
    w,
    cap,
    lock,
    threshold,
    *,
    steps=257,
    peak=None,
    tol=1.0e-7,
    relative=0.01,
    ceil=np.inf,
    revise=False,
):
    """For every forced choice return an upper bound clipped below at threshold.

    Each branch carries forward the whole 2-by-n conditional upper matrix. A
    parent's estimates remain valid for both of its descendants. Use disjoint
    terminal leaves, plus the same floor for any discarded candidate.
    """
    cap = int(cap)
    z = t.tighten(t.lock(lock), cap)
    w = t.weight(w)
    if (
        steps < 1
        or int(steps) != steps
        or relative < 0
        or relative > 1
        or tol < 0
        or not np.isfinite(10.0 * threshold + tol + relative)
        or np.isnan(ceil)
    ):
        raise ValueError("Check clipping controls")
    visits = paths = leaves = prunes = locks = capped = 0
    if peak is None:
        opt, _ = t.linear(np.eye(t.d), cap, z)
        peak = opt[:, 0]
        paths += t.d
    peak = np.asarray(peak)
    if peak.shape != (t.d,) or not np.isfinite(peak).all() or (peak < 0).any():
        raise ValueError("Check peak")
    padding = 1.0e-11 * max(1.0, w.sum())
    record = np.full((2, t.n), threshold, float)
    start = z == 1
    best = float(t.value(start, w))
    view = start
    plans = [start]
    scores = [best]
    remaining = 0.0
    # An unvisited sibling can use its parent's matrix under the new locks.
    stack = [(z, np.full((2, t.n), ceil, float))]
    while stack:
        z, parent = stack.pop()
        # The least upper bound over any required choices also applies to every other decision.
        mask = z != 0
        limit = parent.max()
        if mask.any():
            limit = min(limit, parent[(z[mask] > 0).astype(int), mask].min())
        if limit <= threshold:
            prunes += 1
            continue
        if visits >= steps:
            if not np.isfinite(limit):
                raise ArithmeticError("Unbounded unfinished root")
            force = np.minimum(parent, limit)
            force[0, z == 1] = force[1, z == -1] = -np.inf
            np.maximum(record, force, out=record)
            remaining = max(remaining, limit)
            capped += 1
            continue
        low = t.gains(z == 1)
        high = np.maximum(low, np.minimum(peak, t.gains(z != -1)))
        if revise and mask.any() and (z == 0).any():
            obs = (w > 0) & (high - low > 1.0e-7)
            if obs.any():
                upper, _ = t.linear(np.eye(t.d)[obs], cap, z)
                paths += len(upper)
                high[obs] = np.maximum(low[obs], np.minimum(high[obs], upper[:, 0]))
        rate = t.secant(low, high, w)
        base = float(t.fractions(low) @ w - rate @ low)
        raw, plan = t.sensitivity(rate, cap, z)
        visits += 1
        paths += 1
        force = np.minimum(raw + base, parent)
        limit = min(limit, float(force.max(axis=0).min()))
        np.minimum(force, limit, out=force)
        if limit <= threshold:
            prunes += 1
            continue
        g = t.gains(plan)
        value = float(t.fractions(g) @ w)
        if limit + 5.0e-9 * max(1.0, w.sum()) < value:
            raise ArithmeticError("Upper bound invalid")
        if value > best:
            best, view = value, plan
        if value > threshold:
            plans.append(plan)
            scores.append(value)
        must = (z == 0) & (force[0] < threshold - padding)
        gone = (z == 0) & (force[1] < threshold - padding)
        if (must | gone).any():
            locks += int((must | gone).sum())
            if (must & gone).any():
                prunes += 1
                continue
            new = z.copy()
            new[must] = 1
            new[gone] = -1
            if t.cost[new == 1].sum() > cap:
                prunes += 1
                continue
            stack.append((t.tighten(new, cap), force))
        elif (
            float(raw.max()) + base - value <= tol + relative * (limit - threshold)
            or not (z == 0).any()
        ):
            # The witness may be suboptimal. Keep the entire upper matrix.
            np.maximum(record, force, out=record)
            leaves += 1
            remaining = max(remaining, limit)
        else:
            i = t.split(z, w, low, high, g)
            for bit in (-1, 1):
                child = z.copy()
                child[i] = bit
                stack.append((t.tighten(child, cap), force))
    if best > max(scores):
        plans.append(view)
        scores.append(best)
    if best > record.max() + 1.0e-8 * max(1.0, w.sum()):
        raise ArithmeticError("A feasible solution was discarded")
    return Reserve(
        record,
        np.stack(plans),
        np.asarray(scores),
        visits,
        paths,
        leaves,
        prunes,
        locks,
        max(0.0, max(remaining, threshold) - best),
        capped,
    )
