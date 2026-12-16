"""Model bounds on the value of knowing which first passages mattered (§502)."""

import numpy as np

from .rooted_law import ALPHA, elementary, left, take


def charged(w, b, c):
    """Charge winners in the order supplied. Every earlier slot is now at its reserve."""
    a = left(np.broadcast_to(b, w.shape))
    d = [x[..., ::-1] for x in left(w[..., ::-1])]
    result = np.zeros_like(w)
    for i in range(4):
        for j in range(4 - i):
            result += c[..., i + j + 1, None] * a[i] * d[j]
    return (w - b) * result


def one_exchange(top, delta):
    """States with the identical winning set may simultaneously avoid every charge."""
    if top.ndim != 3 or delta.shape != top.shape[:2] or np.any(delta < -1e-10):
        raise ValueError("Check state rewards")
    order = np.sort(top, axis=-1)
    same = np.all(order[:, :, None, :] == order[:, None, :, :], axis=-1)
    saved = np.einsum("nij,nj->ni", same, delta)
    return delta.sum(1) - saved.max(1)


def allocate(pos, charge, d):
    n, m, r = pos.shape
    if charge.shape != (n, m, r) or np.any((pos < 0) | (pos >= d)):
        raise ValueError("Check charge addresses")
    ids = pos + np.arange(n)[:, None, None] * d
    return np.bincount(ids.ravel(), weights=charge.ravel(), minlength=n * d).reshape(n, d)


def top_sum(x, r):
    return np.partition(x, x.shape[1] - r, axis=1)[:, -r:].sum(1)


def bounds(law, order):
    """Lower and upper limits on value of feedback relative to *the best* blind order."""
    n, m, d = law.w.shape
    if (
        order.ndim != 2
        or len(order) != n
        or order.dtype.kind not in "ui"
        or np.any((order < 0) | (order >= d))
        or not 1 <= order.shape[1] < d
        or np.any(np.diff(np.sort(order, axis=1), axis=1) == 0)
    ):
        raise ValueError("Check blind order")
    r = order.shape[1]
    pos = law.given[:, :, :r]
    top = take(law.w, pos)
    reserve = take(law.w, law.given[:, :, r : r + 1])
    opt, frac = law.scores(pos)
    now, ack = law.scores(order)
    cap = (opt - now + ALPHA * (frac - ack)).sum(1)
    other = pos.copy()
    other[:, :, -1] = law.given[:, :, r]
    next_score, next_part = law.scores(other)
    swap = one_exchange(pos, opt - next_score + ALPHA * (frac - next_part))
    # Singleton rewards are additive. Keep them exact even on nonwinning addresses.
    high = law.c.copy()
    high[:, :, 1] = 0.0
    baseline = (elementary(np.broadcast_to(reserve, top.shape)) * high).sum(2)
    first = charged(top, reserve, high)
    last = charged(top[:, :, ::-1], reserve, high)[:, :, ::-1]
    singles = law.c[:, :, 1] * top.sum(2)
    gap = opt - baseline - singles
    err = np.maximum(np.abs(gap - first.sum(2)), np.abs(gap - last.sum(2))).max(1)
    if np.max(err) > 1e-10 or np.min(first) < 0 or np.min(last) < 0:
        raise ArithmeticError("Unbalanced charges")
    values = allocate(pos, first, d)
    reverse = allocate(pos, last, d)
    q = ALPHA * law.point.sum(1) + np.einsum("ni,nij->nj", law.c[:, :, 1], law.w)
    target = ALPHA * frac.sum(1) + (gap + singles).sum(1)
    prices = np.stack(
        [target - top_sum(g + q, r) for g in (values, reverse, (values + reverse) * 0.5)], axis=1
    )
    conflict = prices.max(1)
    low = np.maximum.reduce([conflict, swap, np.zeros(n)])
    if not np.isfinite(low + cap).all() or np.any(low > cap + 1e-10):
        raise ArithmeticError("Blind utility beat the upper bound")
    return dict(
        model_complete=now.sum(1),
        model_fraction=ack.sum(1) + law.first,
        best_complete=opt.sum(1),
        best_fraction=frac.sum(1) + law.first,
        swap=swap.clip(min=0),
        slots=conflict.clip(min=0),
        lower=low,
        upper=cap.clip(min=0),
        balance=err,
    )
