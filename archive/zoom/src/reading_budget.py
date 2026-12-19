"""Whole-paragraph budgets and a discounted priority for joint evidence."""

import numpy as np


def log_wait(cost, scale):
    x = np.asarray(cost, "d")
    if np.any(x <= 0) or not np.isfinite(x).all() or not (scale > 0 and np.isfinite(scale)):
        raise ValueError("Check positive finite word costs and patience")
    u = x / scale
    # Stable for both small and large inputs. log(exp(u)-1) = u + log(1-exp(-u)).
    return u + np.log(-np.expm1(-u))


def complete_order(log_weight, cost, scale=1024, temperature=1.0):
    a, c = np.asarray(log_weight, "d"), np.asarray(cost, "d")
    if (
        a.shape != c.shape
        or a.ndim < 1
        or a.shape[-1] < 1
        or not np.isfinite(a).all()
        or not (temperature > 0 and np.isfinite(temperature))
    ):
        raise ValueError("Check candidate scores")
    score = a / temperature - log_wait(c, scale)
    return np.argsort(-score, axis=-1, kind="stable")


def cumulative(words, hit, needed):
    c = np.asarray(words)
    h = np.asarray(hit)
    n = np.asarray(needed)
    if (
        c.ndim != 2
        or c.shape[1] < 1
        or c.shape != h.shape
        or len(c) != len(n)
        or n.ndim != 1
        or not all(np.issubdtype(x.dtype, np.integer) for x in (c, h, n))
        or np.any(c <= 0)
        or np.any(h < 0)
        or np.any(n <= 0)
        or np.any(n > 31)
        or np.any(h >= (np.ones(len(n), dtype="i8") << n)[:, None])
        or np.any(c > np.iinfo("i8").max // c.shape[1])
    ):
        raise ValueError("Expected positive word costs, valid bit masks and 1 to 31 references")
    exposed = np.bitwise_count(np.bitwise_or.accumulate(h, axis=1))
    first = np.column_stack([np.zeros(len(c), "i"), exposed])
    size = np.column_stack([np.zeros(len(c), "i8"), np.cumsum(c, axis=1, dtype="i8")])
    return size, first / n[:, None]


def audit(words, hit, needed, caps=(128, 256, 512, 1024, 2048, 4096), scale=1024):
    size, fraction = cumulative(words, hit, needed)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Check scale")
    q = len(size)
    row = np.arange(q)
    possible = fraction == 1
    full = possible.argmax(1)
    first = (fraction > 0).argmax(1)
    surv = np.exp(-size / scale)
    measured = dict(
        full=np.where(full > 0, surv[row, full], 0),
        fraction=(surv[:, 1:] * np.diff(fraction, axis=1)).sum(1),
        any=np.where(first > 0, surv[row, first], 0),
        words=(surv[:, 1:] * np.diff(size, axis=1)).sum(1),
        shown=surv[:, 1:].sum(1),
        empty=1 - surv[:, 1],
    )
    fixed = {}
    for b in caps:
        if not isinstance(b, (int, np.integer)) or b < 0:
            raise ValueError("Use a nonnegative integer cap")
        k = (size[:, 1:] <= b).sum(1)
        seen = fraction[row, k]
        fixed[b] = dict(
            full=(seen == 1),
            fraction=seen,
            any=(seen > 0),
            words=size[row, k],
            shown=k,
            empty=(k == 0),
        )
    return fixed, measured, (size, fraction)
