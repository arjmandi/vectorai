"""Independent, deliberately exhaustive NumPy reconstruction of interval decisions."""

import numpy as np

from .grove_code import scores
from .guten import check
from .willow import END, START

GUARD = 1e-10


def enclose(squared):
    r = np.sqrt(squared).astype("f2")
    upper = np.where(r.astype("d") ** 2 < squared, np.nextafter(r, np.float16(np.inf)), r)
    lower = np.maximum(np.float16(0), np.nextafter(upper, np.float16(-np.inf)))
    lo, hi = lower.astype("d"), upper.astype("d")
    check((lo**2 <= squared).all() and (hi**2 >= squared).all())
    check((squared[hi > 0] > lo[hi > 0] ** 2).all())
    return lo, hi


def intervals(x, q, a):
    # All products of two half-precision coordinates are exact here. The
    # estimate times query and the inner-product oracle use binary64.
    target = x.astype("d")
    y = a.astype("d")
    bottom, u = enclose(((target - y) ** 2).sum(-1))
    value = scores(y, q)
    z = (q * q).sum(-1)[:, None, None]
    distance = u * np.sqrt(z) + GUARD
    ball = (value - distance, value + distance)
    aa = (y * y).sum(-1)
    w = (target * target).sum(-1).astype("f").astype("d")
    t = np.clip(np.divide(value, aa, out=np.zeros_like(value), where=aa > 0), -2, 2)
    # Write out the projection residual instead of reusing the three dot products.
    residual = q[:, None, None, :] - t[..., None] * y
    radius = np.sqrt((residual**2).sum(-1) + GUARD) * u + GUARD
    first = 0.5 * t * (w - aa)
    b = 0.5 * t * bottom * bottom
    c = 0.5 * t * u * u
    uncertainty = np.abs(t) * 1e-7
    cap = (
        np.maximum(ball[0], value + first - np.maximum(b, c) - uncertainty - radius),
        np.minimum(ball[1], value + first - np.minimum(b, c) + uncertainty + radius),
    )
    return dict(ball=ball, cap=cap), value


def certificate(book, x, q):
    check(q.dtype == np.float64 and x.dtype == np.float16)
    exact = scores(x, q)
    winners = exact.argmax(2)
    bounds = {s: (np.full_like(exact, -4.0), np.full_like(exact, 4.0)) for s in ("ball", "cap")}
    live = {s: np.ones_like(exact, bool) for s in bounds}
    depth = {s: np.zeros_like(exact, dtype="u1") for s in bounds}
    rows = []
    for d in range(START, END + 1):
        a = book.reconstruction(x, d)
        v, guess = intervals(x, q, a)
        for tag, (lower, upper) in bounds.items():
            np.maximum(lower, v[tag][0], out=lower)
            np.minimum(upper, v[tag][1], out=upper)
            check((lower <= exact).all() and (upper >= exact).all())
            eligible = live[tag]
            pending = eligible.sum(2, keepdims=True) > 1
            paid = eligible & pending
            depth[tag][paid] = d
            cut = np.where(eligible, lower, -np.inf).max(2, keepdims=True)
            eligible &= upper >= cut
            check(np.take_along_axis(eligible, winners[..., None], 2).all())
            n = eligible.sum(2)
            rows.append(
                dict(
                    bound=tag,
                    level=d,
                    sites=winners.size,
                    seen=int(paid.sum()),
                    settled=int((n == 1).sum()),
                    remain=int(n[n > 1].sum()),
                    same=int((guess.argmax(2) == winners).sum()),
                    squared=float(((guess - exact) ** 2).sum()),
                )
            )
        check((~live["cap"] | live["ball"]).all())
    for tag, a in live.items():
        depth[tag][a & (a.sum(2, keepdims=True) > 1)] = END + 1
    return winners, depth, rows
