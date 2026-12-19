"""Independent fixed controls and checks of actual projection stopping decisions."""

from math import factorial

import numpy as np

from .native import extension
from .orient import (
    DIM,
    GUARD,
    RANK,
    Packet,
    angles,
    checked,
    interval,
    nodes,
    ordered,
    score,
    stop,
    validate,
)
from .portrait import ensure

SAMPLES = ("unit8", "raw7", "raw8")
MODELS = ("adaptive", "fixed", "diagonal", "extended", "series7", *SAMPLES, "uniform", "learned")


def design(c, kind):
    if kind == "adaptive" or kind == "fixed":
        return c.projector().export()
    if kind == "extended":
        return c.projector(32, 12).export()
    if kind == "diagonal":
        return c.projector().export(False)
    if kind == "series7":
        return np.r_[c.r, c.moments(7).ravel()]
    if kind in ("uniform", "learned"):
        return c.full([float(kind == "learned")])[0]
    ensure(kind in SAMPLES)
    k = int(kind[-1])
    v = nodes(k)
    a = 2 * np.cos(np.arange(k)[:, None] * angles(k)) / k
    a[0] *= 0.5
    if kind == "unit8":
        return (a @ c.full(v)).ravel()
    bound = (2 * c.r) ** k * np.exp(2 * c.r) * 2.0 ** (1 - k) / factorial(k)
    return np.r_[(a @ c.raw(v)).ravel(), bound]


def grid(table, t, z, kind):
    """External vectorized checks do not contribute to serving costs."""
    z = validate(z)
    t = checked(t)
    ensure(len(t) == len(z) and np.isfinite(table).all())
    rows = []
    for row in table:
        if kind in ("adaptive", "diagonal", "extended"):
            full = kind != "diagonal"
            p = Packet.load(row, 32, 12) if kind == "extended" else Packet.load(row, full=full)
            d = p.depths(t, z, full=full)
        elif kind in ("series7", *SAMPLES):
            if kind == "series7":
                result = ordered(row[1:].reshape(7, DIM), z, t, row[0])
            else:
                n = int(kind[-1])
                a = np.polynomial.chebyshev.chebvander(t / 2 - 1, n)
                y = a[:, :n] @ row[: n * DIM].reshape(n, DIM)
                err = abs(a[:, -1]) * row[-1] + GUARD if kind != "unit8" else None
                result = score(y, z, err)
            d = tuple(s[:, None] for s in result)
        else:
            ensure(kind in ("uniform", "learned"))
            d = interval((z @ row)[:, None], 2.0)
        rows.append(d)
    return tuple(np.stack(x, axis=1) for x in zip(*rows, strict=True))


def audit(table, t, z, exact, kind):
    ensure(kind in MODELS)
    engine = extension("orient")
    center, lo, hi = grid(table, t, z, "adaptive" if kind == "fixed" else kind)
    n = table.shape[0]
    ensure(exact.shape == center.shape[:2] and center.shape[1] == n and np.isfinite(center).all())
    floor = lo.max(2)
    ceiling = hi.min(2)
    excess = np.maximum(0.0, np.maximum(floor - exact, exact - ceiling)).max(1)
    if kind == "fixed":
        active = hi[:, :, -1] >= lo[:, :, -1].max(1, keepdims=True)
        bill = np.full(len(z), n * RANK, int)
        depth = np.full(len(z), RANK, int)
    else:
        active, bill, depth, _ = stop(lo, hi)
    scores = center[:, :, -1]
    unknown = kind in ("unit8", "uniform", "learned")
    noise = np.zeros(len(z))
    if kind in ("fixed", "adaptive"):
        actual, spent, predicted = engine.adaptive(t, z, table, kind == "adaptive")
        ensure(
            np.array_equal(actual, active)
            and np.array_equal(spent[:, 0], bill)
            and np.array_equal(spent[:, 1], depth)
        )
        expected = np.take_along_axis(center, (depth - 1)[:, None, None], axis=2)[:, :, 0]
        noise = np.max(abs(predicted - expected) * active, axis=1)
    elif kind in SAMPLES:
        actual, predicted = getattr(engine, kind)(t, z, table)
        if not unknown:
            ensure(np.array_equal(actual, active))
        noise = np.max(abs(predicted - scores), axis=1)
    if kind in ("series7", *SAMPLES):
        k = 7 if kind == "series7" else int(kind[-1])
        bill[:] = n * k
        depth[:] = k
    worst = np.max(abs(scores - exact), axis=1)
    width = np.max(hi[:, :, -1] - lo[:, :, -1], axis=1)
    ensure((noise < 1.0e-8).all() and (excess < 1.0e-12).all())
    possible = active.sum(1)
    winners = exact == exact.max(1, keepdims=True)
    lost = np.any(winners & ~active, axis=1)
    certified = (possible == 1) if not unknown else np.zeros(len(z), bool)
    false = certified & lost
    ensure(not np.any(lost) and not np.any(false))
    return dict(
        scores=scores,
        active=active,
        bill=bill,
        depth=depth,
        possible=possible,
        certified=certified,
        width=width,
        worst=worst,
        noise=noise,
        excess=excess,
        false=false,
    )


def raw_scores(chapters, t, z):
    return np.column_stack([np.einsum("ij,ij->i", c.full(t), z) for c in chapters])
