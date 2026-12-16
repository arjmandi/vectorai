"""Exact counts, conditional uniform controls, and joint paired intervals for reader choice."""

import numpy as np

from .enumeration_metrics import measure, transitions
from .referral import LEVELS, audit, protect, stable
from .referral_bound import cumulative, envelope, verify_curve


def inspect(surfaces, labels, local, specialist):
    """The first three dimensions of values index reader, level, request."""
    metrics = []
    changes = []
    for surface, gold, left, right in zip(surfaces, labels, local, specialist, strict=True):
        a, b = stable(surface, left), stable(surface, right)
        c = protect(surface, a[0], b)
        versions = (a, b, c)
        for levels in versions:
            audit(surface, levels)
        audit(surface, (a[0], *c))
        metrics.append([[measure(surface, gold, v) for v in levels] for levels in versions])
        checks = {}
        for tag, raw, adjusted in (("local", left, a), ("specialist", right, b)):
            for mode, seq in (("raw", raw), ("stable", adjusted)):
                for key, i, j in (("open", 0, 1), ("expand", 1, 2), ("both", 0, 2)):
                    checks[tag, mode, key] = transitions(surface, seq[i], seq[j])
            for i, level in enumerate(LEVELS):
                checks[tag, "edit", level] = transitions(surface, raw[i], adjusted[i])
        for i, level in enumerate(LEVELS):
            checks["switch", "replace", level] = transitions(surface, a[i], b[i])
            checks["switch", "retain", level] = transitions(surface, a[0], c[i])
            checks["switch", "opening", level] = transitions(surface, a[0], b[i])
            checks["switch", "edit", level] = transitions(surface, b[i], c[i])
        changes.append(checks)
    if not metrics:
        raise ValueError("No requests")
    return np.asarray(metrics, float).transpose(1, 2, 0, 3), changes


def edits(changes, masks):
    for reader, mode, level in changes[0]:
        rows = [item[(reader, mode, level)] for item in changes]
        mat = np.array([list(r.values()) for r in rows], int)
        for name, ids in masks.items():
            yield dict(
                reader=reader,
                mode=mode,
                level=level,
                scope=name,
                n=len(mat[ids]),
                **dict(zip(rows[0], mat[ids].sum(0), strict=True)),
            )


def probabilities(n, order, k):
    if n < 1 or type(k) is not int or not 0 <= k <= n:
        raise ValueError("Invalid budget")
    if order is None:
        return np.full(n, k / n)
    if order.dtype.kind not in "iu" or not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("Invalid priority")
    pay = np.zeros(n)
    pay[order[:k]] = 1
    return pay


def blend(a, b, weights):
    if (
        a.shape != b.shape
        or a.ndim != 2
        or len(a) == 0
        or a.shape[1] < 3
        or not np.array_equal(a[:, 2], b[:, 2])
        or weights.shape != (len(a),)
        or not np.all((weights >= 0) & (weights <= 1))
    ):
        raise ValueError("Check blend")
    return a + (b - a) * weights[:, None]


def score(a, b, weights, ids, first, second, multi):
    z = blend(a[ids], b[ids], weights[ids])
    v = z.sum(0)
    h, r, g = v[:3]
    change = b[ids, 5] - a[ids, 5]
    paid = weights[ids]
    return dict(
        n=len(z),
        local_tokens=first[ids].sum(),
        paid=paid.sum(),
        extra_tokens=np.dot(paid, second[ids]),
        multiple_paid=paid @ multi[ids],
        hits=h,
        returned=r,
        target=g,
        em_precision=h / r,
        em_recall=h / g,
        em_f1=2 * h / (r + g),
        sets=v[5],
        whole=v[5] / len(z),
        fixed=paid @ (change > 0),
        lost=paid @ (change < 0),
        answers=v[6],
        omitted=v[8],
        added=v[9],
        blank=v[10],
        spurious=v[11],
        shared=v[15],
    )


def paired(primary, comparisons, groups, reps=10000, seed=53891, block=128):
    """Condition on saved ranks and allocations, and share each group draw across policies."""
    keys = list(comparisons)
    x = np.asarray([primary, *comparisons.values()], float)
    if (
        not keys
        or reps < 1
        or block < 1
        or x.ndim != 3
        or x.shape[2] != 3
        or x.shape[1] != len(groups)
        or not len(groups)
        or not np.isfinite(x).all()
        or np.any(x[:, :, 1:] < 1)
        or np.any(x[:, :, 0] < 0)
        or not np.allclose(x[:, :, 2], x[0, :, 2], rtol=0, atol=1e-10)
    ):
        raise ValueError("Incompatible comparisons")
    sources, idx = np.unique(groups, return_inverse=True)
    m = len(sources)
    points = np.zeros((m, len(x), 2))
    np.add.at(points[:, :, 0], idx, x[:, :, 0].T)
    np.add.at(points[:, :, 1], idx, x[:, :, 1:].sum(axis=2).T)

    def f(z):
        return 2 * z[..., 0] / z[..., 1]

    measured = f(points.sum(0))
    diffs = np.empty((reps, len(keys)))
    rng = np.random.default_rng(seed)
    for begin in range(0, reps, block):
        size = min(block, reps - begin)
        draw = rng.integers(m, size=(size, m))
        weights = np.bincount(
            (draw + m * np.arange(size)[:, None]).ravel(), minlength=size * m
        ).reshape(size, m)
        totals = (weights @ points.reshape(m, -1)).reshape(size, len(x), 2)
        u = f(totals)
        diffs[begin : begin + size] = u[:, :1] - u[:, 1:]
    tail = 0.025 / len(keys)
    ci = np.quantile(diffs, [0.025, 0.975, tail, 1 - tail], axis=0)
    return [
        dict(
            control=name,
            n=len(groups),
            passages=m,
            reps=reps,
            family=len(keys),
            primary=measured[0],
            comparison=measured[j + 1],
            difference=measured[0] - measured[j + 1],
            low95=ci[0, j],
            high95=ci[1, j],
            low=ci[2, j],
            high=ci[3, j],
        )
        for j, name in enumerate(keys)
    ]


def frontier(a, b, orders, main):
    """All integer budgets, the upper limit, and the shortfall for each implementable order."""
    curve = envelope(a, b)
    permutation, err = verify_curve(a, b, curve)
    h, d = curve.hits, curve.denominator
    n = len(a)
    if not 0 <= main <= n:
        raise ValueError("Bad allowance")
    ratios = curve.utility
    flat = int(np.flatnonzero(h * d[-1] == h[-1] * d)[0])
    cert = dict(
        n=n,
        budget=main,
        f1=ratios[main],
        maximum=ratios[-1],
        first_max=flat,
        iterations=curve.rounds.sum(),
        max_rounds=curve.rounds.max(),
        nested=int(err is None),
        jobs=0,
        lo=0,
        hi=0,
    )
    if err is not None:
        cert.update(lo=err[0], hi=err[1], jobs=err[2])
    if (permutation is None) != (err is not None):
        raise ArithmeticError("Invalid order witness")
    summary = []
    traces = {}
    for name, p in orders.items():
        probabilities(n, p, main)
        hp, dp = cumulative(a, b, p)
        if np.any(hp * d > h * dp):
            raise ArithmeticError("Surpassed bound")
        u = 2 * hp / dp
        traces[name] = u
        short = ratios - u
        best = int(u.argmax())
        summary.append(
            dict(
                method=name,
                f1=u[main],
                oracle=ratios[main],
                regret=short[main],
                avg=u.mean(),
                avg_regret=short.mean(),
                early_regret=short[: main + 1].mean(),
                best_k=best,
                best=u[best],
                drops=int(np.sum(hp[1:] * dp[:-1] < hp[:-1] * dp[1:])),
            )
        )
    grid = [
        dict(
            k=i,
            hits=h[i],
            denominator=d[i],
            em_f1=ratios[i],
            rounds=curve.rounds[i],
            mandatory=curve.mandatory[i],
            possible=curve.possible[i],
            **{key: value[i] for key, value in traces.items()},
        )
        for i in range(n + 1)
    ]
    return cert, summary, grid
