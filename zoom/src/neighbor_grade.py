"""Finite request-weighted envelopes, source outcomes and paired uncertainty."""

from fractions import Fraction

import numpy as np

from .last import CUTS
from .last_grade import complete
from .neighbor import COUNTS, FIRST, RISK, RULES, SLICE, unpack
from .shelves_grade import resamples, titles
from .vertex_score import indices

DRAWS = 20000
SEED = {"title": 10432, "question": 10433}


def preserve(early, later):
    """Keep earlier addresses in order, then fill from the new list."""
    if (
        early.ndim != 2
        or later.ndim != 2
        or len(early) != len(later)
        or early.shape[1] > later.shape[1]
    ):
        raise ValueError("Check expansion sizes")
    duplicate = (later[:, :, None] == early[:, None, :]).any(-1)
    fill = np.take_along_axis(later, np.argsort(duplicate, axis=1, kind="stable"), axis=1)
    return np.hstack((early, fill[:, : later.shape[1] - early.shape[1]]))


def evaluate(tab, meta, index):
    valid, enough = tab["valid"][:, index], tab["enough"][:, index]
    joint, certified = valid.all(axis=1), enough.all(axis=1)
    prev = safe = None
    profiles = []
    for j, k in enumerate(CUTS):
        now = tab["orders"][:, index, SLICE[j]]
        truth = tab["truth"][:, :k]
        earlier = tab["first"][:, :k]
        if prev is None:
            moved = dropped = np.zeros(len(now), bool)
            safe = now
        else:
            moved = np.any(prev != now[:, : prev.shape[1]], axis=1)
            dropped = ~np.all((prev[:, :, None] == now[:, None, :]).any(axis=2), axis=1)
            safe = preserve(safe, now)
        if not np.all((truth == now).all(1) == valid[:, j]) or np.any(safe[joint] != truth[joint]):
            raise ValueError("Incorrect exact order or retained view")
        a = complete(now, meta)
        b = complete(safe, meta)
        c = complete(truth, meta)
        d = complete(earlier, meta)
        work = {name: tab["work"][:, index, j, h] for h, name in enumerate(COUNTS)}
        profiles.append(
            dict(
                joint=joint,
                joint_sufficient=certified,
                exact=valid[:, j],
                sufficient=enough[:, j],
                exact_values=work["exact_scores"] == k,
                protected_exact=(safe == truth).all(1),
                prefix=tab["last"][:, j] <= FIRST[j],
                full_pairs=32 * work["edges"],
                **work,
                moved=moved,
                dropped=dropped,
                complete=a[:, 0],
                any=a[:, 1],
                words=a[:, 2],
                protected=b[:, 0],
                protected_any=b[:, 1],
                protected_words=b[:, 2],
                full=c[:, 0],
                full_any=c[:, 1],
                full_words=c[:, 2],
                initial=d[:, 0],
                initial_any=d[:, 1],
                initial_words=d[:, 2],
                gained=a[:, 0] > c[:, 0],
                lost=a[:, 0] < c[:, 0],
            )
        )
        prev = now
    return profiles


def envelope(points, target, total):
    """Least cost among all request-independent lotteries with at least target successes."""
    if not isinstance(target, (int, np.integer)) or not 0 <= target <= total or total < 1:
        raise ValueError("Check target count")
    keep = {}
    for key, successes, cost in points:
        if (
            not isinstance(successes, (int, np.integer))
            or not 0 <= successes <= total
            or not isinstance(cost, (int, np.integer))
            or cost < 0
            or not key
        ):
            raise ValueError("Invalid operating point")
        keep[int(successes)] = min(keep.get(int(successes), (np.inf, "")), (int(cost), key))
    # For an at-least constraint prune weakly dominated lower-success points.
    usable = []
    for x, (y, key) in sorted(keep.items(), reverse=True):
        if not usable or y < usable[-1][1]:
            usable.append((x, y, key))
    if not usable or usable[0][0] < target:
        raise ValueError("Infeasible success target")
    fixed = next(p for p in reversed(usable) if p[0] >= target)
    hull = []
    for p in reversed(usable):
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (b[1] - a[1]) * (p[0] - b[0]) < (p[1] - b[1]) * (b[0] - a[0]):
                break
            hull.pop()
        hull.append(p)
    i = next(i for i, p in enumerate(hull) if p[0] >= target)
    b = hull[i]
    if i == 0 or b[0] == target:
        a, t = b, Fraction(0)
    else:
        a = hull[i - 1]
        t = Fraction(int(target) - a[0], b[0] - a[0])
    count = (1 - t) * a[0] + t * b[0]
    cost = (1 - t) * a[1] + t * b[1]
    if count < target or cost > fixed[1]:
        raise ArithmeticError("Invalid convex comparison")
    return dict(
        single=fixed[2],
        fixed=fixed[1] / total,
        left=a[2],
        right=b[2],
        weight=float(t),
        expected=float(count),
        minimum=float(cost / total),
        menu=len(keep),
    )


def prefix_points(last, width_cost, k):
    """Total incidences over all requests at each initial cheap rank, zero after the end."""
    if (
        last.ndim != 1
        or not len(last)
        or last.dtype.kind not in "ui"
        or np.min(last) < k
        or width_cost.ndim != 1
        or width_cost.dtype.kind not in "ui"
        or np.any(width_cost < 0)
        or np.max(last) > len(width_cost)
        or k not in CUTS
    ):
        raise ValueError("Malformed whole-passage control")
    sums = np.cumsum(width_cost, dtype=np.int64)
    levels = np.unique(np.r_[k, last])
    possible = np.searchsorted(np.sort(last), levels, side="right")
    return [
        (f"prefix_{int(m)}", int(n), int(sums[m - 1]))
        for m, n in zip(levels, possible, strict=True)
    ]


def compare(tab, policies, prices, width_cost):
    rows = []
    for j, k in enumerate(CUTS):
        success = tab["valid"][:, :, j].sum(axis=0)
        for metric, field, scale in (("pairs", 1, 32), ("distinct", 2, 1)):
            whole = prefix_points(tab["last"][:, j], width_cost * scale, k)
            bills = tab["work"][:, :, j, field].sum(axis=0)
            rank = [
                (p.key, int(success[i]), int(bills[i]))
                for i, p in enumerate(policies)
                if p.rule == "rank"
            ]
            band = [
                (p.key, int(success[i]), int(bills[i]))
                for i, p in enumerate(policies)
                if p.rule == "band"
            ]
            groups = {"prefix": whole, "rank": whole + rank, "band": whole + rank + band}
            for h in prices:
                if h["version"] == "challenge":
                    continue
                p = unpack(h)
                i = policies.index(p)
                n = len(tab["last"])
                for challenge, points in groups.items():
                    result = envelope(points, int(success[i]), n)
                    cost = bills[i] / n
                    rows.append(
                        dict(
                            rule=p.rule,
                            alpha=float(h["alpha"]),
                            version=h["version"],
                            k=k,
                            metric=metric,
                            challenge=challenge,
                            achieved=int(success[i]),
                            n=n,
                            actual=cost,
                            **result,
                            gain=result["minimum"] / cost if cost > 0 else np.nan,
                        )
                    )
    return rows


def primary(rows, policies):
    out = {}
    for row in rows:
        if row["version"] == "fitted" and float(row["alpha"]) == RISK[0]:
            p = unpack(row)
            out[p.rule] = policies.index(p)
    if set(out) != set(RULES):
        raise ValueError("Primary menu is incomplete")
    return out


def effects(books, active, band, rank, unit, draws=DRAWS):
    if unit not in SEED or draws < 1 or books.ndim != 1:
        raise ValueError("Check paired inference")
    idx, sizes = indices(books, np.ones(len(books), bool))
    values = {"joint": active[0]["joint"]}
    for j in (1, 2):
        a = active[j]
        values[f"complete{CUTS[j]}"] = a["complete"].astype(float) - a["full"]
    for k, a, b, c in zip(CUTS, active, band, rank, strict=True):
        values[f"live{k}"] = a["pairs"]
        values[f"prefix{k}"] = a["full_pairs"]
        values[f"band{k}"] = b["pairs"]
        values[f"rank{k}"] = c["pairs"]
    x = np.column_stack(list(values.values()))[idx].astype(float)
    if not np.isfinite(x).all():
        raise ValueError("Invalid request")
    if unit == "title":
        x = titles(x, sizes)
    names = (
        "joint",
        "complete8",
        "complete32",
        *(f"{r}{k}" for k in CUTS for r in ("prefix", "rank", "band")),
    )

    def read(data):
        z = dict(zip(values, np.moveaxis(data, -1, 0), strict=True))
        for k in CUTS:
            if np.any(z[f"live{k}"] <= 0):
                raise ValueError("Zero cost")
            for r in ("prefix", "rank", "band"):
                z[f"{r}{k}"] = z[f"{r}{k}"] / z[f"live{k}"]
        return np.stack([z[name] for name in names], axis=-1)

    base = read(x.mean(axis=0))
    rng = np.random.default_rng(SEED[unit])
    trial = np.empty((draws, len(names)))
    for start in range(0, draws, 128):
        m = min(128, draws - start)
        trial[start : start + m] = read(resamples(rng, unit, sizes, m) @ x)
    tail = 0.025 / len(names)
    bounds = np.quantile(trial, (0.025, 0.975, tail, 1 - tail), axis=0).T
    return [
        dict(
            unit="work" if unit == "title" else unit,
            metric=key,
            estimate=v,
            lo=low,
            hi=high,
            lower=a,
            upper=b,
            works=len(sizes),
            draws=draws,
            seed=SEED[unit],
            correction=len(names),
        )
        for key, v, (low, high, a, b) in zip(names, base, bounds, strict=True)
    ]
