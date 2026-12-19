"""Commit a reading order and a prefix budget using only compact forecasts."""

import numpy as np
from scipy.special import softmax

from .guten import check
from .mango import DECODERS, HOME, MODES, SPLITS
from .sumac_data import table
from .tulip import digest
from .velocity_store import check_seals

ORIGINS = ("plain", "locator", "compact", "plus", "direct", "average")
EXPONENTS = (1, 3)
EIGHTHS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24)
PRIMARY = ("solve", "average", "robust", 1, 4, 0)
SEED = 910976


def origins(d):
    p = d["prior"]
    h = d["locator"][:, :, 2]
    all_rows = []
    for s in d["scores"]:
        rows = [
            softmax(v, axis=1) for v in (p, p + 2 * h, s, 0.5 * p + s, 0.5 * p + 0.5 * h + 0.75 * s)
        ]
        rows.append((rows[1] + rows[2] + rows[3]) / 3)
        all_rows.append(rows)
    rows = np.asarray(all_rows)
    check(rows.shape == (len(MODES), len(ORIGINS), *p.shape))
    check(np.all(rows >= 0) and np.allclose(rows.sum(-1), 1))
    return rows


def confidence(z):
    p = z[:, :, 2:5]
    u = z[:, :, 5:]
    x = np.arange(3)
    v = np.column_stack([p[:, x, x], u[:, x + 3, x], u[:, 6, :2].mean(1), u[:, 7:, :2].min(2)])
    check(
        v.shape == (len(z), len(DECODERS))
        and np.isfinite(v).all()
        and (v >= 0).all()
        and (v <= 1).all()
    )
    return v


def allocate(p, c, limits):
    """Least concave majorants with at most one split bundle. Stable order."""
    n, k = p.shape
    check((p >= 0).all() and (np.diff(p, axis=1) <= 0).all() and np.allclose(p.sum(1), 1))
    check(c.shape == (n,) and (c >= 0).all() and (c <= p[:, 0] + 1e-14).all())
    check(min(limits) >= 0 and max(limits) <= n * k)
    cumulative = p.cumsum(1)
    j = np.arange(1, k + 1)
    rate = (cumulative - c[:, None]) / j
    length = k - np.argmax(rate[:, ::-1], axis=1)
    peak = rate.max(1)
    slopes = np.where(j <= length[:, None], peak[:, None], p)
    check(np.max(np.diff(slopes, axis=1), initial=0) <= 1e-13)
    # Trim roundoff at ties so every slope in a prefix remains in order.
    slopes = np.minimum.accumulate(slopes, axis=1)
    order = np.argsort(-slopes.ravel(), kind="stable")
    ranked = np.empty(n * k, "i")
    ranked[order] = np.arange(n * k)
    ranked = ranked.reshape(n, k)
    check((np.diff(ranked, axis=1) > 0).all())
    total = np.r_[0, np.cumsum(slopes.ravel()[order])] + c.sum()
    value = np.column_stack([c, cumulative])
    assignments, records = [], []
    for target in limits:
        used = (ranked < target).sum(1)
        check(used.sum() == target)
        partial = (used > 0) & (used < length)
        count = int(partial.sum())
        actual = float(value[np.arange(n), used].sum())
        gap = total[target] - actual
        split = (c + used * peak - value[np.arange(n), used])[partial].sum()
        check(count <= 1 and gap >= -1e-8 and gap <= 1 + 1e-8 and abs(gap - split) < 1e-8)
        records.append([float(total[target]), actual, float(gap), count])
        assignments.append(used)
    return np.array(assignments, "u1"), np.array(records, "d")


def body(d):
    n, k = d["ids"].shape
    probs = origins(d)
    order = np.argsort(-probs, axis=-1, kind="stable")
    bills = [n * t // 8 for t in EIGHTHS]
    costs = np.zeros((*probs.shape[:2], len(DECODERS), len(EXPONENTS), len(bills), n), "u1")
    ledger = np.zeros((*costs.shape[:-1], 4), "d")
    for m in range(len(MODES)):
        for s in range(len(ORIGINS)):
            rank = order[m, s]
            p = np.take_along_axis(probs[m, s], rank, axis=1)
            u = confidence(d["choices"][m, np.arange(n), rank[:, 0]])
            for j in range(len(DECODERS)):
                for ix, a in enumerate(EXPONENTS):
                    costs[m, s, j, ix], ledger[m, s, j, ix] = allocate(
                        p, p[:, 0] * u[:, j] ** a, bills
                    )
    check(np.array_equal(costs.sum(-1), np.broadcast_to(bills, costs.shape[:-1])))
    return dict(
        order=order.astype("u1"),
        costs=costs,
        ledger=ledger,
        origins=ORIGINS,
        decoders=DECODERS,
        modes=MODES,
        exponents=EXPONENTS,
        eighths=EIGHTHS,
    )


def file(stage):
    check(stage in SPLITS)
    return HOME / (stage + "-budgets.npz")


def read(stage):
    check_seals("MANGO-" + stage.upper() + "-BUDGETS")
    (r,) = table("mango_" + stage + "_budget")
    check(digest(file(stage)) == r["sha"])
    with np.load(file(stage)) as z:
        a = dict(z)
    for k, t in (
        ("origins", ORIGINS),
        ("decoders", DECODERS),
        ("modes", MODES),
        ("exponents", EXPONENTS),
        ("eighths", EIGHTHS),
    ):
        check(tuple(a[k]) == t)
    return a
