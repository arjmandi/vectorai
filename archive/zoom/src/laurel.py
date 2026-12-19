"""Training and evaluation geometry for a reader that returns legal wordpiece intervals."""

from math import isfinite

import numpy as np

from .data import CACHE
from .pine_data import TEMP, chunks, supervision
from .poplar import FULL, RATES, layout
from .rowan import LIMIT, check

SEED = 7813419
HOME = CACHE / "laurel"
TRAIN = ("further", "legal")
READERS = ("original", "adapted", *TRAIN)
MENU = (FULL, *(("heat", r, "both") for r in RATES), ("heat", 0.25, "omit"))
FRACTIONS = (0.125, 0.25, 0.25, 0.3125, 0.3125, 0.375, 0.4375, 0.5)
PREFERENCE = 0.6
WEIGHT = 0.25
STEP = 6.0e-6


def save_name(kind, pilot):
    check(kind in TRAIN)
    return HOME / (kind + ("_pilot" if pilot else "") + ".safetensors")


def schedule(pool, pilot):
    rng = np.random.default_rng(SEED)
    jobs = [(name, ix) for name, v in pool.items() for ix in chunks(v.book.data.lengths, rng)]
    rng.shuffle(jobs)
    if pilot:
        jobs = jobs[:9]
    fractions = []
    while len(fractions) < len(jobs):
        fractions.extend(rng.permutation(FRACTIONS))
    return [(key, ix, f) for (key, ix), f in zip(jobs, fractions[: len(jobs)], strict=True)]


def partition(full, lengths):
    """Sum exponentials over null and all original intervals, before either cut."""
    n, m, _ = full.shape
    check(m == int(lengths.max()) + 1 and np.isfinite(full).all())
    start = np.arange(1, m)[None, :, None]
    end = start + np.arange(LIMIT)[None, None, :]
    live = end <= lengths[:, None, None]
    z = (full[:, 1:, 0, None] + full[:, np.minimum(m - 1, end[0]), 1]) / TEMP
    z = np.where(live, z, -np.inf)
    null = full[:, 0].sum(1) / TEMP
    top = np.maximum(z.max((1, 2)), null)
    den = np.exp(z - top[:, None, None]).sum((1, 2)) + np.exp(null - top)
    check(top.shape == (n,) and (den >= 1).all())
    return top + np.log(den)


def legal(full, lengths, slots, offer, gold, rival):
    """Slot zero is null, positive slot numbers are original wordpiece indices plus one."""
    n, m = slots.shape
    check(
        offer.shape == slots.shape
        and gold.shape == (n, 2)
        and rival.shape == (n,)
        and offer.dtype == rival.dtype == bool
    )
    check((offer[:, 0]).all() and (slots[:, 0] == 0).all() and (slots[offer] >= 0).all())
    check((~offer[:, 1:] | (slots[:, 1:] > 0)).all() and (slots <= lengths[:, None]).all())
    # Rank by the ordered list of admissible positions, respecting holes in the input.
    count = offer.sum(1)
    order = np.argsort(~offer, axis=1, kind="stable")
    ordered = np.take_along_axis(slots, order, axis=1)
    check(((np.arange(1, m)[None, :] >= count[:, None]) | (np.diff(ordered, axis=1) > 0)).all())
    at = np.cumsum(offer, axis=1)[:, :, None] - 1 + np.arange(LIMIT)[None, None, :]
    rows = np.arange(n)[:, None, None]
    last = order[rows, np.minimum(m - 1, at)].astype("i")
    here = slots[:, :, None]
    there = slots[rows, last]
    valid = offer[:, :, None] & (at < count[:, None, None])
    valid &= (there >= here) & (there - here < LIMIT) & ((here > 0) | (there == 0))
    check((valid[:, 0].sum(1) == 1).all() and valid[:, 0, 0].all())
    values = full[np.arange(n)[:, None], slots]
    logit = (values[:, :, 0, None] + values[rows, last, 1]) / TEMP
    den = partition(full, lengths)
    target = np.exp(np.where(valid, logit - den[:, None, None], -np.inf))
    check(np.isfinite(target).all() and (target.sum((1, 2)) <= 1 + 1e-8).all())
    a = gold[:, 0, None, None] + 1
    b = gold[:, 1, None, None] + 1
    known = (a > 0) & (a <= b) & (b <= lengths[:, None, None])
    overlap = np.maximum(0, np.minimum(b, there) - np.maximum(a, here) + 1)
    f1 = 2.0 * overlap / np.maximum(1, b - a + 2 + there - here)
    # Unknown positives have no preference signal. Known negatives prefer the null.
    cost = np.where(rival[:, None, None], here != 0, np.where(known, 1.0 - f1, 0.0))
    cost = np.where(valid, cost, 0.0)
    check(np.isfinite(cost).all() and cost.min() >= 0 and cost.max() <= 1)
    return last, valid, target.astype("f"), cost.astype("f")


def example(train, ix, f, kind):
    check(kind in TRAIN)
    data = train.book.data
    pack = data.batch(ix)
    path = layout(pack, train.book.inputs(ix, pack), "heat", f)
    labels = supervision(pack, path, train.logits, data.ptr, ix, train.gold)
    if kind == "legal":
        m = np.arange(pack.length.max() + 1)
        valid = m <= pack.length[:, None]
        j = data.ptr[ix, None] + np.where(valid, m, 0)
        full = train.logits[j].astype(float)
        slots = np.where(path.offer & (path.late != 0), path.late - pack.begin[:, None] + 1, 0)
        labels += legal(full, pack.length, slots, path.offer, train.gold[ix], ix % 2 == 1)
    return pack, path, labels


def optimum(mass, utility, beta):
    """Optimal free probabilities for -sum m log p - beta E_p u, choosing a first tie."""
    m = np.asarray(mass, dtype=float)
    u = np.asarray(utility, dtype=float)
    check(
        m.ndim == 1
        and len(m) > 0
        and u.shape == m.shape
        and np.isfinite(u).all()
        and np.isfinite(m).all()
        and (m >= 0).all()
        and isfinite(beta)
        and beta >= 0
    )
    d = beta * (u.max() - u)
    positive = m > 0
    p = np.zeros_like(m)
    if not (positive & (d == 0)).any():
        p[positive] = m[positive] / d[positive]
        if p.sum() <= 1.0:
            p[np.argmin(d)] += 1.0 - p.sum()
            return p, 0.0
    # A positive slack is between max_i(m_i-d_i) and the total mass.
    lo, hi = max(0.0, float(np.max(m - d))), float(m.sum())
    for _ in range(100):
        v = 0.5 * (lo + hi)
        if (m[positive] / (d[positive] + v)).sum() > 1.0:
            lo = v
        else:
            hi = v
    s = 0.5 * (lo + hi)
    p[positive] = m[positive] / (d[positive] + s)
    return p, s
