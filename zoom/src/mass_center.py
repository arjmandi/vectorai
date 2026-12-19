"""Key translations leave all normalized reads invariant, including gap-based approximations."""

import csv
import io
import math
from itertools import product

import numpy as np

from .scope_pair import CONTROL, OUT, PRIMARY, SOLVERS, TIMES, check
from .scope_pair_compact import READERS, weight
from .scope_pair_grade import directions

TITLES = ("original", CONTROL, PRIMARY, "direct256", "field256")
RECORDS = ("exact", *READERS[4:])
VERSIONS = ("stored", "centered")
GRID = tuple(PRIMARY + "@" + s for s in ("draw2", "draw33", "draw65537"))
MENUS = dict(
    full=RECORDS[:1],
    grid=GRID,
    fixed_slope=tuple(PRIMARY + "@" + s for s in SOLVERS),
    compact=RECORDS[1:],
    combined=RECORDS,
)
CAP = 1.0e-8


def read(key):
    with (OUT / f"mass_center_{key}.csv").open() as f:
        return list(csv.DictReader(f))


def emit(key, data, mode):
    check(mode in ("export", "verify", "replay") and data)
    check(all(list(t) == list(data[0]) for t in data))
    path = OUT / f"mass_center_{key}.csv"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    if mode == "export" and not path.exists():
        with path.open("xb") as f:
            f.write(buf.getvalue().encode())
    if mode != "replay":
        check(path.read_bytes() == buf.getvalue().encode(), path)
    else:
        for i, (before, after) in enumerate(
            zip(read(key), csv.DictReader(io.StringIO(buf.getvalue())), strict=True)
        ):
            check(list(before) == list(after))
            for k, x in before.items():
                y = after[k]
                if x != y:
                    check(not (x.lstrip("-").isdigit() and y.lstrip("-").isdigit()), path, i, k)
                    check(np.isclose(float(x), float(y), atol=1e-9, rtol=2e-9), path, i, k)


def center(k, b):
    """Mean at zero query. Returns its negative, the actual translation added to each key."""
    check(k.ndim == 2 and b.shape == (len(k),) and len(k) > 0)
    w = np.exp(b - np.max(b))
    p = w / w.sum()
    return -(p @ k)


def trial(q, m, n, tables, strengths=TIMES):
    """Actually perform both reads. This is a numerical check on a sampled set of rows."""
    k, b, v = m.k, m.b, m.v
    check(n > 0 and all(x.dtype == np.float64 for x in (q, k, b, v)))
    u = center(k, b)
    scale = 1.0 / np.sqrt(k.shape[1])
    correction = (q @ u) * scale
    before = (q @ k.T) * scale
    after = (q @ (k + u).T) * scale
    z0 = b.max() + math.log(np.exp(b - b.max()).sum()) - math.log(n)
    audit = []
    for t in strengths:
        a, b1 = t * before + b, t * after + b
        hi0, hi1 = a.max(1), b1.max(1)
        gap0, gap1 = hi0[:, None] - a, hi1[:, None] - b1
        e0 = np.max(abs(gap0 - gap1))
        e1 = np.max(abs(b1 - a - t * correction[:, None]))
        for solver, table in tables.items():

            def observe(gap, hi, table=table):
                w = weight(gap, table)
                norm = w.sum(axis=1)
                gain = 0.0 if table is None else math.log(table[0])
                z = hi + np.log(norm) - gain - math.log(n)
                w /= norm[:, None]
                return w, w @ v, z

            p, y, z = observe(gap0, hi0)
            pp, yy, zz = observe(gap1, hi1)
            errs = dict(
                logit=e1,
                gap=e0,
                normalized=np.max(abs(p - pp)),
                vector=np.max(abs(y - yy)),
                mass=np.max(abs(zz - z - t * correction)),
            )
            if table is None:
                # log Z_center(t) - log Z(0) = D_KL(p_0 || p_t), computed in log space.
                lp0 = b - b.max()
                p0 = np.exp(lp0)
                den = p0.sum()
                p0 /= den
                lp0 -= math.log(den)
                lp = -gap0 - np.log(np.exp(-gap0).sum(axis=1))[:, None]
                kl = (lp0 - lp) @ p0
                check(kl.min() >= -CAP)
                errs["kl"] = np.max(abs((zz - z0) - kl))
            check(all(0 <= x < CAP for x in errs.values()), solver, t, errs)
            audit.append(
                dict(
                    solver=solver,
                    strength=t,
                    rows=len(q),
                    keys=len(k),
                    terms=gap0.size,
                    shift_norm=np.linalg.norm(u),
                    bias_at_zero=z0,
                )
            )
            audit[-1].update(
                {
                    name: errs.get(name, "")
                    for name in ("logit", "gap", "normalized", "vector", "mass", "kl")
                }
            )
    return u, audit


def average(q, ptr):
    check(q.ndim == 2 and ptr.ndim == 1 and len(ptr) > 1 and ptr[0] == 0 and ptr[-1] == len(q))
    check((np.diff(ptr) > 0).all())
    return np.add.reduceat(q, ptr[:-1], axis=0) / np.diff(ptr)[:, None]


def movement(q, ptr, u, mean):
    """Compare applying the correction before and after pooling, with independent reductions."""
    a = (average(q, ptr) @ u.T) / np.sqrt(q.shape[1])
    b = np.add.reduceat(q @ u.T, ptr[:-1], axis=0) / np.sqrt(q.shape[1])
    if mean:
        b /= np.diff(ptr)[:, None]
    else:
        a *= np.diff(ptr)[:, None]
    error = np.max(abs(a - b))
    check(np.isfinite(a).all() and error < CAP)
    return a, b, error


def difference(scores, labels, keep):
    """Oriented A-B difference of the two proposed answer scores with an exact final sign."""
    check(scores.shape == (2, len(labels), 3) and np.isfinite(scores).all())
    check(labels.shape == (len(keep), 2) and keep.dtype == np.bool_)
    check(((labels[keep] >= 0) & (labels[keep] < 3)).all())
    check((labels[keep, 0] != labels[keep, 1]).all())
    ix = np.flatnonzero(keep)
    a, b = labels[ix].T
    # fsum preserves the sign in these well-scaled finite inputs. Cross-check with fractions.
    vals = np.stack(
        (scores[0, ix, a], scores[1, ix, b], -scores[0, ix, b], -scores[1, ix, a]), axis=1
    )
    result = np.zeros(len(labels))
    result[ix] = [math.fsum(item) for item in vals]
    check(np.array_equal(np.sign(result), directions(scores, labels, keep, False)[0]))
    return result


def gradient(means, labels, keep, strength, heads):
    """g = derivative of a label-pair margin wrt the translation of A. B has derivative -g."""
    check(means.ndim == 3 and means.shape[:2] == (len(keep), 3) and heads > 0)
    check(means.shape[-1] % heads == 0 and np.isfinite(means).all() and strength > 0)
    ix = np.flatnonzero(keep)
    a, b = labels[ix].T
    check(min(a.min(), b.min()) >= 0 and max(a.max(), b.max()) < 3 and (a != b).all())
    return (means[ix, a] - means[ix, b]) * (
        strength / (heads * math.sqrt(means.shape[-1] // heads))
    )


def radii(d, g):
    check(d.shape == (len(g),) and g.ndim == 2)
    check(np.isfinite(d).all() and np.isfinite(g).all())
    norm = math.sqrt(2) * np.linalg.norm(g, axis=1)
    dist = np.where(d == 0, 0.0, np.inf)
    np.divide(abs(d), norm, out=dist, where=norm > 0)
    return dist


def oracle(correct):
    """Per-question answer-key choice, first shared, then separately on the two editions."""
    check(correct.ndim == 3 and correct.shape[1] == 2 and correct.dtype == np.bool_)
    shared = correct.all(axis=1).any(axis=0)
    separate = correct.any(axis=0).all(axis=0)
    check((~shared | separate).all())
    return shared, separate


def menus(ok):
    """Index by convention, reading, strength, edition, question. Never consult test scores."""
    check(ok.shape[:-1] == (2, len(RECORDS), len(TIMES), 2))
    names = []
    values = []
    for convention, menu, length in product((*VERSIONS, "union"), MENUS, ("1", "2", "union")):
        c = list(range(2)) if convention == "union" else [VERSIONS.index(convention)]
        j = [RECORDS.index(name) for name in MENUS[menu]]
        k = list(range(len(TIMES))) if length == "union" else [TIMES.index(int(length))]
        candidates = np.stack([ok[a, b, d] for a, b, d in product(c, j, k)])
        a, b = oracle(candidates)
        names.append((convention, menu, length, len(candidates)))
        values.append([a, b])
    return names, np.asarray(values)
