"""Independent, tiled, two-strength book responses and per-question accounting."""

import math

import numpy as np

from .matching_release import check
from .rays_data import VOLUMES
from .rays_score import Observed, effects

PROBES = (1.0, 2.0)
CONTROLS = ("field256", "direct256", "ordinary256")


def references(q, source, block=24):
    """Reuse the stable exponential of the ordinary logits for the twice-as-strong input."""
    check(q.ndim == 2 and len(q) > 0 and q.shape[1] == source.k.shape[1])
    check(not source.b.any() and block > 0 and np.isfinite(q).all())
    k = source.k.astype("d", copy=False)
    v = source.v.astype("d", copy=False)
    results = [Observed(np.empty((len(q), v.shape[1])), np.empty(len(q))) for _ in PROBES]
    for i in range(0, len(q), block):
        part = slice(i, i + block)
        p = np.asarray(q[part], "d") @ k.T
        p *= 1 / math.sqrt(k.shape[1])
        high = p.max(axis=1)
        p -= high[:, None]
        np.exp(p, out=p)
        for t, out in zip(PROBES, results, strict=True):
            if t == 2.0:
                np.square(p, out=p)
            norm = p.sum(axis=1)
            out.y[part] = (p @ v) / norm[:, None]
            out.z[part] = t * high + np.log(norm)
    check(all(np.isfinite(o.y).all() and np.isfinite(o.z).all() for o in results))
    return results


def scores(q, ends, ref, engines, lengths, group=256):
    check(len(VOLUMES) == len(ref) == len(engines) == len(lengths))
    check(ends[0] == 0 and ends[-1] == len(q) and (np.diff(ends) > 0).all() and group > 0)
    methods = engines[0].names
    check(all(e.names == methods for e in engines))
    k = len(methods)
    scale = np.log(np.asarray(lengths, dtype=float))
    totals = np.empty((2, k, len(ends) - 1, 6))
    mass = np.empty((2, k + 1, len(ends) - 1, len(VOLUMES)))
    for j, t in enumerate(PROBES):
        errors = np.empty((k, len(q), 6))
        normal = np.empty((k + 1, len(q), len(VOLUMES)))
        for i in range(0, len(q), group):
            part = slice(i, i + group)
            goal = Observed(
                np.stack([o[j].y[part] for o in ref]), np.stack([o[j].z[part] for o in ref])
            )
            parts = [e.read(t * q[part]) for e in engines]
            pred = Observed(np.stack([o.y for o in parts]), np.stack([o.z for o in parts]))
            errors[:, part] = effects(goal, pred)
            normal[:-1, part] = np.moveaxis(pred.z, 0, -1) - scale
            normal[-1, part] = goal.z.T - scale
            del parts, pred
        totals[j] = np.add.reduceat(errors, ends[:-1], axis=1)
        mass[j] = np.add.reduceat(normal, ends[:-1], axis=1)
        del errors, normal
    check(np.isfinite(totals).all() and np.isfinite(mass).all())
    return totals, mass


def compare_archive(panel, reference):
    """Rebuild three old controls plus the full normalizer before trusting any new row."""
    idx = [list(reference["strength"]).index(t) for t in PROBES]
    a = [list(panel["methods"]).index(k) for k in CONTROLS]
    b = [list(reference["methods"]).index(k) for k in CONTROLS]
    dx = panel["totals"][:, a] - reference["totals"][idx][:, b]
    dz = panel["mass"][:, [*a, -1]] - reference["mass"][idx][:, [*b, -1]]
    delta = max(float(np.max(abs(dx))), float(np.max(abs(dz))))
    check(delta < 1e-8, delta)
    return delta
