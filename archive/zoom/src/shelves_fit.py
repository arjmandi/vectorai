"""Fit independent passage corrections with globally weighted practice directions."""

import numpy as np

from .carriers_fit import lookup, probe_set
from .compass_fit import Weights, full, moments, top8
from .widths import PENALTIES, Correction


def winners(y):
    return np.vstack([top8(y[k : k + 128]) for k in range(0, len(y), 128)])


def local_scalar(y, p, focus, first, eta=1e-5):
    """Add 31 copies for each *global* winner which falls in this slice."""
    if y.ndim != 2 or p.shape != y.shape or focus.shape != (len(y), 8) or first < 0 or eta <= 0:
        raise ValueError("Check local weighted regression")
    n, g = y.shape
    i, j = np.nonzero((focus >= first) & (focus < first + g))
    k = focus[i, j] - first
    num = np.einsum("ij,ij->j", y, p)
    den = np.einsum("ij,ij->j", p, p)
    take = p[i, k]
    np.add.at(num, k, 31.0 * y[i, k] * take)
    np.add.at(den, k, 31.0 * take**2)
    return np.clip((num + n * eta) / (den + n * eta), 0, 2)


def compile_segment(layout, items, shared, u, x, y, focus, first, ids, ptr, v):
    a = moments(v, ptr).center
    b = moments(ids, ptr, shared.table).center
    ref = y - u @ a.T
    avg = u @ b.T
    result = {}
    for mode in sorted({s.mode for s in items}):
        working = {s: r for s, r in items.items() if s.mode == mode and s.fit != "raw"}
        for s in items:
            if s.mode == mode and s.fit == "raw":
                result[s] = layout.write(
                    mode, s.bits, np.empty((len(a), 0)), np.zeros(len(a)), np.ones(len(a))
                )
        if not working:
            continue
        approx = lookup(u, shared.table, ids, ptr, [mode])[mode]
        weighted = local_scalar(ref, approx - avg, focus, first)
        for r in sorted(set(working.values())):
            d = shared.dual[:, :r]
            base = Correction(x[:, :r], y, approx, a @ d, b @ d)
            subset = [s for s, width in working.items() if width == r]
            for penalty in sorted({s.penalty for s in subset}):
                solution = base.solve(PENALTIES[penalty])
                for s in sorted(subset):
                    if s.penalty != penalty:
                        continue
                    params = base.fit(s, solution, weighted)
                    if not s.intercept and penalty == "flat":
                        params = Weights((a - params.lam[:, None] * b) @ d, params.bias, params.lam)
                    result[s] = params.write(layout, mode, s.bits)
            del base
        del approx
    if result.keys() != items.keys():
        raise ArithmeticError("Missing segment")
    return result


def compile_volume(layout, specs, shared, standard, v, ids, ptr, tick=lambda name: None):
    widths = layout.widths
    if len(v) != len(ids) or ptr[-1] != len(ids) or len(ids) != layout.count:
        raise ValueError("Mismatched inputs")
    all_probes, positions = probe_set(standard, v, ids, ptr)
    u = all_probes[np.r_[0 : len(standard) // 2, len(standard) : len(all_probes)]]
    x = u @ shared.query
    ref = full(v, ptr, u)
    focus = winners(ref)
    tick("reference")
    items = {s: 0 if s.fit == "raw" else widths[s.bits] for s in specs}
    packages = {s: [] for s in items}
    for j, (index, sl, p, plan) in enumerate(layout.segments):
        piece = compile_segment(
            plan, items, shared, u, x, ref[:, index], focus, index.start, ids[sl], p, v[sl]
        )
        for k in items:
            packages[k].append(piece[k])
        if (j + 1) % 5 == 0:
            tick(f"part{j + 1}")
    out = {s: layout.write(rows) for s, rows in packages.items()}
    for spec, blob in out.items():
        expected = layout.fixed + layout.passages * items[spec] * spec.bits // 8
        if len(blob) != expected or expected > layout.allowance:
            raise ArithmeticError("Mispriced stream")
    return out, positions
