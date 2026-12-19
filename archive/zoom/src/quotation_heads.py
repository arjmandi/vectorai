"""Deterministic subset predictions from small per-quotation model outputs."""

import numpy as np

from .quotation_flow import Process, intervals, totals
from .quotation_order import contiguous, greedy, ordered, search, validate
from .subview import intervals as surface

FAMILY = ("paths", "whole", "direct", "sets")
EXTRA = ("endpoint", "uniform", "single")
SEEDS = (1573, 2081)
INDIVIDUAL = tuple(f"{m}.{s}" for m in FAMILY for s in SEEDS)
FIELDS = (*FAMILY, *EXTRA, *INDIVIDUAL)
SHOW = (*FIELDS, "contiguous", "greedy", "density")


def curve(values, term):
    """Integrate each learned law separately before averaging the two seeds."""
    r = len(term)
    n = 1 << r
    result = {}
    endpoint = []
    single = []
    for fit in FAMILY:
        both = []
        for seed in SEEDS:
            label = f"{fit}.{seed}"
            if fit == "direct":
                rates = values[label + ".rates"]
                shares = values[label + ".shares"]
                if not np.isclose(shares.sum(), 1.0) or shares.min() < 0 or rates.min() < 0:
                    raise ArithmeticError("Invalid learned rates")
                z = totals(rates.T)
                v = (-np.expm1(-z) * shares[:, None]).sum(0)
            else:
                h = values[label + ".h"]
                d = values[label + ".d"]
                raw = surface(h, d)
                v = Process.from_grid(raw).capture(np.eye(r))
                if not np.allclose(v[intervals(r)], raw, rtol=1.0e-6, atol=2.0e-6):
                    raise ArithmeticError("Roundtrip changed a natural interval")
                if fit == "paths":
                    endpoint.append((h - 0.5 * (d.sum(0) + d.sum(1))).clip(min=0))
                    single.append(h)
            if (
                v.shape != (n,)
                or not np.isfinite(v).all()
                or v.min() < -1.0e-6
                or v.max() > 1.0 + 2e-6
            ):
                raise ArithmeticError("Check prediction range")
            result[label] = v
            both.append(v)
        result[fit] = np.mean(both, axis=0)
    total = result["paths"][-1]
    for prefix, w in (
        ("endpoint", np.mean(endpoint, axis=0)),
        ("single", np.mean(single, axis=0)),
        ("uniform", np.asarray(term, float)),
    ):
        result[prefix] = totals(w * (total / w.sum() if w.sum() > 0 else 0))
        if abs(result[prefix][-1] - total) > 2.0e-6:
            raise ArithmeticError("Changed normalization")
    return np.stack([result[k] for k in FIELDS])


def serve(cost, cap, values):
    if values.shape != (len(FIELDS), 1 << len(cost)):
        raise ValueError("Check comparison methods")
    all_plans = search(cost, cap, values)
    v = values[0]
    tab = v[intervals(len(cost))]
    local, optimal = contiguous(cost, cap, tab)
    density = np.argsort(-(v[1 << np.arange(len(cost))] / cost), kind="stable")
    small = ordered(cost, cap, np.stack([greedy(cost, v), density]))
    if optimal > all_plans.value[0] + 1.0e-9 or np.any(
        v[small].sum(1) > all_plans.value[0] + 1.0e-9
    ):
        raise ArithmeticError("Restricted search exceeded unrestricted")
    masks = np.vstack((all_plans.masks, local, small))
    validate(cost, cap, masks)
    return masks
