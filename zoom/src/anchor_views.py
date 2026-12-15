"""Map price breakpoints to fixed-budget displays with prediction-only certificates."""

import numpy as np

from .claim_anchor import Schedule, curve
from .show_evidence import add_best, optimize, ordered_view

POWERS = (0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
PRIMARY = "back"
FILLS = ("prefix", "front", "back", "front_prob", "back_prob", "sum", "sum_reverse", "sum_single")


def power(law, rates, exponent):
    if not np.isfinite(exponent) or exponent < 0 or exponent > 32:
        raise ValueError("Check probability power")
    if exponent == 0:
        return curve(law, rates, log=True)
    view = curve(law, exponent * rates)
    return Schedule(view.order, view.ends, view.costs, view.log_mass / exponent, view.log_price)


def purchasable(law, rates, caps):
    """Integer and fractional upper bounds for the original log value."""
    credit = rates * law.cost
    val, mask = add_best(credit, law.cost, caps)
    bp = power(law, rates, 0.0)
    upper = np.interp(caps, bp.costs, bp.log_mass)
    whole = bp.log_mass[0] + val
    return mask, np.minimum(0.0, whole), np.minimum(0.0, upper)


def fill(law, rates, margin, caps, rule):
    if rule not in FILLS:
        raise ValueError(rule)
    fees = law.cost
    if rule.startswith("sum"):
        value = fees * rates

        def step(k, m):
            return add_best(value, fees, k, m)[1]

        return optimize(step, caps, len(fees), rule)
    order = (
        np.lexsort((-margin, -rates))
        if rule.endswith("prob")
        else np.argsort(-rates, kind="stable")
    )
    if rule.startswith("back"):
        selected = np.ones(len(fees), bool)
        out = []
        for cap in reversed(caps):
            eligible = order[selected[order]]
            selected = ordered_view(eligible, fees, [cap])[0]
            out.append(selected)
        return np.stack(out[::-1])
    return ordered_view(order, fees, caps, strict=rule == "prefix")


def conditional(law, masses):
    """Probability of completing the required set, given that at least one mark exists."""
    log_none = np.log1p(-law.p).sum()
    if log_none == 0:
        return np.zeros(len(masses))
    return np.exp(masses) * np.expm1(log_none - np.asarray(masses)) / np.expm1(log_none)
