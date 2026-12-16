"""Check one-symbol certificates against all transmitters and all receiver codes."""

import gzip
import json
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .channel import VIEWS, Entry, verify_file
from .channel_math import LOG2_HI, LOG2_LO, ceiling, natural, rounded
from .channel_rates import CENTI, GRID, PLACES, RATES
from .channel_rates import verify as check_rates
from .channel_verify import DEFAULT
from .menu_bound import ratio, require
from .signal_game import (
    ERRORS,
    PER,
    budget,
    dot,
    evaluate,
    groups,
    integers,
    main_decoders,
    oracle,
    unpack,
)

TARGET = Path(__file__).resolve().parents[1] / "output/signal-laws.json.gz"
BUDGETS = (50, 90, 100)


def capacity(k, e):
    """Integer bounds in 10**-12 bits on symmetric channel capacity."""
    require(2 <= k <= 5 and 0 <= e * k <= (k - 1) * PER, "Bad capacity arguments")
    if e * k == (k - 1) * PER:
        return (0, 0)
    # Row divergence from the uniform distribution
    a, b = natural(k * (PER - e), PER)
    c, d = natural(k * e, PER * (k - 1)) if e else (0, 0)
    return (
        max(0, (a * (PER - e) + c * e) * GRID // (PER * LOG2_HI)),
        ceiling((b * (PER - e) + d * e) * GRID, PER * LOG2_LO),
    )


def range_limit(k, rate):
    """Last integer error not excluded by the necessary capacity test."""
    a, b = 0, (k - 1) * PER // k
    require(capacity(k, a)[0] >= rate[1] and capacity(k, b)[1] < rate[0], "Unresolved endpoints")
    while b - a > 1:
        m = (a + b) // 2
        minimum, h = capacity(k, m)
        if h < rate[0]:
            b = m
        elif minimum >= rate[1]:
            a = m
        else:
            raise ArithmeticError("Capacity interval intersects rate uncertainty")
    return a, b


def bracket(costs, centi):
    budget = Fraction(centi, 100)
    require(0 in costs and max(costs) > 0, "Missing endpoints")
    feasible = [k for k, x in costs.items() if x <= budget]
    if not feasible:
        return None, 0
    a = max(feasible)
    larger = [k for k in costs if k > a]
    return a, min(larger, default=None)


def extra(costs, centi):
    a, b = bracket(costs, centi)
    if a is not None and b is not None and b - a > 1:
        return (a + b) // 2
    return None


def separation(partition, channel, denom, labels, prices):
    # Recompute phase I with zero work price and true, unrestricted sender.
    p = integers(prices)
    gap = -dot(p[1:], budget(denom, channel))
    for group, decoder in zip(partition, labels, strict=True):
        gap += oracle(group, channel, (0, *p[1:]), decoder)[0]
    require(gap > 0, "No separation")
    return gap


def verify_row(partition, denom, entry):
    shared = entry["shared"]
    view = shared["view"]
    ch, laws, prices = unpack(shared)
    report, (lo, hi) = evaluate(partition, ch, denom, laws, prices)
    require(lo == hi, "Untight solution")
    fixed = main_decoders(laws)
    answer = entry["selected"]
    static = dict(view=view, size=ch.size, errors=ch.errors)
    if "separator" in answer:
        separation(partition, ch, denom, fixed, [ratio(x) for x in answer["separator"]])
        static.update(feasible=0, cost_with_fallback=8.0, fixed="", extra="", shared=float(hi))
    else:
        rule, choices, rates = unpack(answer)
        require(rule == ch and answer["view"] == view, "Wrong fixed code")
        _, (lb, ub) = evaluate(partition, ch, denom, choices, rates, fixed)
        require(lb == ub >= hi, "Worse feasible scope has a smaller optimum")
        static.update(
            feasible=1,
            cost_with_fallback=float(ub),
            fixed=float(ub),
            extra=float(ub - hi),
            shared=float(hi),
        )
    result = dict(view=view, size=ch.size, errors=ch.errors, **report)
    if ch.size > 1:
        minimum, h = capacity(ch.size, ch.errors)
        result.update(capacity_low=rounded(minimum, PLACES), capacity_high=rounded(h, PLACES))
    else:
        result.update(capacity_low="0", capacity_high="0")
    result.update({f"within_{b}": int(hi * 100 <= b) for b in CENTI})
    return result, static, hi


def diagnostics(costs, linear, rates):
    required = {(v, k, 0) for v in VIEWS for k in range(1, 6)}
    required.update(("span", k, e) for k, levels in ERRORS.items() for e in levels)
    require(required <= set(costs), "Incomplete noise grid")
    require(all((e == 0 or v == "span" and k in ERRORS) for v, k, e in costs), "Extra condition")
    minima = []
    for view in VIEWS:
        values = [costs[view, k, 0] for k in range(1, 6)]
        require(
            values[0] == linear[view, "protected"][0]
            and values[-1] == linear["request", "protected"][1]
            and values == sorted(values, reverse=True),
            "Wrong cardinality bounds",
        )
        for b in CENTI:
            smallest = next(k for k in range(1, 6) if 100 * values[k - 1] <= b)
            minima.append(
                dict(
                    view=view,
                    centi=b,
                    minimum=smallest,
                    before=float(values[smallest - 2]) if smallest > 1 else "",
                    after=float(values[smallest - 1]),
                )
            )
    for k in range(1, 6):
        order = [costs[v, k, 0] for v in VIEWS]
        require(order == sorted(order, reverse=True), "Information ordering")
    limits = []
    for k in ERRORS:
        series = {e: cost for (v, t, e), cost in costs.items() if v == "span" and k == t}
        values = [series[e] for e in sorted(series)]
        require(
            values == sorted(values) and values[-1] == linear["span", "protected"][1],
            "Noise monotonicity",
        )
        for b in CENTI:
            left, right = bracket(series, b)
            if b in BUDGETS:
                require(extra(series, b) is None, "Unresolved primary threshold")
            rate = rates["span", b]
            a, z = range_limit(k, rate)
            if left is not None:
                require(left <= a, "Feasible result violates capacity")
            limits.append(
                dict(
                    size=k,
                    centi=b,
                    feasible=left,
                    impossible=right,
                    cost_left=float(series[left]) if left is not None else "",
                    cost_right=float(series[right]) if right is not None else "",
                    rate_low=rounded(rate[0], PLACES),
                    rate_high=rounded(rate[1], PLACES),
                    capacity_last=a,
                    capacity_first_excluded=z,
                )
            )
    return minima, limits


def verify(source, information, trial, verbose=False):
    require(
        trial["version"] == 1
        and trial["table"] == sha256(source).hexdigest()
        and trial["rates"] == sha256(information).hexdigest(),
        "Wrong archives",
    )
    data = json.loads(gzip.decompress(source))
    _, linear = verify_file(data)
    _, rates = check_rates(source, json.loads(gzip.decompress(information)))
    cases = [Entry.from_json(v) for v in data["histogram"]]
    inputs = {view: groups(cases, view) for view in VIEWS}
    items = []
    fixed = []
    costs = {}
    for entry in trial["reports"]:
        view = entry["shared"]["view"]
        report, static, value = verify_row(inputs[view], data["denom"], entry)
        key = (view, report["size"], report["errors"])
        require(key not in costs, "Repeated condition")
        costs[key] = value
        if verbose:
            print(*key, round(float(value), 10), flush=True)
        items.append(report)
        fixed.append(static)
    minimum, limits = diagnostics(costs, linear, rates)
    return dict(
        signal_costs=items, signal_fixed=fixed, signal_minimum=minimum, signal_limits=limits
    )


def main(file=TARGET, table=DEFAULT, info=RATES):
    src = json.loads(gzip.decompress(Path(file).read_bytes()))
    result = verify(Path(table).read_bytes(), Path(info).read_bytes(), src, True)
    print(
        "verified",
        len(result["signal_costs"]),
        "exact shared-message optima and",
        len(result["signal_fixed"]),
        "fixed-decoder checks",
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
