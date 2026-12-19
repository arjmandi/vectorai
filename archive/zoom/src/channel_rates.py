"""Verify a conditional rate bound and construct a feasible channel with integer arithmetic."""

import gzip
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from .channel import (
    COST,
    NAMES,
    SCALE,
    TARGETS,
    VIEWS,
    Entry,
    coefficients,
    unpack_policy,
    verify_file,
)
from .channel_math import LOG2_HI, LOG2_LO, UNIT, ceiling, decay, natural, rounded
from .channel_verify import DEFAULT
from .menu_bound import require

RATES = Path(__file__).resolve().parents[1] / "output/channel-rates.json.gz"
CENTI = (50, 75, 90, 100, 125, 150, 200, 400)
Q = 10**30
PRICE = 10**15
MIX = 10**28
PLACES = 12
GRID = 10**PLACES
CHARGE = SCALE * PRICE


def quantize(weights):
    """Integer probabilities summing to Q. Never assign positive mass at a zero."""
    total = sum(weights)
    require(total > 0 and min(weights) >= 0, "Invalid weights")
    units = [int(x * Q // total) for x in weights]
    units[weights.index(max(weights))] += Q - sum(units)
    require(min(units) >= 0, "Negative probability")
    return units


def interior(cases, records):
    (record,) = (r for r in records if r["view"] == "request" and r["rule"] == "strict")
    weights, _ = unpack_policy(record)
    unique = sorted({v.rows() for v in cases})
    return {
        label: quantize([group.get(a, 0) for a in range(len(COST))])
        for label, group in zip(unique, weights, strict=True)
    }


@dataclass(frozen=True)
class Experiment:
    view: str
    denom: tuple
    order: tuple
    rows: list
    safe: list

    def limits(self, centi):
        return [v * (SCALE // 100) for v in (self.denom[0] * centi, *self.denom)]


def prepare(cases, denominators, strict, view):
    rows = coefficients(cases, view)
    order = tuple(sorted({g for g, n, v in rows}))
    require(sum(n for g, n, v in rows) == denominators[0], "Wrong weights")
    return Experiment(view, tuple(denominators), order, rows, [strict[v] for g, n, v in rows])


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def prices_and_actions(costs, prior):
    """Lower partition price, upper likelihood ratios and candidate Gibbs row."""
    shift = min(costs)
    ends = [decay(x - shift, CHARGE) for x in costs]
    weighted = [x * pair[0] for x, pair in zip(prior, ends, strict=True)]
    small = sum(weighted)
    large = sum(x * pair[1] for x, pair in zip(prior, ends, strict=True))
    require(small > 0, "Insufficient precision for the trial law")
    lower = shift * UNIT // CHARGE - natural(large, Q * UNIT)[1]
    ratios = [ceiling(end * Q * UNIT, small) for _, end in ends]
    return lower, ratios, quantize(weighted)


def lower_bound(game, centi, price, priors):
    require(
        len(price) == 5 and all(type(x) is int and 0 <= x <= 1000 * PRICE for x in price),
        "Need five nonnegative bounded price integers",
    )
    require(
        len(priors) == len(game.order)
        and all(
            len(p) == len(COST) and all(type(x) is int and x >= 0 for x in p) and sum(p) == Q
            for p in priors
        ),
        "Invalid trial law",
    )
    by_group = dict(zip(game.order, priors, strict=True))
    mass = defaultdict(int)
    totals = defaultdict(lambda: [0] * len(COST))
    candidate = []
    lower = -(ceiling(dot(price, game.limits(centi)) * UNIT, CHARGE))
    for group, n, table in game.rows:
        costs = [dot(price, row) for row in table]
        gain, ratios, action = prices_and_actions(costs, by_group[group])
        candidate.append(action)
        mass[group] += n
        lower += n * gain
        for a, val in enumerate(ratios):
            totals[group][a] += n * val
    correction = sum(
        m * natural(max(m * UNIT, max(totals[g])), m * UNIT)[1] for g, m in mass.items()
    )
    return max(0, lower - correction), correction, candidate


def assess(rows, probabilities, unit):
    fees = [0] * 5
    volume = [0] * len(COST)
    for (_, n, table), p in zip(rows, probabilities, strict=True):
        require(
            len(p) == len(COST) and all(type(x) is int and x >= 0 for x in p) and sum(p) == unit,
            "Inadmissible conditional channel",
        )
        for a, x in enumerate(p):
            if x:
                val = x * n
                volume[a] += val
                for j, y in enumerate(table[a]):
                    fees[j] += val * y
    return fees, volume


def feasible(game, centi, proposal):
    """Repair *all* signed losses and the budget using a common exact fraction."""
    amounts, _ = assess(game.rows, proposal, Q)
    good, _ = assess(game.rows, game.safe, Q)
    limits = game.limits(centi)
    fraction = 0
    before = 0
    for actual, baseline, b, d in zip(
        amounts, good, limits, (game.denom[0], *game.denom), strict=True
    ):
        require(baseline < Q * b and d > 0, "Repair law lacks strict slack")
        if actual > Q * b:
            fraction = max(fraction, ceiling((actual - Q * b) * MIX, actual - baseline))
            before = max(before, Fraction(actual - Q * b, d * Q * SCALE))
    require(0 <= fraction <= MIX, "Invalid mixture")
    chosen = [
        [(MIX - fraction) * x + fraction * y for x, y in zip(p, v, strict=True)]
        for p, v in zip(proposal, game.safe, strict=True)
    ]
    ends, volume = assess(game.rows, chosen, Q * MIX)
    require(all(x <= Q * MIX * y for x, y in zip(ends, limits, strict=True)), "Unrepaired bound")
    return chosen, ends, volume, fraction, before


def info_upper(rows, chosen, unit):
    """Upper bound in units of 2**-192 nats, summed over all requests."""
    counts = defaultdict(int)
    marginals = defaultdict(lambda: [0] * len(COST))
    for (g, n, _), p in zip(rows, chosen, strict=True):
        counts[g] += n
        for j, mass in enumerate(p):
            marginals[g][j] += n * mass
    upper = 0
    for (g, n, _), p in zip(rows, chosen, strict=True):
        for j, mass in enumerate(p):
            if mass:
                hi = natural(mass * counts[g], marginals[g][j])[1]
                upper += hi * mass * n
    require(upper >= 0, "Impossible negative entropy bound")
    return ceiling(upper, unit)


def certify(game, pair):
    centi = pair["centi"]
    require(type(centi) is int and centi in CENTI and pair["view"] == game.view, "Unknown point")
    lower, correction, proposed = lower_bound(game, centi, pair["price"], pair["priors"])
    chosen, ends, volume, fraction, before = feasible(game, centi, proposed)
    unit = MIX * Q
    upper = info_upper(game.rows, chosen, unit)
    n = game.denom[0]
    lo = lower * GRID // (n * LOG2_HI)
    hi = ceiling(upper * GRID, n * LOG2_LO)
    require(0 <= lo <= hi, "Crossed bounds")
    return dict(
        view=game.view,
        budget=rounded(centi, 2),
        n=n,
        states=len(game.order),
        classes=len(game.rows),
        low=rounded(lo, PLACES),
        high=rounded(hi, PLACES),
        gap=rounded(hi - lo, PLACES),
        certified=int(hi - lo < GRID // 10_000),
        correction=rounded(ceiling(correction * GRID, n * LOG2_LO), PLACES),
        max_excess_before=float(before),
        mix=fraction / MIX,
        excess_after=0,
        reads=ends[0] / (unit * n * SCALE),
        **{a: x / (unit * n) for a, x in zip(NAMES, volume, strict=True)},
        **{
            a: -x / (unit * count * SCALE)
            for a, x, count in zip(TARGETS, ends[1:], game.denom, strict=True)
        },
        **{f"price_{k}": a / PRICE for k, a in zip(("work", *TARGETS), pair["price"], strict=True)},
    ), (lo, hi)


def check_grid(bounds):
    require(set(bounds) == {(view, c) for view in VIEWS for c in CENTI}, "Missing point")
    for v in VIEWS:
        for i, j in zip(CENTI[:-1], CENTI[1:], strict=True):
            require(bounds[v, i][1] >= bounds[v, j][0], "Nonmonotone allowance")
        for a, b, c in zip(CENTI[:-2], CENTI[1:-1], CENTI[2:], strict=True):
            require(
                (c - a) * bounds[v, b][0] <= (c - b) * bounds[v, a][1] + (b - a) * bounds[v, c][1],
                "Nonconvex rate",
            )
    for c in CENTI:
        for v, w in zip(VIEWS[:-1], VIEWS[1:], strict=True):
            require(bounds[v, c][1] >= bounds[w, c][0], "Nonmonotone observation")


def verify(source, rates, verbose=False):
    require(
        rates["version"] == 1 and rates["costs"] == sha256(source).hexdigest(),
        "Wrong input table",
    )
    data = json.loads(gzip.decompress(source))
    _, earlier = verify_file(data)
    require(all(low == high for low, high in earlier.values()), "Uncertified source")
    cases = [Entry.from_json(v) for v in data["histogram"]]
    safe = interior(cases, data["tests"])
    results = []
    bounds = {}
    for view in VIEWS:
        game = prepare(cases, data["denom"], safe, view)
        for pair in rates["points"]:
            if pair["view"] != view:
                continue
            key = (view, pair["centi"])
            require(key not in bounds, "Duplicate rate")
            budget = Fraction(pair["centi"], 100)
            require(
                earlier["request", "protected"][1] < budget < earlier[view, "protected"][0],
                "Not an interior budget",
            )
            result, bounds[key] = certify(game, pair)
            results.append(result)
            if verbose:
                print(view, result["budget"], result["low"], result["high"], flush=True)
    require(len(bounds) == len(rates["points"]), "Extra records")
    check_grid(bounds)
    return results, bounds


def main(file=RATES, table=DEFAULT):
    packed = json.loads(gzip.decompress(Path(file).read_bytes()))
    _, bounds = verify(Path(table).read_bytes(), packed, verbose=True)
    widest = max(b - a for a, b in bounds.values())
    print("verified", len(bounds), "points with largest gap", rounded(widest, PLACES), "bits")
    require(widest < GRID // 10_000, "Wide interval")


if __name__ == "__main__":
    main(*sys.argv[1:])
