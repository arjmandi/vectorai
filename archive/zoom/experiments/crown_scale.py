"""Price changes after a count forecast. Test the envelope even when it could be skipped."""

import argparse
from collections import Counter, defaultdict

import numpy as np

from src.census_positions import positions
from src.chord import chord, field
from src.crown import forecasts, solve
from src.membership import endpoints
from src.vertex_study import verify

from .census_scale import FLOOR, KINDS, PRICES, SIZES
from .common import write
from .enumeration_fetch import verify as check_source
from .referral_fit import read

FAMILIES = (*KINDS, "early", "middle", "unequal", "concave")
TRACK = (
    "pairs",
    "comparisons",
    "slope_tests",
    "merges",
    "overlaps",
    "doubles",
    "fragments",
    "violations",
    "dominated",
    "bypass",
)


def checks():
    for path in (
        "CROWN-PLAN",
        "CROWN-EXACT",
        "CROWN-EXACT-RESULTS",
        "CROWN-SCALE",
        "CHORD-CODE",
        "CENSUS-EXPANSION",
    ):
        verify(path + ".sha256")


def modes(n):
    return ["ordinary", *[k for k, _ in forecasts(n)]]


def review(fast, reference, k):
    row = fast.winners[k]
    w = row["prior"]
    if not np.array_equal(fast.data["logz"], reference.logz):
        raise ArithmeticError("Wrong partition")
    panel = fast.panel(k)
    full = reference.plan(w)
    short = panel.plan(w)
    p, e = reference.probabilities(w)
    q, f = panel.probabilities(w)
    if e != f:
        raise ArithmeticError("Different silence")
    winner = int(np.argmax(p))
    at = tuple(reference.spans[winner])
    chosen = row["i"], row["stop"]
    gap = abs(float(p[winner]) - row["posterior"])
    result = Counter(
        different=int(at != chosen),
        identical=int(at == chosen),
        changed=0,
        same_sets=0,
        comparisons_price=0,
    )
    worst = 0.0
    for t in PRICES:
        i = full.choose(t)
        j = short.choose(t)
        if not np.array_equal(reference.spans[i], panel.spans[j]):
            result["changed"] += 1
        if set(map(tuple, reference.spans[i])) == set(map(tuple, panel.spans[j])):
            result["same_sets"] += 1
        result["comparisons_price"] += 1
        a = p[i].sum() - len(i) * t if len(i) else e - t
        b = q[j].sum() - len(j) * t if len(j) else e - t
        worst = max(worst, abs(float(a - b)))
    if gap > 1e-9 or worst > 1e-9:
        raise ArithmeticError("Different objective")
    return result, dict(
        gap=gap,
        objective=worst,
        ref_i=int(at[0]),
        ref_stop=int(at[1]),
        ans_i=chosen[0],
        ans_stop=chosen[1],
    )


def track(row, n):
    levels = (n - 1).bit_length()
    if row["pairs"] > n * (1 + levels) or row["violations"] or row["fragments"] > 2 * n * levels:
        raise ArithmeticError("Check envelope bound")
    out = {k: row[k] for k in TRACK}
    out["scored"] = row["pairs"] + 2 * row["comparisons"]
    diff = abs(row["posterior"] - row["score"])
    direct_gap = abs(row["posterior"] - row.get("direct", row["posterior"]))
    if max(diff, direct_gap, row["above"] - row["posterior"]) > 1e-5:
        raise ArithmeticError("Reevaluation differs")
    out["linear_check"] = int("direct" in row)
    out["linear_changed"] = int(
        "direct" in row and (row["i"], row["stop"]) != (row["direct_i"], row["direct_stop"])
    )
    return out, dict(
        longest=row["longest"],
        discrepancy=diff,
        linear_gap=direct_gap,
        shortfall=max(0.0, row["above"] - row["posterior"]),
    )


def real():
    verify("ENUMERATION-ENDS.sha256")
    check_source("MultiSpanQA_expand_data.zip")
    data, raw = read("reserve")
    total = defaultdict(Counter)
    maxima = defaultdict(Counter)
    for z in raw:
        s = endpoints(z, 0.75)
        fast = solve(s)
        ref = chord(s)
        for k, name in enumerate(modes(len(s))):
            fields, bounds = track(fast.winners[k], len(s))
            decisions, errors = review(fast, ref, k)
            item = total[name]
            item.update(fields)
            item.update(decisions)
            item.update(
                requests=1,
                words=len(s),
                full=len(s) * (len(s) + 1) // 2,
                old_rows=len(ref.spans),
                price_rows=fast.data["rows"],
                price_pairs=fast.data["exact"],
            )
            if not fields["bypass"]:
                item.update(needed=1, paid=fields["scored"])
            for key, number in {
                **bounds,
                "gap": errors["gap"],
                "objective": errors["objective"],
            }.items():
                maxima[name][key] = max(maxima[name][key], number)
    if len(data) != 1574:
        raise ArithmeticError("Check reserve identity")
    results = []
    for name, item in total.items():
        for key in ("needed", "paid"):
            item.setdefault(key, 0)
        results.append(dict(forecast=name, **item, **maxima[name]))
        print(name, item["different"], item["changed"], item["needed"], flush=True)
    write("crown_real", results)


def synthetic(start=0, limit=1000000):
    high = []
    queries = []
    small = []
    for n in SIZES:
        if not start <= n <= limit:
            continue
        for kind in FAMILIES:
            s = field(kind, n)
            check = n <= 256
            fast = solve(s, keep=check)
            high.append(
                dict(
                    field=kind,
                    n=n,
                    intervals=n * (n + 1) // 2,
                    **{k: fast.data[k] for k in ("rows", "passed", "tests", "exact")},
                )
            )
            if check:
                ref = positions(s, FLOOR, dense=True)
            for k, name in enumerate(modes(n)):
                row = fast.winners[k]
                fields, maxima = track(row, n)
                i, j = row["i"], row["stop"]
                queries.append(
                    dict(
                        field=kind,
                        n=n,
                        forecast=name,
                        **fields,
                        **maxima,
                        first=i,
                        stop=j,
                        posterior=row["posterior"],
                        outside=row["prior"][0],
                        above=row["above"],
                        direct_i=row.get("direct_i", ""),
                        direct_stop=row.get("direct_stop", ""),
                    )
                )
                if check:
                    counts, compare = review(fast, ref, k)
                    small.append(dict(field=kind, n=n, forecast=name, **counts, **compare))
            print(n, kind, fast.data["rows"], queries[-1]["scored"], flush=True)
    write("crown_prices", high)
    write("crown_queries", queries)
    write("crown_dense", small)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work", choices=("reserve", "synthetic"))
    args = parser.parse_args()
    checks()
    if args.work == "reserve":
        real()
    else:
        synthetic()


if __name__ == "__main__":
    main()
