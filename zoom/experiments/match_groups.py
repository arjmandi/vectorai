"""Trace the exact call-vs-padding tradeoff for the public Qwen3 head schedule."""

import csv
from collections import Counter

from src.folio_data import ROOT
from src.match_budget import audit, public_budget


def frontier(heads, boundary=24):
    """Use the per-layer optimizer as a weighted-sum oracle. List supported solutions."""

    def solve(price):
        stats = audit(heads, price, boundary)
        return sum(t["calls"] for t in stats), sum(t["slots"] for t in stats)

    minimum = solve(0)
    maximum = solve(int(heads.sum() * heads.shape[1]) + 1)
    pairs = {minimum, maximum}
    ranges = [(minimum, maximum)]
    while ranges:
        x, y = ranges.pop()
        if x[0] <= y[0] + 1:
            continue
        price = (y[1] - x[1]) / (x[0] - y[0])
        mid = solve(price)
        if mid in pairs or (mid[1] - x[1]) * (x[0] - y[0]) >= (y[1] - x[1]) * (x[0] - mid[0]):
            continue
        pairs.add(mid)
        ranges.extend([(x, mid), (mid, y)])
    return sorted(pairs)


def overview(size):
    plan = public_budget(size)
    if plan.min() < 1 or plan.max() > 2500 or plan.sum() != size * 288:
        raise ArithmeticError("Unexpected quota")
    useful = int(plan.sum() + plan.size * 24)
    summary = []
    for calls, slots in frontier(plan):
        summary.append(
            dict(
                interior=size,
                small=int(plan.min()),
                large=int(plan.max()),
                useful=useful,
                calls=calls,
                slots=slots,
                overhead=slots / useful - 1,
                payload=slots * 516,
            )
        )
    rows = []
    for fee in (0, 32, 128, 512, 2048, 8192, 10**7):
        a = audit(plan, fee)
        freq = Counter(z["calls"] for z in a)
        calls = sum(k * v for k, v in freq.items())
        slots = sum(z["slots"] for z in a)
        if sum(z["useful"] for z in a) != useful or slots < useful:
            raise ArithmeticError("Incorrect grouping")
        if min(s["calls"] * fee + s["slots"] for s in summary) != calls * fee + slots:
            raise ArithmeticError("Incorrect supporting line")
        rows.append(
            dict(
                interior=size,
                fee=fee,
                calls=calls,
                slots=slots,
                useful=useful,
                payload=slots * 516,
                overhead=slots / useful - 1,
                single=freq[1],
                most=max(freq),
            )
        )
    return summary, rows


def table(tag, rows):
    with (ROOT / f"results/match_{tag}.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def main():
    sheets = [overview(n) for n in (96, 128, 192)]
    table("frontier", [v for summary, _ in sheets for v in summary])
    table("groups", [v for _, rows in sheets for v in rows])


if __name__ == "__main__":
    main()
