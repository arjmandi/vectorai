"""Price sensitivity at several stopping patterns. Keep word and review units distinct."""

import numpy as np

from src.carry import DEPTH, MARGIN
from src.vertex_study import verify

from .common import write
from .rooted_data import tab


def expected(amounts, p, again=False):
    """Stop at a reached view or pay for every view that was reached."""
    if len(amounts) != 3 or not 0 <= p <= 1:
        raise ValueError("Check scenario")
    w = np.array([1.0, p, p * p]) if again else np.array([1 - p, p * (1 - p), p * p])
    return float(w @ np.asarray(amounts))


def sensitivity(review, base, extra, p, again):
    if len(review) != 4:
        raise ValueError("Check three cumulative costs plus full baseline")
    full = float(review[3])
    stages = review[:3]
    spent = expected(stages, p)
    original = expected(base, p, again)
    shown = expected(extra, p, again)
    if full < spent or shown < original or spent <= 0 or original <= 0:
        raise ValueError("Inconsistent totals")
    return dict(
        p=p,
        context="each" if again else "once",
        full=full,
        spent=spent,
        reference_words=original,
        shown=shown,
        word_increase=shown / original - 1,
        review_ratio=full / spent,
        break_even=(full - spent) / (shown - original) if shown > original else "",
        twice_until=(full - 2 * spent) / (2 * shown - original) if full >= 2 * spent else "",
        common_limit=full - 2 * spent if full >= 2 * spent else "",
        unit_ratio=(full + original) / (spent + shown),
    )


def main():
    verify("CARRY-RESULTS.sha256")
    verify("CARRY-NET.sha256")
    charges = tab("carry_costs")
    quality = tab("carry_quality")
    out = []
    for margin in MARGIN:
        (row,) = [
            r
            for r in charges
            if r["margin"] == margin and r["kind"] == "machine" and r["method"] == "adaptive"
        ]
        costs = [float(row["charge_" + str(k)]) for k in DEPTH] + [float(row["all_pooled"])]
        if abs(expected(costs[:3], 0.5) - float(row["pooled"])) > 1e-8:
            raise ArithmeticError("Inconsistent continuation weights")

        def words(arm, margin=margin):
            sample = [
                r
                for r in quality
                if r["margin"] == margin
                and r["kind"] == "machine"
                and r["method"] == arm
                and r["subset"] == "all"
            ]
            if tuple(int(x["depth"]) for x in sample) != DEPTH:
                raise ValueError("Invalid quality rows")
            return [float(r["total_words"]) for r in sample]

        base = words("teacher")
        displayed = words("adaptive")
        for p in (0.0, 0.25, 0.5, 0.75, 1.0):
            for again in (False, True):
                out.append(dict(margin=margin, **sensitivity(costs, base, displayed, p, again)))
    write("carry_net", out)
    print("priced", len(out))


if __name__ == "__main__":
    main()
