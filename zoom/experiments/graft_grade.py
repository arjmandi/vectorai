"""Compare purchased readings with full, fixed and privileged alternatives."""

import numpy as np

from src.enumeration_addresses import Surface, unpack
from src.enumeration_metrics import measure, stats
from src.graft import MAIN, METHODS
from src.graft_grade import ceiling, fixed, intervals
from src.revision_area import LEVELS
from src.rungs_grade import rate
from src.tally_grade import expansion
from src.tally_io import identity
from src.vertex_study import verify

from .common import write
from .graft_display import TRACE, displays
from .graft_fit import check, purchases
from .referral_grade import truth
from .rungs_grade import load as old_paid
from .tally_display import replies
from .tally_select import data_for, frozen

PRIMARY = (MAIN, 500, "discount")


def trace(data, surfaces, gold):
    with np.load(TRACE) as t:
        if str(t["ids"]) != identity(data):
            raise ArithmeticError("Changed IDs")
        span = unpack(t["ptr"], t["span"], len(data))
        values = t["delta"]
        v, w, s, d, _, _ = t["summary"].T
    tally = []
    empty = []
    for x, g, block in zip(surfaces, gold, span, strict=True):
        names = x.names(block)
        if len(names) != len(block):
            raise ArithmeticError("Unexpected duplicate")
        tally.extend(k in g for k in names)
        empty.append(not g)
    if len(tally) != len(values):
        raise ArithmeticError("Mismatch between questions and references")
    ids = np.repeat(np.arange(len(data)), list(map(len, span)))
    g = np.bincount(ids, weights=values * tally, minlength=len(data)) + v * empty - w
    return s, d, g


def calibration(s, d, g, alpha, estimated, paid, groups, delta):
    out = []
    forecast = (1 - alpha) * s - alpha * d
    discounted = (1 - alpha) * estimated[:, 0].clip(min=0) - alpha * estimated[:, 1].clip(min=0)
    for name, p in groups.items():
        for label, chosen in (("all", p), ("paid", p & paid), ("skipped", p & ~paid)):
            if not chosen.any():
                continue

            def total(x, chosen=chosen):
                return x[chosen].sum()

            good = g[chosen] > 1e-10
            bad = g[chosen] < -1e-10
            out.append(
                dict(
                    scope=name,
                    subset=label,
                    n=chosen.sum(),
                    gain=total(s),
                    loss=total(d),
                    fitted=total(forecast),
                    observed=total(g),
                    prior=total(discounted),
                    signed=total(estimated[:, 2]),
                    improve=good.sum(),
                    damage=bad.sum(),
                    hits=total(delta[:, 0]),
                    returned=total(delta[:, 1]),
                    sets=total(delta[:, 5]),
                )
            )
    return out


def main():
    check()
    verify("GRAFT-GRADE-CODE.sha256")
    data = data_for("valid")
    bill, paid, alpha, predicted = purchases(data)
    display = displays(data)
    standard = replies(data)
    settings = frozen()
    _, _, exits = old_paid(data)
    refs, groups, masks = truth(data)
    surfaces = [Surface.from_request(r.x) for r in data]

    def evaluate(items):
        return np.array([measure(s, g, a) for s, g, a in zip(surfaces, refs, items, strict=True)])

    small = bill[:, 0]
    large = bill[:, 1]
    central = {k: evaluate(standard[k + "_center"]) for k in settings}
    prices = {k: large // 12 * v.depth for k, v in settings.items()}
    for k in METHODS:
        v = evaluate(display[k + "_center"])
        if k == "switch":
            if not np.array_equal(v, central["count12"]):
                raise ArithmeticError("Switched method changed")
            continue
        central[k] = v
        prices[k] = small + large if k in ("mean", "fused") else small
    keys = list(central)
    raw = np.stack([rate(central[k]) for k in keys], axis=1)
    cost = np.stack([prices[k] for k in keys], axis=1)
    base = central["small"]
    post = central["fused"]
    depth = exits[MAIN, 500, "index"]
    alternative = np.stack([central[f"count{k}"] for k in (4, 8, 12)], 1)[
        np.arange(len(depth)), depth
    ]
    frozen_rows = []

    def record(target, rule, q, budget, spend, reply, npaid):
        for scope, m in masks.items():
            target.append(
                dict(
                    rule=rule,
                    size=q,
                    budget=budget,
                    scope=scope,
                    paid=npaid[m].sum(),
                    operations=spend[m].sum(),
                    work=spend[m].sum() / large[m].sum(),
                    **stats(reply[m]),
                )
            )

    for k in keys:
        record(
            frozen_rows,
            k,
            0,
            0,
            prices[k],
            central[k],
            np.full(len(data), k in ("fused", "mean"), bool),
        )
    record(
        frozen_rows,
        "depth",
        MAIN,
        500,
        large // 3 * (depth + 1),
        alternative,
        np.zeros(len(base), bool),
    )
    write("graft_static", frozen_rows)
    rows = []
    zoom = []
    steps = []
    frontier = []
    readers = {k: rate(central[k]) for k in ("small", "fused", "count12")}
    readers["depth"] = rate(alternative)
    for (q, b, r), p in paid.items():
        charge = small + p * large
        answer = np.where(p[:, None], post, base)
        record(rows, r, q, b, charge, answer, p)
        if (q, b) == (MAIN, 500):
            readers[r] = rate(answer)
        if r != "discount":
            continue
        top, i, j, z = fixed(
            raw.sum(0, keepdims=True), cost.sum(0, keepdims=True), np.array([charge.sum()])
        )
        upper = ceiling(readers["small"], readers["fused"], large, large[p].sum())
        f1 = stats(answer)["em_f1"]
        if upper["exact"] < f1 - 1.0e-10:
            raise ArithmeticError("Privileged solution below realized one")
        frontier.append(
            dict(
                size=q,
                budget=b,
                paid=p.sum(),
                work=charge.sum() / large.sum(),
                first=keys[i[0]],
                second=keys[j[0]],
                fraction=z[0],
                fixed=top[0],
                actual=f1,
                **upper,
            )
        )
        for mode in ("fused", "mean", "switch") if (q, b) == (MAIN, 500) else ("fused",):
            previous = None
            for level, _ in LEVELS:
                blocks = [
                    display[(mode if use else "small") + "_" + level][j] for j, use in enumerate(p)
                ]
                v = evaluate(blocks)
                if level == "center" and mode == "fused" and not np.array_equal(v, answer):
                    raise ArithmeticError("Display and score differ")
                info = dict(size=q, budget=b, rule=mode, level=level)
                zoom.append(dict(**info, work=charge.sum() / large.sum(), **stats(v)))
                if previous is not None:
                    delta = expansion(surfaces, refs, previous, blocks)
                    if delta["unstable"]:
                        raise ArithmeticError("Earlier address lost")
                    steps.append(dict(**info, **delta))
                previous = blocks
    write("graft_scores", rows)
    write("graft_frontier", frontier)
    write("graft_views", zoom)
    write("graft_expansions", steps)
    s, d, g = trace(data, surfaces, refs)
    write(
        "graft_reliability",
        calibration(s, d, g, alpha, predicted, paid[PRIMARY], masks, post - base),
    )
    print("locked methods graded", len(rows), flush=True)
    ci = intervals(groups, raw, cost, small + paid[PRIMARY] * large, readers)
    write("graft_effects", ci)
    print("done", len(ci), flush=True)


if __name__ == "__main__":
    main()
