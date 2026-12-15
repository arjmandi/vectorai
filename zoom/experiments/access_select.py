"""Choose an inspection policy with no outcome from the other nine communities."""

import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.access_rank import (
    DEPTHS,
    DIRECT,
    FEES,
    IMMEDIATE,
    INTEGRATED,
    SIZES,
    UPDATE,
    Access,
    Policy,
    buy,
    sorting,
)
from src.data import OUT
from src.nano_order import NAMES
from src.review_discount import labels

from .common import write
from .forum_bids import datasets
from .forum_index import DEV

DEST = OUT / "forum" / "access"
GRADIENT = (*IMMEDIATE, *INTEGRATED, "unmoved")


def fit(data, held=None):
    if any(name not in DEV for name in data):
        raise ValueError("Calibration must use development communities")
    inputs = [v for k, v in data.items() if k != held]
    return Access.fit(
        np.vstack([x.positions for x, _ in inputs]),
        np.vstack([x.bcost for x, _ in inputs]),
        np.vstack([labels(g.y, g.count) for _, g in inputs]),
        np.vstack([g.y for _, g in inputs]),
        np.vstack([x.full for x, _ in inputs]),
    )


def order(stage, score, seen, readout, full, law):
    if readout == "tree":
        u = np.where(seen, full, stage.tree)
        return sorting(stage.ids, u, seen, readout)
    return stage.order(score, seen, law, readout)


def shared_results(stage, score):
    # Offline only. Direct tree outputs are never used before the corresponding observation.
    return stage.rescore(score, np.ones_like(score, bool), "pooled", "tree")


def scan(task, stage, y, g):
    rows = []
    observed = shared_results(stage, y)
    timings = []
    for law in SIZES:
        names = (*IMMEDIATE, *INTEGRATED, *DIRECT)
        saved = {}
        for name in names:
            start = clock()
            saved[name] = stage.bids(name, law)
            timings.append(
                dict(task=task, law=law, buyer=name, questions=len(y), seconds=clock() - start)
            )
        for waves in (1, 2, 4):
            for name in names if waves == 1 else UPDATE:
                for price in FEES:
                    policy = Policy(name, law, price, waves, "paid")
                    init = saved["spot" if name == "unmoved" else name]
                    mask, values, counts = buy(stage, policy, 0.5, lambda pick: y[pick], first=init)
                    n = mask.sum(-1)
                    fee = (stage.fee * mask).sum(-1)
                    orders = np.stack(
                        [order(stage, values, mask, h, observed, law) for h in DEPTHS], axis=1
                    )
                    grade = g.evaluate(orders).mean(0)
                    for h, row in zip(DEPTHS, grade, strict=True):
                        k = Policy(name, law, price, waves, h)
                        rows.append(
                            dict(
                                task=task,
                                code=k.encode(),
                                name=name,
                                law=law,
                                power=price,
                                waves=waves,
                                readout=h,
                                n=len(y),
                                calls=n.mean(),
                                tokens=fee.mean(),
                                **dict(zip(NAMES, row, strict=True)),
                            )
                        )
    return rows, timings


def select(df):
    ordered = df.sort_values(["ndcg10", "tokens", "code"], ascending=[False, True, True])
    gradient = ordered.name.isin(GRADIENT)
    primary = ordered[gradient].iloc[0]
    same = (ordered.law == primary.law) & (ordered.readout == primary.readout)
    single = ordered.waves == 1
    specific = ordered.power == primary.power

    def first(keep):
        return ordered[keep].iloc[0].code

    chosen = {
        "gradient": primary.code,
        "direct": first(~gradient),
        "all": ordered.iloc[0].code,
        "spot": first(ordered.name == "spot"),
        "area": first(ordered.name == "area"),
        "integral": first(ordered.name.isin(INTEGRATED)),
        "updated": first((ordered.name == "spot") & ~single),
        "blind": first(ordered.name == "unmoved"),
        "opening": first(gradient & single),
        "control": first((~gradient) & same),
        "posterior": first(gradient & (ordered.readout == "bayes")),
        "primary_spot": first((ordered.name == "spot") & same & specific & single),
        "primary_prior": first((ordered.name == "prior") & same & specific & single),
        "primary_area": first((ordered.name == "area") & same & specific),
        "matched_update": first((ordered.name == "spot") & same & specific & (ordered.waves == 2)),
        "matched_blind": first(
            (ordered.name == "unmoved") & same & specific & (ordered.waves == 2)
        ),
        "primary_coarse": first((ordered.name == "coarse") & same & specific),
    }
    for arm, k in chosen.items():
        t = ordered[ordered.code == k].iloc[0]
        print(arm, k, round(t.ndcg10, 6), round(t.tokens, 2), flush=True)
    return chosen


def run():
    data = datasets("full")
    rows = []
    timing = []
    for task, (x, g) in data.items():
        start = clock()
        net = fit(data, task)
        mid = clock()
        stage = net.stage(x.ids, x.positions, x.bcost)
        r, h = scan(task, stage, x.full, g)
        rows.extend(r)
        timing.extend(h)
        print(task, len(r), round(mid - start, 2), round(clock() - mid, 2), flush=True)
    d = pd.DataFrame(rows)
    grouping = ["code", "name", "law", "power", "waves", "readout"]
    assert d.groupby(grouping).size().eq(len(DEV)).all()
    results = d.groupby(grouping, as_index=False)[["calls", "tokens", *NAMES]].mean()
    write("access_dev_tasks", rows)
    write("access_dev_clock", timing)
    write("access_dev", results.to_dict("records"))
    chosen = select(results)
    model = fit(data)
    model.save(DEST)
    (DEST / "methods.json").write_text(json.dumps(chosen, indent=2, sort_keys=True) + "\n")
    x = data[DEV[0]][0]
    z = Access.load(DEST).stage(x.ids, x.positions, x.bcost)
    y = model.stage(x.ids, x.positions, x.bcost)
    np.testing.assert_array_equal(y.tree, z.tree)
    np.testing.assert_array_equal(shared_results(z, x.full), shared_results(y, x.full))


if __name__ == "__main__":
    run()
