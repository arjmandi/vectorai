"""Grader-side ablation. Compare all paid first choices before the shared lift."""

import json
import resource
from time import perf_counter as clock

import numpy as np
import torch
from cavity_wire import predict, read
from cone_metric import geometry
from drop_planes import inputs
from front_read import ARMS, SHEET, complete, packed
from front_write import RATES, STYLES
from modifier_wire import dictionary
from qa_rate import combine
from qa_report import draws, gain
from relation_fit import loaded as weights
from relation_law import model
from relation_order_fit import loaded as order
from scope_sources import prepare
from surface_fit import ROOT
from surface_grade import decoded
from turn_public import assets

from common import save_csv, save_json


def summarize(rows, styles=STYLES, arms=ARMS):
    table = []
    checks = []
    for cap in RATES:
        scored = {}
        for style in styles:
            measurement = {}
            for arm in arms:
                r = [
                    x for x in rows if x["kind"] == style and x["method"] == arm and x["cap"] == cap
                ]
                weights = draws([x["group"] for x in r], 456712)
                k = weights @ np.array([x["n"] for x in r])
                measurement[arm] = 100 * (weights @ np.array([x["correct"] for x in r])) / k
                keys = (
                    "n",
                    "correct",
                    "excluded",
                    "match",
                    "unique",
                    "wrong_unique",
                    "support",
                    "denial",
                    "errors_inside",
                )
                table.append(
                    dict(
                        cap=cap,
                        kind=style,
                        method=arm,
                        **{key: sum(x[key] for x in r) for key in keys},
                    )
                )
            scored[style] = measurement
            checks.append(
                dict(
                    cap=cap,
                    contrast=style,
                    **gain(measurement, "field", [x for x in arms if x != "field"], 1, 6),
                )
            )
        checks.append(
            dict(
                cap=cap,
                contrast="writer",
                **gain({k: t["field"] for k, t in scored.items()}, "checked", ["base"], 1, 6),
            )
        )
    return table, checks


def score(pkt, p, q, raw, info, tok):
    g = pkt["g"]
    region = p["groups"][g]
    ids = region[np.arange(len(g)), q.argmax(1)]
    correct = raw == ids
    truth = region == raw[:, None]
    _, _, nominal, _ = geometry(p, pkt)
    exact = (nominal & truth).any(1)
    unique = nominal.sum(1) == 1
    inside = np.zeros(len(g), bool)
    for a, b in info["supports"]:
        inside[a:b] = True
    support = int(correct[inside].all())
    denial = int(all(correct[a:b].all() for a, b in info["spans"]["adv"]))
    fail = np.flatnonzero(~correct)
    sample = None
    if len(fail):
        j = int(fail[0])
        sample = dict(
            j=j, truth=decoded(tok, raw[j : j + 1])[:40], got=decoded(tok, ids[j : j + 1])[:40]
        )
    return dict(
        n=len(raw),
        correct=int(correct.sum()),
        excluded=int((~truth.any(1)).sum()),
        match=int(exact.sum()),
        unique=int(unique.sum()),
        wrong_unique=int((unique & ~exact).sum()),
        support=support,
        denial=denial,
        errors_inside=int((~correct & inside).sum()),
        failure=sample,
    )


def main():
    t0 = clock()
    torch.set_num_threads(1)
    sheet = json.loads(SHEET.read_text())["rows"]
    tok, p, d = inputs()
    p = combine({**p, **assets()})
    p.update(order())
    public = model(d, weights())
    seen, metadata = prepare(tok)
    bank = dictionary(tok)
    results = []
    for row, style, method in complete(sheet):
        i, v, cap = row["i"], row["version"], row["cap"]
        info = metadata["dev"][i]
        buf = packed(row, style, method)
        key, pkt, _ = read(buf, p, bank)
        t = clock()
        prob, meta = predict(key, pkt, p, public)
        elapsed = clock() - t
        stats = score(pkt, p, prob, seen["dev"][i][v], info, tok)
        results.append(
            dict(
                i=i,
                version=v,
                group=info["group"],
                cap=cap,
                kind=style,
                method=method,
                seconds=elapsed,
                calls=meta["calls"],
                **stats,
            )
        )
        if len(results) % 88 == 0:
            print(len(results), round(clock() - t0, 2), flush=True)
    table, checks = summarize(results)
    save_csv(ROOT / "front-screen.csv", table)
    save_csv(ROOT / "front-screen-comparisons.csv", checks)
    save_json(
        ROOT / "front-screen.json",
        dict(
            rows=results,
            seconds=clock() - t0,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


if __name__ == "__main__":
    main()
