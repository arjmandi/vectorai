"""Hold purchases fixed while estimating the missing inputs of a stronger predictor."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.conditional import fuse
from src.data import OUT, RESULTS
from src.word_review import EXACT, POLICIES, display

from .bid_data import Audit, Review
from .bid_eval import DEPTHS, LEVELS, combine, family, top
from .bid_fit import Sensor
from .common import write
from .conditional_fit import CHOICE, Inference, ensemble
from .fragment_fit import rows
from .hop_data import titles

SELECTION = OUT / "conditional-selection.json"
RULES = ("local", "blend", "teacher")
CLOCK = time.perf_counter


def masks(data):
    planner = data.planner("feedback")
    none = np.zeros(data.fee.shape, bool)
    yield "base", "none", 0, "endpoint", none
    yield "base", "every", 32, "endpoint", ~none
    for rule in ("early", "rank", "change", "rate"):
        for k in DEPTHS:
            if rule == "rate":
                gain = planner.gain("change") / planner.fee
                order = np.argsort(-gain, axis=1, kind="stable")
                use = none.copy()
                use[planner.rows, order[:, :k]] = True
            else:
                use = planner.fixed(k, rule)
            yield rule, "fixed", k, "static", use
    for rule in POLICIES:
        score = planner.gain(rule)
        for limit in LEVELS:
            one = planner.purchase(score, limit)
            yield rule, "one", limit, family(rule), one
            if (rule in (*EXACT, "fractional", "slots", "price", "boundary")) and limit >= 2:
                half = planner.purchase(score, limit // 2)
                revised = data.revise(half, "feedback", "feedback")
                rest = planner.purchase(planner.gain(rule, revised), limit, half)
                yield rule, "two", limit, family(rule), half | rest


def study(j, net, tree):
    rows_out = []
    log = []
    x = Review(j, net)
    audit = Audit(j, x)
    tick = CLOCK()
    f = Inference(tree, x, rows(j, "full"))
    start = CLOCK()
    error, diff = f.verify(j)
    for rule, mode, k, kind, mask in masks(x):
        name = f"{rule}_{mode}_{k}"
        now = CLOCK()
        direct = x.revise(mask, "feedback", "feedback")
        before = CLOCK()
        projected = f.predict(mask, "observed", "16")
        after = CLOCK()
        if name == "whole_one_4":
            reference = f.predict(mask, "observed", "256")
            missing = ~mask
            for n in ("mean", "median", "4", "16", "64"):
                y = projected if n == "16" else f.predict(mask, "observed", n)
                e = np.abs(y - reference)[:, : mask.shape[1]]
                a = display(fuse(y, direct, mask, "all", 1.0), x.words, "0.75")
                b = display(fuse(reference, direct, mask, "all", 1.0), x.words, "0.75")
                log.append(
                    dict(
                        book=j,
                        n=len(x.fee),
                        rule="numerical",
                        draws=n,
                        setup=start - tick,
                        local=0.0,
                        project=0.0,
                        parity=error,
                        changed=diff,
                        l1=e.mean(),
                        unpaid=e[missing].mean(),
                        paid=e[mask].mean(),
                        worst=e.max(),
                        different=int(np.any(a != b, axis=1).sum()),
                    )
                )
        log.append(
            dict(
                book=j,
                n=len(x.fee),
                rule=name,
                draws=16,
                setup=start - tick,
                local=before - now,
                project=after - before,
                parity=error,
                changed=diff,
                l1="",
                unpaid="",
                paid="",
                worst="",
                different="",
            )
        )
        for reader, mix, screen in (
            ("local", 0.0, "1.25"),
            ("blend", 0.5, "1"),
            ("teacher", 1.0, "0.75"),
        ):
            pred = direct if reader == "local" else fuse(projected, direct, mask, "all", mix)
            keep = display(pred, x.words, screen)
            fields = dict(
                method=f"{reader}/{name}",
                design=reader,
                rule=rule,
                mode=mode,
                limit=k,
                family=kind,
                channel="observed" if mix else "feedback",
                update=reader,
                screen=screen,
            )
            rows_out.extend(audit.score(mask, keep, fields))
    return rows_out, log


def selection(table):
    a = table[table.subset == "primary"]
    results = {}
    for group in (*RULES, "any"):
        g = a if group == "any" else a[a.design == group]
        c = {}
        for limit in LEVELS:
            z = g[(g.limit == limit) & g["mode"].isin(["one", "two"])]
            assert z.cost.max() <= limit / 16
            fixed = g[g["mode"].isin(["fixed", "none"]) & (g.cost <= limit / 16)]
            c[str(limit)] = dict(
                best=top(z),
                exact=top(z[z.family == "exact"]),
                simple=top(z[z.family == "simple"]),
                fixed=top(fixed),
            )
        results[group] = dict(
            all=top(g[g["mode"] == "every"]), free=top(g[g["mode"] == "none"]), **c
        )
    return results


def validate(part, records):
    ref = pd.read_csv(RESULTS / f"bid_{part}_books.csv")
    match = ref[(ref.design == "full") & ~ref["mode"].isin(["none", "strong"])].copy()
    match["key"] = match.method.str.replace("full/", "", regex=False).str.replace(
        "default", "none", regex=False
    )
    for reader in RULES:
        a = records[(records.design == reader) & (records.rule != "rate")].copy()
        a["key"] = a.method.str.split("/").str[1]
        cols = ["book", "key", "subset"]
        b = match.sort_values(cols)
        a = a.sort_values(cols)
        np.testing.assert_array_equal(a[cols], b[cols])
        fields = ["tokens", "reads", "skipped", "full_cost"]
        if reader == "local":
            fields += ["complete", "fraction", "shown", "words"]
        np.testing.assert_allclose(a[fields], b[fields], atol=1.0e-10, rtol=0.0)


def run(part):
    config = json.loads(CHOICE.read_text())
    assert config["best"] == config["direct"] and config["best"]["weight"] == 0.0
    assert config["unblended"] == dict(
        channel="observed", draws="16", mix="all", weight=1.0, screen="0.75"
    )
    grid = pd.read_csv(RESULTS / "conditional_grid.csv")
    assert grid.loc[grid.weight > 0, "method"].iloc[0] == "observed_16_all_0.5_1"
    if part not in ["val", "test"]:
        raise ValueError("Check split")
    log = []
    data = []
    net = Sensor("full")
    tree = ensemble()
    started = CLOCK()
    for j in titles(part):
        a, b = study(j, net, tree)
        data += a
        log += b
        print(j, len(a), round(CLOCK() - started, 1), b[0]["changed"], flush=True)
    records = pd.DataFrame(data)
    validate(part, records)
    tag = f"conditional_{part}"
    write(tag + "_work", log)
    records.to_csv(RESULTS / f"{tag}_books.csv", index=False)
    table = combine(records)
    table.to_csv(RESULTS / f"{tag}.csv", index=False)
    if part == "val":
        frozen = selection(table)
        SELECTION.write_text(json.dumps(frozen, indent=2) + "\n")
    else:
        frozen = json.loads(SELECTION.read_text())
    keep = {m for s in frozen.values() for m in (s["free"], s["all"], *s["4"].values())}
    print(
        table[(table.subset == "primary") & table.method.isin(keep)]
        .sort_values("reward", ascending=False)[
            ["method", "complete", "fraction", "reward", "cost", "average"]
        ]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    run(sys.argv[1])
