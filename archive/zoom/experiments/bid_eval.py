"""Replay two distinct resource limits on all complete editions, without observing unpaid outputs."""

import json
import sys
import time

import numpy as np
import pandas as pd

from src.data import OUT, RESULTS
from src.word_review import EXACT, POLICIES, SIMPLE, display

from .bid_data import Audit, Review
from .bid_decisions import GRID
from .bid_fit import DESIGNS, Sensor
from .common import bootstrap, write
from .hop_data import titles

LEVELS = (1, 2, 4, 8)
DEPTHS = (1, 2, 4, 6, 8, 12, 16, 24)
CHOICE = OUT / "bid-selection.json"
CLOCK = time.perf_counter
EXTERNAL = (
    "both_all/prefix_0.75",
    "both_bound/fill_0.75",
    "large_all/fill_0.5",
    "full_large/fill_1",
    "full_large/fill_odds",
    "start_large/fill_0.5",
    "start_both/fill_1",
    "full/fill_1",
    "query/fill_0.5",
    "full_both_included/fill_1",
)
MEASURES = ("complete", "fraction", "reward", "words", "shown", "empty")
GROUPS = ("primary", "denominator", "corrected", "hop4", "distant")


def family(rule):
    if rule in EXACT:
        return "exact"
    if rule in SIMPLE:
        return "simple"
    return "alternate"


def replays(net, j, selection):
    start = CLOCK()
    data = Review(j, net)
    loaded = CLOCK()
    audit = Audit(j, data)
    grid = selection[net.name]
    config = grid["mixed"]
    planner = data.planner(config["channel"])
    ready = CLOCK()
    rows = []
    work = []

    def record(rule, mode, limit, mask, options=None, kind=None):
        opts = options or config
        key = f"{net.name}/{rule}_{mode}_{limit}"
        fields = dict(
            method=key,
            design=net.name,
            rule=rule,
            mode=mode,
            limit=limit,
            family=kind or family(rule),
            **opts,
        )
        answer = data.revise(mask, opts["channel"], opts["update"])
        keep = display(answer, data.words, opts["screen"])
        rows.extend(audit.score(mask, keep, fields))

    free = np.zeros(data.fee.shape, bool)
    record("base", "none", 0, free, grid["none"], "endpoint")
    record("base", "default", 0, free, kind="endpoint")
    record("base", "every", 32, ~free, kind="endpoint")
    record("base", "strong", 32, ~free, grid["all"], "endpoint")
    for rule in ("early", "rank", "change"):
        for k in DEPTHS:
            record(rule, "fixed", k, planner.fixed(k, rule), kind="static")
    for rule in POLICIES:
        t = CLOCK()
        gain = planner.gain(rule)
        elapsed = CLOCK() - t
        for limit in LEVELS:
            now = CLOCK()
            initial = planner.purchase(gain, limit)
            fee = planner.fee[initial].sum()
            assert fee <= planner.limits(limit)
            log = dict(
                book=j,
                design=net.name,
                rule=rule,
                cap=limit,
                n=len(data.fee),
                load=loaded - start,
                setup=ready - loaded,
                gain=elapsed,
                select=CLOCK() - now,
                allowed=planner.limits(limit),
                paid=int(fee),
                eligible=int((gain > 0.0).sum()),
                zero=int((gain.sum(axis=1) == 0.0).sum()),
                replan=0.0,
            )
            record(rule, "one", limit, initial)
            if (rule in (*EXACT, "fractional", "slots", "price", "boundary")) and limit >= 2:
                now = CLOCK()
                half = planner.purchase(gain, limit // 2)
                current = data.revise(half, config["channel"], config["update"])
                more = planner.purchase(planner.gain(rule, current), limit, half)
                assert not (half & more).any()
                log["replan"] = CLOCK() - now
                assert planner.fee[half | more].sum() <= planner.limits(limit)
                record(rule, "two", limit, half | more)
            work.append(log)
    return rows, work


def combine(table):
    group = ["method", "design", "rule", "mode", "limit", "family", "channel", "update", "screen"]
    costs = table[table.subset == "denominator"]
    assert not costs.duplicated(["method", "book"]).any()
    fees = costs.groupby("method", as_index=False)[
        ["tokens", "full_cost", "questions", "reads", "skipped"]
    ].sum()
    fees["cost"] = fees.tokens / fees.full_cost
    fees["average"] = fees.reads / fees.questions
    fees["zero"] = fees.skipped / fees.questions
    tab = (
        table.groupby(["subset", *group], as_index=False)
        .agg(
            {
                **{k: "mean" for k in (*MEASURES, "local_reads", "local_tokens")},
                "book": "size",
                "n": "sum",
            }
        )
        .rename(columns={"book": "books"})
    )
    return tab.merge(fees, on="method", validate="many_to_one")


def top(a):
    return a.sort_values(["reward", "cost", "method"], ascending=[False, True, True]).iloc[0].method


def select(table):
    main = table[table.subset == "primary"]
    store = {}
    for name in (*DESIGNS, "any"):
        chosen = {}
        a = main if name == "any" else main[main.design == name]
        chosen["free"] = top(a[a["mode"] == "none"])
        chosen["all"] = top(a[a["mode"] == "strong"])
        for cap in LEVELS:
            group = a[(a["mode"].isin(["one", "two"])) & (a.limit == cap)]
            eligible = group[group.cost <= cap / 16 + 1e-12]
            assert len(eligible) == len(group)
            fixed = a[(a["mode"].isin(["fixed", "none", "default"])) & (a.cost <= cap / 16 + 1e-12)]
            chosen[str(cap)] = dict(
                best=top(group),
                fixed=top(fixed),
                **{k: top(group[group.family == k]) for k in ("simple", "exact", "alternate")},
            )
        store[name] = chosen
    return store


def controls(part):
    a = pd.read_csv(RESULTS / f"completion_words_{part}_books.csv")
    v = a[(a.cap == 1024) & a.method.isin(EXTERNAL)].copy()
    assert set(v.method) == set(EXTERNAL)
    v["complete"] = v.full
    v["reward"] = v.complete + 0.5 * v.fraction
    return v


def differences(table, more, choice):
    frame = pd.concat([table, more], ignore_index=True)
    out = []
    for subset in GROUPS:
        keep = frame[frame.subset == subset]
        lookup = {k: b.sort_values("book") for k, b in keep.groupby("method")}
        comparisons = set()
        for name in (*DESIGNS, "any"):
            ref = choice[name]
            for cap in LEVELS:
                arms = ref[str(cap)]
                if cap != 4 and (subset != "primary" or name != "any"):
                    continue
                for candidate in {arms["best"], arms["exact"]}:
                    prefix = candidate.split("/")[0]
                    variants = ["base_default_0", "base_every_32", "base_none_0", "base_strong_32"]
                    if cap == 4:
                        variants += [
                            "change_one_4",
                            "change_two_4",
                            "fractional_one_4",
                            "slots_one_4",
                        ]
                    comps = [
                        *arms.values(),
                        ref["free"],
                        ref["all"],
                        *[prefix + "/" + a for a in variants],
                    ]
                    if subset in ("primary", "hop4"):
                        comps += list(EXTERNAL)
                    comparisons.update((candidate, alt) for alt in comps if alt != candidate)
        for left, right in sorted(comparisons):
            x, y = lookup[left], lookup[right]
            np.testing.assert_array_equal(x[["book", "n"]], y[["book", "n"]])
            for k in (
                ("complete", "fraction", "reward")
                if subset == "primary"
                else ("complete", "fraction")
            ):
                m, lo, hi = bootstrap(
                    x[k].to_numpy() - y[k].to_numpy(), np.where(x.book == 37, 35, x.book), n=5000
                )
                out.append(
                    dict(
                        subset=subset,
                        method=left,
                        control=right,
                        measure=k,
                        n=int(x.n.sum()),
                        books=len(x),
                        mean=x[k].mean(),
                        other=y[k].mean(),
                        delta=m,
                        lo=lo,
                        hi=hi,
                    )
                )
    return out


def run(part):
    if part not in ("val", "test"):
        raise ValueError("Check phase")
    log = []
    cost = []
    start = CLOCK()
    options = json.loads(GRID.read_text())
    for name in DESIGNS:
        sensor = Sensor(name)
        for j in titles(part):
            rows, bill = replays(sensor, j, options)
            log.extend(rows)
            cost.extend(bill)
            print(name, j, len(rows), round(CLOCK() - start, 1), flush=True)
    records = pd.DataFrame(log)
    table = combine(records)
    tag = f"bid_{part}"
    records.to_csv(RESULTS / f"{tag}_books.csv", index=False)
    table.to_csv(RESULTS / f"{tag}.csv", index=False)
    write(f"{tag}_work", cost)
    if part == "val":
        choice = select(table)
        CHOICE.write_text(json.dumps(choice, indent=2) + "\n")
    else:
        choice = json.loads(CHOICE.read_text())
    sel = set()
    for part1 in choice.values():
        sel.update([part1["free"], part1["all"], *part1["4"].values()])
    m = table[(table.subset == "primary") & table.method.isin(sel)]
    print(
        m.sort_values("reward", ascending=False)[
            ["method", "complete", "fraction", "reward", "cost", "average", "zero"]
        ].to_string(index=False),
        flush=True,
    )
    write(f"{tag}_diff", differences(records, controls(part), choice))


if __name__ == "__main__":
    run(sys.argv[1])
