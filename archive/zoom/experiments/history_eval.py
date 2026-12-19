"""Does causal history improve passage discovery, and did a flow help?"""

import json
import sys
import time

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.acquire_plan import Offers, fees
from src.acquire_rank import background, combine, expensive
from src.data import OUT, RESULTS
from src.history_field import enrich
from src.native import extension
from src.price_path import quantize
from src.whole_rank import calc, intercept

from .acquire_eval import METRICS, Measure, prior
from .acquire_fit import path as local_path
from .acquire_fit import source
from .common import bootstrap, write
from .history_fit import KINDS, MODES, SOURCES, memory, path
from .hop_data import titles

PICK = OUT / "past_selection.json"
STREAMS = ("causal", "reverse", "random", "misplaced", "empty")
GROUPS = ("all", "first", "last", "four")


def learners():
    return {
        (how, kind, mode): CatBoostClassifier().load_model(str(path(how, kind, mode)))
        for how in SOURCES
        for kind in KINDS[how]
        for mode in MODES
    }


def predict(data, how, models, variants, order, shuffle, empty=False):
    x, ids, d, v, *_ = data
    n, m = x.shape[:2]
    t = time.perf_counter()
    if empty:
        mem = [np.zeros((n, m, width), "f") for width in (9, 4, 4)]
        size = 0
    else:
        mem, size = memory(x, d, v, how, order=order, shuffle=shuffle)
    history = time.perf_counter() - t
    outcome = {(kind, mode): np.empty((n, m), "f") for kind, mode in variants}
    step = max(1, 27000 // m)
    dd, vv = background(d, ids), background(v, ids)
    for a in range(0, n, step):
        ix = slice(a, a + step)
        h = expensive(d[ix], tuple(t[ix] for t in dd), "dense")
        u = expensive(v[ix], tuple(t[ix] for t in vv), "late")
        for kind, mode in variants:
            local = combine(x[ix], h, u, kind)
            design = enrich(local, tuple(t[ix] for t in mem), mode)
            outcome[kind, mode][ix] = calc(models[how, kind, mode], design)
    return {k: intercept(z) for k, z in outcome.items()}, size, history


def rank(ev, cost, basic, precise, view, order):
    a, b = extension("acquire").order(basic, precise, cost, view)[:2]
    measures = ev.metrics(a, b)
    slot = np.argsort(order)
    n = len(slot)
    tests = {
        "all": ev.use,
        "first": ev.use & (slot < n * 0.25),
        "last": ev.use & (slot >= n * 0.75),
        "four": ev.use & (ev.needed == 4),
    }
    for label, valid in tests.items():
        yield (
            label,
            {
                "n": int(valid.sum()),
                **{k: x[valid].mean() if valid.any() else np.nan for k, x in measures.items()},
            },
        )


def evaluate(j, models, configs):
    start = time.perf_counter()
    data = source(j)
    x, anchor, d, v, sizes, densefee, latefee = data
    el = Measure(j)
    n, m = x.shape[:2]
    cost = quantize(np.log(sizes))
    with np.load(local_path(j)) as f:
        base = {k: intercept(f[k]) for k in ("lex", "late", "both")}
        proposer = Offers(f["lex"], anchor)
    full = np.ones((n, m), bool)
    stats = []
    rows = []
    for stream in STREAMS:
        if stream != "causal" and configs is None:
            continue
        rng = np.random.default_rng(411504 + j)
        order = np.arange(n)
        if stream == "random":
            order = rng.permutation(n)
        elif stream == "reverse":
            order = order[::-1]
        shuffle = rng.permutation(m) if stream == "misplaced" else None
        purchased = proposer.execute(fees(densefee, "late"), "uniform", 256, 0)
        visible = np.logical_or.accumulate(purchased[order], axis=0)[np.argsort(order)]
        for how in SOURCES:
            variants = [(k, u) for k in KINDS[how] for u in MODES]
            if stream != "causal":
                variants = [(k, u) for k, u in variants if k in configs[how]]
            if not variants:
                continue
            t = time.perf_counter()
            inference, size, seconds = predict(
                data, how, models, variants, order, shuffle, stream == "empty"
            )
            stats.append(
                dict(
                    book=j,
                    questions=n,
                    passages=m,
                    source=how,
                    stream=stream,
                    history_bytes=size,
                    history_s=seconds,
                    all_s=time.perf_counter() - t,
                )
            )
            for kind, mode in [(k, "local") for k in KINDS[how]] + variants:
                value = base[kind] if mode == "local" else inference[kind, mode]
                views = ["full", "paid"] if kind == "late" else ["full"]
                for panel in views:
                    view = visible if panel == "paid" else full
                    if panel == "paid" and mode != "local":
                        if ("lex", mode) not in inference:
                            continue
                        prior_value = inference["lex", mode]
                    else:
                        prior_value = base["lex"]
                    spent = np.any(view, axis=0)
                    charged = 0 if kind == "lex" else int(fees(densefee, kind)[spent].sum())
                    for group, scores in rank(el, cost, prior_value, value, view, order):
                        name = f"{how}_{kind}_{panel}_{mode}"
                        rows.append(
                            dict(
                                book=j,
                                method=name,
                                source=how,
                                expert=kind,
                                panel=panel,
                                mode=mode,
                                stream=stream,
                                group=group,
                                charged=charged,
                                total=int(fees(densefee, "both").sum()),
                                interactions=int(latefee @ view.sum(0)) if kind != "lex" else 0,
                                **scores,
                            )
                        )
            del inference
        print(j, stream, len(rows), round(time.perf_counter() - start, 1), flush=True)
    return rows, stats


def summary(table):
    by = ["method", "source", "expert", "panel", "mode", "stream", "group"]
    sample = table.groupby(by)
    means = sample[[*METRICS, "any8", "fraction8", "words8", "used", "under"]].mean()
    total = sample[["charged", "total", "interactions", "n"]].sum()
    out = means.join(total)
    out["share"] = out.charged / out.total
    out["average"] = out[METRICS].mean(1)
    out["books"] = sample.p8.count()
    return out.reset_index()


def select(out):
    table = out[(out.group == "all") & (out.stream == "causal") & (out["mode"] != "local")]
    choices = {}
    for group in ("lex", "paid", "both", "any", "flow"):
        if group == "paid":
            accept = table.panel == "paid"
        elif group == "any":
            accept = table.panel == "full"
        elif group == "flow":
            accept = table["mode"] == "flow"
        else:
            accept = table.expert == group
        best = table[accept].sort_values(["average", "p32", "p8"], ascending=False).iloc[0]
        choices[group] = best.method
    # Always include the direct ablations. The full and cheap approaches may differ.
    rerun = {"lex": ["lex", "late", "both"], "full": ["both"]}
    PICK.write_text(json.dumps(dict(choices=choices, extra=rerun), indent=2) + "\n")
    return choices


def differences(table, choices, part):
    old = prior(part)
    out = []
    valid = table[table.book != 37].copy()
    valid["average"] = valid[METRICS].mean(1)
    for (stream, group), panel in valid.groupby(["stream", "group"]):
        z = panel.set_index(["method", "book"])[[*METRICS, "average"]]
        for name in sorted(set(choices.values())):
            base = name.rsplit("_", 1)[0]
            tests = [f"{base}_{mode}" for mode in ("local", "stat", "once", "flow")]
            if stream == "causal" and group == "all":
                tests.extend(["full", "r1", "old_topic"])
            a = z.loc[name].sort_index()
            for other in tests:
                if other == name:
                    continue
                if other in ("full", "r1", "old_topic"):
                    b = old.loc[other].sort_index().copy()
                    b["average"] = b[METRICS].mean(1)
                else:
                    b = z.loc[other].sort_index()
                assert np.array_equal(a.index, b.index)
                for key in [*METRICS, "average"]:
                    y = (a[key] - b[key]).dropna()
                    delta, lo, hi = bootstrap(y.to_numpy(), y.index.to_numpy(), n=5000)
                    out.append(
                        dict(
                            stream=stream,
                            group=group,
                            method=name,
                            ref=other,
                            metric=key,
                            books=len(y),
                            delta=delta,
                            lo=lo,
                            hi=hi,
                        )
                    )
    return out


def run(part):
    models = learners()
    configs = None if part == "val" else json.loads(PICK.read_text())["extra"]
    rows, stats = [], []
    name = f"history_{part}"
    for j in titles(part):
        a, b = evaluate(j, models, configs)
        rows.extend(a)
        stats.extend(b)
    write(name + "_books", rows)
    write(name + "_cost", stats)
    table = pd.DataFrame(rows)
    out = summary(table)
    out.to_csv(RESULTS / (name + ".csv"), index=False)
    choices = select(out) if part == "val" else json.loads(PICK.read_text())["choices"]
    write(name + "_diff", differences(table, choices, part))
    print(choices, flush=True)
    print(
        out[(out.group == "all") & (out.stream == "causal")][
            ["method", *METRICS, "average"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    for job in sys.argv[1:]:
        run(job)
