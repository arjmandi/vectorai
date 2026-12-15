"""Independent held-out assessments for all book calibrations and buying rules."""

import argparse
import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.data import RESULTS
from src.edition_review import DEPTHS, RULES, priority
from src.edition_spend import NAMES, Direct, predictions, purchases

from .allot_hull import count, group
from .common import write
from .dictionary_choice import MODES, receipt
from .dictionary_eval import earlier, three_report
from .edition_budget import GATE, audit, model, prepare
from .edition_fit import restore
from .edition_select import ANCHORS, DECISION, DIM
from .hop_data import titles
from .race_budget import matched
from .race_panel import display, reference, summarize

SINGLE = ("full", "full_large", "quarter_local", "full_blend")
DYNAMIC = ("law", "best", "simple")


def decisions(s, opt, pick, d, direct):
    for k in DEPTHS:
        width = np.full(len(s.prior), k, "i")
        for family in ("fixed", "pooled", "train"):
            bundle = {
                key: op[family][str(k)] if family == "fixed" else op["pooled"]
                for key, op in opt.items()
            }
            yield f"{family}_{k}", width, bundle, [], 0.0
        if k:
            for rule in RULES:
                bundle = {key: op["rules"][rule] for key, op in opt.items()}
                yield f"rule_{rule}_{k}", width, bundle, [], 0.0
    a = clock()
    g = predictions(s, d.law, direct)
    setup = clock() - a
    fees = s.fees
    for name in NAMES:
        for k in ANCHORS:
            t = clock()
            width, b = purchases(s, g[name], k)
            dt = clock() - t
            assert np.array_equal(fees[:, np.flatnonzero(DEPTHS == k)[0]], s.tokens[:, :k].sum(1))
            bundle = {key: op["pooled"] for key, op in opt.items()}
            yield f"buyer_{name}_{k}", width, bundle, b, dt
            if name in set(pick[t] for t in DYNAMIC):
                # Visibility check and timing with only the required valuation.
                t = clock()
                one = predictions(s, d.law, direct, [name])[name]
                u, log = purchases(s, one, k)
                isolated = clock() - t
                assert log == b and np.array_equal(u, width)
                bundle = {key: op["rules"]["law16"] for key, op in opt.items()}
                yield f"self_{name}_{k}", width, bundle, b, isolated
    yield "audit", None, None, [], setup


def one(p, s, z, d, bill, op, name):
    x = d.adjust(s, z, bill, op["three"]["rule"])
    pr = priority(x, s.words, op["three"]["price"])
    score = p.primary(x, pr)
    contract = p.ev.metrics(*receipt(p.ids, x, pr))
    foreign = p.meta.aligned
    ratio = {k: contract[k][foreign].mean() if foreign.any() else np.nan for k in DIM}
    if not name.startswith("rule_"):
        assert np.array_equal(
            x,
            d.adjust(
                s, np.where(np.arange(64) < bill[:, None], z, np.nan), bill, op["three"]["rule"]
            ),
        )
    u = d.adjust(s, z, bill, op["views"]["rule"])
    b = priority(u, s.words, op["views"]["price"])
    views = []
    for mode in MODES:
        views.extend(p.grade(display(b, s.words, mode), mode, name))
    return (
        dict(book=p.j, method=name, eligible=p.ev.use.sum(), **score),
        dict(book=p.j, method=name, aligned=foreign.sum(), **ratio),
        views,
    )


def compare(pick, extras):
    comparisons = []
    for k in DEPTHS:
        a = f"fixed_{k}"
        bases = [
            "fixed_0",
            *extras,
            f"pooled_{k}",
            f"train_{k}",
            f"rule_law16_{k}",
            f"rule_raw_{k}",
            f"rule_blend_{k}",
        ]
        comparisons.extend((a, base) for base in bases)
        if k:
            for rule in ("law2", "law4", "law8", "linear", "tree", "combined", "partial"):
                comparisons.append((f"rule_law16_{k}", f"rule_{rule}_{k}"))
    for name in sorted(set(pick[t] for t in DYNAMIC)):
        for k in ANCHORS:
            a = f"buyer_{name}_{k}"
            bases = [
                *extras,
                f"fixed_{k}",
                f"pooled_{k}",
                f"self_{name}_{k}",
                *(f"buyer_{q}_{k}" for q in NAMES),
            ]
            comparisons.extend((a, base) for base in bases)
    return list(dict.fromkeys(comparisons))


def evaluate(part):
    opt = json.loads(DECISION.read_bytes())
    pick = json.loads(GATE.read_bytes())
    raw = restore(-2) if part == "test" else restore(-1)
    rows, views, work, calls, blocks, mesh, extra, tracker = [], [], [], [], [], [], [], []
    for j in titles(part) if part == "test" else [16]:
        p, s, z, d = prepare(j)
        direct = Direct.load(model(-1 if part == "test" else j % 4))
        mesh.extend(dict(book=j, **r) for r in audit(s, z, d))
        start = clock()
        for name, bill, op, trace, dt in decisions(s, opt, pick, d, direct):
            if name == "audit":
                tracker.append(dict(book=j, setup=dt, seconds=clock() - start))
                continue
            method = raw if name.startswith("train_") else d
            v, r, out = one(p, s, z, method, bill, op, name)
            rows.append(v)
            extra.append(r)
            views.extend(out)
            t = (s.tokens * (np.arange(64) < bill[:, None])).sum(1)
            work.append(
                dict(
                    book=j,
                    method=name,
                    n=len(bill),
                    pairs=bill.sum(),
                    tokens=t.sum(),
                    skipped=(bill == 0).sum(),
                    at64=(bill == 64).sum(),
                    seconds=dt,
                )
            )
            if trace:
                assert sum(r0["bill"] for r0 in trace) == t.sum()
                blocks.extend(dict(book=j, method=name, **b) for b in trace)
                for i, (a, b) in enumerate(zip(bill, t, strict=True)):
                    calls.append(dict(book=j, method=name, request=i, depth=a, tokens=b))
        print(j, len(rows), len(views), round(clock() - start, 3), flush=True)
    if part != "test":
        return
    write("edition_mesh_test", mesh)
    write("edition_work", work)
    write("edition_corrected", extra)
    write("edition_calls", calls)
    write("edition_blocks", blocks)
    write("edition_timing", tracker)
    a = earlier()
    pairs = compare(pick, a.method.unique())
    report = three_report(rows, a, pairs, "edition_acquisition")
    alt = reference("test", names=SINGLE)
    pairs = compare(pick, SINGLE)
    summarize(views, "edition_views", lambda *args: pairs, (alt,))
    print(
        report[report.method.str.startswith(("fixed_", "prior_", "buyer_" + pick["best"] + "_"))]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


def hull():
    a = pd.read_csv(RESULTS / "edition_acquisition_books.csv")
    v = pd.read_csv(RESULTS / "edition_views_books.csv")
    b = pd.read_csv(RESULTS / "edition_work.csv")
    b["title"] = b.book.map(group)
    totals = b.groupby(["title", "method"])[["n", "tokens", "pairs"]].sum().unstack()
    reader = sorted(b.method.unique())
    pooled = [m for m in reader if m.startswith("pooled_")]
    fixed = [m for m in reader if m.startswith(("pooled_", "fixed_", "rule_", "train_"))]
    pick = json.loads(GATE.read_bytes())
    methods = sorted(
        {f"{t}_{pick[m]}_{k}" for m in DYNAMIC for k in ANCHORS for t in ("buyer", "self")}
    )
    result = []
    n = totals["n"].iloc[:, 0].to_numpy()
    assert (totals["n"].to_numpy() == n[:, None]).all()
    w = count(len(n), 5000)
    for mode in ("acquisition", *MODES):
        if mode == "acquisition":
            perf = a[a.eligible > 0].copy()
            perf["three"] = perf[list(DIM)].mean(1)
            metrics = [*DIM, "three", "fraction8"]
        else:
            perf = v[(v.subset == "primary") & (v["mode"] == mode) & (v.cap == 0)]
            metrics = ["complete", "fraction", "reward"]
        tbl = perf.pivot(index="book", columns="method", values=metrics)
        assert not tbl.isna().any().any() and tbl.index.equals(totals.index)
        for label, control in [("pooled", pooled), ("all", fixed)]:
            for key in metrics:
                for unit in ("tokens", "pairs"):
                    result.extend(
                        matched(
                            tbl, totals, mode, "primary", label, w, n, methods, control, key, unit
                        )
                    )
    write("edition_frontier", result)
    frame = pd.DataFrame(result)
    print(
        frame[
            (frame.metric == "three")
            & (frame.unit == "tokens")
            & (frame.control == "all")
            & frame.method.str.startswith("buyer_" + pick["best"] + "_")
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["smoke", "test", "hull"])
    part = p.parse_args().part
    if part == "hull":
        hull()
    else:
        evaluate(part)
