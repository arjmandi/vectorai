"""Frozen list comparison including the same contacts with additive prices and random costs."""

import argparse
import json
from time import perf_counter as clock

import numpy as np
import pandas as pd

from src.boundary_buy import PLANS, execute
from src.boundary_buy import prepare as construct
from src.data import RESULTS

from .allot_hull import count, group
from .boundary_select import SPEC, menus
from .common import write
from .dictionary_choice import MODES
from .dictionary_eval import earlier, three_report
from .edition_budget import prepare
from .edition_result import SINGLE, one
from .edition_select import ANCHORS, DECISION, DIM
from .hop_data import titles
from .race_budget import matched
from .race_panel import reference, summarize


def panel():
    pick = json.loads(SPEC.read_bytes())
    all_ = dict(menus())
    winner = pick["selected"]
    cfg = {k: dict(name=x["name"], rule=x["rule"]) for k, x in pick.items()}
    for name in ("popular", "selected"):
        op = pick[name]
        rule = winner["rule"]
        if op["number"]:
            continue
        base = op["name"].rsplit("_", 1)[0]
        for duty in ("all", "large", "add"):
            cfg[f"{name}_{duty}"] = dict(name=base + "_" + duty, rule=rule)
    for name in PLANS:
        cfg["fixed_" + name] = dict(name=name + "_number", rule=winner["rule"])
        cfg["auto_" + name] = dict(name=name + "_all", rule=winner["rule"])
    return {k: dict(**u, settings=all_[u["name"]]) for k, u in cfg.items()}


def tag(name, k):
    return f"resolve_{name}_{k}"


def checks(refs):
    for k in ANCHORS:
        for name in ("selected", "fastest", "largest", "pooled", "number"):
            a = tag(name, k)
            for y in (
                "selected_add",
                "selected_all",
                "selected_large",
                "popular",
                "popular_all",
                "auto_price",
                "additive",
                "portfolio",
                "fixed_prefix",
                "auto_gain",
                "calibrated",
            ):
                yield a, tag(y, k)
            for b in (*refs, f"fixed_{k}", f"pooled_{k}", f"buyer_law8_{k}", f"buyer_shared_{k}"):
                yield a, b


def acquisition_refs():
    base = pd.read_csv(RESULTS / "edition_acquisition_books.csv")
    return pd.concat([base, earlier()], ignore_index=True)


def evaluate(part):
    config = json.loads(DECISION.read_bytes())
    ops = {
        "pooled": {key: plan["pooled"] for key, plan in config.items()},
        "calibrated": {key: plan["rules"]["law16"] for key, plan in config.items()},
    }
    rows, views, work, calls, blocks, extra, tracker = [], [], [], [], [], [], []
    tasks = panel()
    for j in titles("test") if part == "test" else [16]:
        p, s, z, d = prepare(j)
        start = clock()
        offers = construct(s, d.law)
        isolated = clock() - start
        for plan, cfg in tasks.items():
            for anchor in ANCHORS:
                name = tag(plan, anchor)
                t0 = clock()
                b = execute(s, offers, anchor=anchor, **cfg["settings"])
                timing = clock() - t0
                paid = b.shown()
                batch, r = b.unfold(s, np.where(paid, z, np.nan))
                info, ratio, out = one(p, batch, r, d, b.width, ops[cfg["rule"]], name)
                rows.append(info)
                extra.append(ratio)
                views.extend(out)
                assert np.array_equal((s.tokens * paid).sum(1), b.charge)
                work.append(
                    dict(
                        book=j,
                        method=name,
                        offer=cfg["name"],
                        reader=cfg["rule"],
                        n=len(z),
                        pairs=b.width.sum(),
                        tokens=b.charge.sum(),
                        outside=paid[:, 32:].sum(),
                        early=paid[:, :8].sum(),
                        skipped=(b.width == 0).sum(),
                        at64=(b.width == 64).sum(),
                        seconds=timing,
                    )
                )
                if b.blocks:
                    blocks.extend(dict(book=j, method=name, **r0) for r0 in b.blocks)
                if plan in ("selected", "fastest", "largest"):
                    for i, k in enumerate(b.width):
                        calls.append(
                            dict(
                                book=j,
                                method=name,
                                request=i,
                                depth=k,
                                tokens=b.charge[i],
                                contacts=cfg["settings"]["names"][b.selected[i]],
                                mask=np.packbits(paid[i], bitorder="little").tobytes().hex(),
                            )
                        )
        tracker.append(dict(book=j, setup=isolated, seconds=clock() - start))
        print(j, len(rows), len(views), round(clock() - start, 3), flush=True)
    if part != "test":
        return
    write("boundary_work", work)
    write("boundary_corrected", extra)
    write("boundary_calls", calls)
    write("boundary_blocks", blocks)
    write("boundary_timing", tracker)
    a = acquisition_refs()
    pairs = list(dict.fromkeys(checks(earlier().method.unique())))
    report = three_report(rows, a, pairs, "boundary_acquisition")
    alt = reference("test", names=SINGLE)
    original = pd.read_csv(RESULTS / "edition_views_books.csv")
    pairs = list(dict.fromkeys(checks(SINGLE)))
    summarize(views, "boundary_views", lambda *args: pairs, (alt, original))
    print(
        report[report.method.str.startswith(("resolve_selected_", "prior_", "resolve_fastest_"))]
        .round(5)
        .to_string(index=False),
        flush=True,
    )


def both(a):
    return pd.concat(
        [pd.read_csv(RESULTS / (p + a + ".csv")) for p in ("edition_", "boundary_")],
        ignore_index=True,
    )


def hull():
    a = both("acquisition_books")
    v = both("views_books")
    b = both("work")
    b["title"] = b.book.map(group)
    totals = b.groupby(["title", "method"])[["n", "tokens", "pairs"]].sum().unstack()
    reader = sorted(b.method.unique())
    prefix = [m for m in reader if m.startswith(("pooled_", "fixed_", "rule_", "train_"))]
    fixed = prefix + [
        m for m in reader if m.startswith("resolve_fixed_") or m.startswith("resolve_number_")
    ]
    methods = [
        tag(m, k)
        for m in ("selected", "fastest", "largest", "portfolio", "additive", "popular")
        for k in ANCHORS
    ]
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
        for label, control in [("prefix", prefix), ("all", fixed)]:
            for key in metrics:
                for unit in ("tokens", "pairs"):
                    result.extend(
                        matched(
                            tbl, totals, mode, "primary", label, w, n, methods, control, key, unit
                        )
                    )
    write("boundary_frontier", result)
    frame = pd.DataFrame(result)
    print(
        frame[
            (frame.metric == "three")
            & (frame.unit == "tokens")
            & (frame.control == "all")
            & frame.method.str.startswith("resolve_selected_")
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
