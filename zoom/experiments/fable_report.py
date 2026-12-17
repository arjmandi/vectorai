"""Replay selections, paired comparisons, display costs and matched search clocks."""

import csv
import gzip
import json
import sys
from collections import defaultdict
from itertools import product

import numpy as np

from src.beacon_stats import draws
from src.data import RESULTS
from src.fable import check
from src.fable_model import BUDGETS, RULES
from src.fable_view import choose, direct_names, methods
from src.velocity_store import check_seals

from .common import write
from .fable_data import COUNTS, catalog
from .fable_display import SELECT, modes, name, tag
from .fable_grade import METRICS
from .reader_replay import compare, records

MEASURES = (*METRICS, "ceiling")
VIEW = ("complete", "fraction", "hit", "words", "lost", "dropped", "sections")
INFOS = ("all", "single", "multiple", "prediction", "implicit", "distinct")
CI_SEED = 9471


def split_by(rows, key):
    out = defaultdict(list)
    for r in rows:
        out[r[key]].append(r)
    return dict(out)


def table(entries, labels, stories):
    ix = {(v["story"], v["method"], int(v["slot"])): v for v in entries}
    check(len(ix) == len(entries) == len(labels) * 3 * len(stories))
    shape = (len(stories), len(labels), 3)
    keys = list(product(stories, labels, range(3)))
    number = np.array([int(ix[k]["n"]) for k in keys]).reshape(shape)
    check(np.all(number == number[:, :1, :1]) and np.all(number > 0))
    data = np.array([[float(ix[k][m]) for m in MEASURES] for k in keys]).reshape(
        *shape, len(MEASURES)
    )
    check(np.isfinite(data).all() and (data >= 0).all())
    possible = data[:, :, :, -1]
    check(np.array_equal(possible, np.broadcast_to(possible[:, :1], possible.shape)))
    check(np.all(possible <= number) and np.all(data[:, :, :, 0] <= possible))
    check(
        np.all(data[:, :, :, 0] <= data[:, :, :, 1] + 1.0e-10)
        and np.all(data[:, :, :, 1] <= data[:, :, :, 2] + 1.0e-10)
    )
    check(np.all(data[:, :, :, 2] <= number) and np.all(data[:, :, :, 5] <= number))
    for j, key in enumerate(labels):
        if key != "path_fresh":
            check(
                np.all(data[:, j, :, 4:6] == 0)
                and np.all(np.diff(data[:, j, :, 0:4], axis=1) >= -1.0e-10)
            )
    n = number[:, 0, 0]
    return np.concatenate([data.mean(2, keepdims=True), data], axis=2) / n[:, None, None, None], n


def effect(a, w):
    check(len(a) == w.shape[1])
    y = w @ a
    lo, hi = np.quantile(y[1:], [0.025, 0.975])
    return dict(
        delta=y[0], low=lo, high=hi, win=int((a > 1.0e-12).sum()), loss=int((a < -1.0e-12).sum())
    )


def selected(a, labels, budget):
    avg = a[:, :, 0, :].mean(0)
    return choose(
        {k: dict(zip(MEASURES, v, strict=True)) for k, v in zip(labels, avg, strict=True)}, budget
    )


def work(split, budget, mode, choice, stories):
    select = choice["path"]
    labels = tuple(RULES) if split == "val" else (select,)
    data = [t for t in records(name(budget, split) + "_solver") if t["mode"] == mode]
    lookup = {(t["story"], t["method"]): t for t in data}
    check(len(lookup) == len(data) and set(lookup) == set(product(stories, labels)))
    v = [lookup[i, select] for i in stories]
    check(
        all(
            1 <= int(t["common"]) <= int(t["examined"]) <= int(t["full"])
            and t["budget"] == budget
            and t["split"] == split
            for t in data
        )
    )

    def total(k):
        return sum(int(x[k]) for x in v)

    total_q = total("queries")
    check(total_q == COUNTS[split][1])
    w = draws([len(v)], n=10000, seed=CI_SEED)
    f = np.array([int(t["full"]) for t in v])
    a = np.array([int(t["examined"]) for t in v])
    r = w @ a / (w @ f)
    low, high = np.quantile(r[1:], [0.025, 0.975])
    stats = dict(
        split=split,
        budget=budget,
        mode=mode,
        method=select,
        queries=total_q,
        full=total("full"),
        examined=total("examined"),
        common=total("common"),
        bounds=total("bounds"),
        cuts=total("cuts"),
        unchanged=total("unchanged"),
        share=r[0],
        low=low,
        high=high,
        predicted=np.mean([float(x["predicted"]) for x in v]),
        passed=int(r[0] < 0.5),
    )
    timing = []
    if split == "test":
        runs = [r for r in records(name(budget, split) + "_time") if r["mode"] == mode]
        ix = {(r["story"], int(r["round"]), int(r["screen"])): r for r in runs}
        check(len(ix) == len(runs) == len(stories) * 7 * 2)
        result = []
        for screen in (0, 1):
            values = []
            for j in range(7):
                t = [ix[story, j, screen] for story in stories]
                check(sum(int(z["examined"]) for z in t) == total("examined" if screen else "full"))
                check(sum(int(z["queries"]) for z in t) == total_q)
                check(all(z["method"] == select and float(z["seconds"]) > 0 for z in t))
                values.append(sum(float(z["seconds"]) for z in t))
            result.append(np.median(values))
            timing.append(
                dict(
                    split=split,
                    budget=budget,
                    mode=mode,
                    method=select,
                    screen=screen,
                    rounds=len(values),
                    queries=total_q,
                    minimum=min(values),
                    median=result[-1],
                    maximum=max(values),
                    us=result[-1] * 1.0e6 / total_q,
                )
            )
        stats.update(speed=result[0] / result[1], faster=int(result[1] < result[0]))
    return stats, timing


def analyze(split, entries, choice):
    rows = defaultdict(list)
    stories = [r["story"] for r in catalog(split)]
    check(len(set(stories)) == len(stories) == COUNTS[split][0])
    data = split_by(entries, "budget")
    check(set(data) == set(BUDGETS))
    plan = {}
    panels = {}
    for b in BUDGETS:
        saved = choice[b] if choice is not None else None
        labels = methods(b, saved)
        by_mode = split_by(data[b], "mode")
        check(set(by_mode) == set(modes(split)))
        for mode, subset in by_mode.items():
            group = split_by(subset, "group")
            check("all" in group)
            for section, block in group.items():
                present = {v["story"] for v in block}
                books = [v for v in stories if v in present]
                val, n = table(block, labels, books)
                check(section in INFOS or section.startswith("origin_"))
                if section == "all":
                    check(books == stories and n.sum() == COUNTS[split][1])
                    if saved is None:
                        check(split == "val" and mode == "capped")
                        plan[b] = selected(val, labels, b)
                    else:
                        plan[b] = saved
                    panels[b, mode] = val, labels
                check(b in plan and plan[b]["direct"] in direct_names(b))
                active = labels.index(plan[b]["path"])
                ref = labels.index(plan[b]["direct"])
                info = dict(
                    split=split,
                    budget=b,
                    mode=mode,
                    group=section,
                    stories=len(books),
                    queries=int(n.sum()),
                )
                mean = val.mean(0)
                sums = np.einsum("i,ijkl->jkl", n, val)
                winners = range(len(labels)) if section == "all" else (active, ref)
                for i in winners:
                    for k in range(4):
                        row = dict(zip(MEASURES, mean[i, k], strict=True))
                        rows["summary"].append(
                            dict(
                                **info,
                                method=labels[i],
                                slot=k - 1,
                                **row,
                                complete_sum=sums[i, k, 0],
                                hit_sum=sums[i, k, 2],
                                word_sum=sums[i, k, 3],
                                lost_sum=sums[i, k, 4],
                                ceiling_sum=sums[i, k, -1],
                            )
                        )
                if section.startswith("origin_"):
                    continue
                weights = draws([len(books)], n=10000, seed=CI_SEED) / len(books)
                for i in winners:
                    if i == active:
                        continue
                    diff = val[:, active] - val[:, i]
                    for j, metric in enumerate(VIEW):
                        for k in range(4):
                            z = effect(diff[:, k, j], weights)
                            r = dict(
                                **info,
                                method=labels[active],
                                other=labels[i],
                                measure=metric,
                                slot=k - 1,
                                **z,
                            )
                            rows["contrasts"].append(r)
                            if section == "all" and k == 0 and metric == "complete":
                                smallest = diff[:, 1:, j].mean(0).min()
                                rows["goals"].append(
                                    dict(
                                        **r,
                                        primary=int(i == ref),
                                        worst=smallest,
                                        positive=int(smallest > 1.0e-12 and z["low"] > 0),
                                    )
                                )
            stat, clock = work(split, b, mode, plan[b], stories)
            rows["work"].append(stat)
            if clock:
                rows["clock"].extend(clock)
    w = draws([len(stories)], n=10000, seed=CI_SEED) / len(stories)
    for mode in modes(split):
        for left, right in (("joint", "dense"), ("dense", "word"), ("joint", "word")):
            for a, b in product(("path", "direct"), repeat=2):
                v, m = panels[left, mode]
                x, z = panels[right, mode]
                u = m.index(plan[left][a])
                i = z.index(plan[right][b])
                for j, key in enumerate(VIEW):
                    delta = v[:, u, 0, j] - x[:, i, 0, j]
                    rows["budgets"].append(
                        dict(
                            split=split,
                            mode=mode,
                            larger=left,
                            smaller=right,
                            method=m[u],
                            other=z[i],
                            measure=key,
                            **effect(delta, w),
                        )
                    )
    check(len(plan) == len(BUDGETS))
    return plan, rows


def main(split, export=False):
    check(split in ("val", "test"))
    check_seals(
        "FABLE-ANALYSIS",
        "FABLE-TEST",
        "FABLE-DATA",
        "FABLE-FIT-PLAN",
        "FABLE-GRADE",
        "FABLE-DISPLAY",
        "FABLE-" + split.upper() + "-GRADES",
        *(tag(b, split) for b in BUDGETS),
    )
    choice = None
    if split == "test":
        check_seals("FABLE-CHOICE", *("FABLE-" + b.upper() + "-TIME" for b in BUDGETS))
        choice = json.loads(SELECT.read_bytes())
    prefix = "fable_" + split + "_"
    with gzip.open(RESULTS / (prefix + "grades.csv.gz"), "rt") as s:
        grades = list(csv.DictReader(s))
    check(all(t["split"] == split for t in grades))
    saved, rows = analyze(split, grades, choice)
    if split == "val" and export:
        check(not SELECT.exists())
        SELECT.write_text(json.dumps(saved, indent=2) + "\n")
    check(saved == json.loads(SELECT.read_bytes()))
    print("choice", saved, flush=True)
    for label, v in rows.items():
        key = prefix + label
        if export:
            write(key, v)
        print(key, compare(records(key), v))


if __name__ == "__main__":
    check(len(sys.argv) == 2 or (len(sys.argv) == 3 and sys.argv[2] == "export"))
    main(sys.argv[1], len(sys.argv) == 3)
