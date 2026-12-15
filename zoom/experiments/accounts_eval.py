"""Frozen semantic zoom analysis for expert accounts. No text leaves the private cache."""

import argparse
import json
import time
from collections import defaultdict

import numpy as np

from src.data import OUT

from .accounts_data import CAPS, HOME, books, refs
from .accounts_metrics import calc
from .accounts_rank import frozen
from .accounts_selection import editors, plans
from .common import write

MEASURES = [
    "r1",
    "r2",
    "rougeL",
    "stem1",
    "stem2",
    "stemL",
    "numbers",
    "number_out",
    "number_ref",
    "year",
    "year_out",
    "year_ref",
]
WIDTHS = ["words", "runs", "units", "blank"]
CHANGES = ["lost", "erased", "union"]


def measure(doc, paths, targets):
    named = {}
    cache = [{}, {}]
    for k, path in paths.items():
        row = []
        for j, ids in enumerate(path):
            q = tuple(ids)
            if q not in cache[j]:
                text = doc.show(q)
                words = len(text.split())
                assert words <= CAPS[j]
                numbers = calc(text, targets[j]) if targets[j] else [np.nan] * len(MEASURES)
                runs = int(bool(q)) + int((np.diff(q) > 1).sum())
                cache[j][q] = [*numbers, words, runs, len(ids), not bool(q)]
            row.append(cache[j][q])
        early = set(path[0])
        later = set(path[1])
        lost = sum(doc.words[i] for i in early - later)
        union = sum(doc.words[i] for i in early | later)
        named[k] = np.array([v + [lost, lost > 0, union] for v in row], float)
    return named


def summarize(results, stem, focus, baselines):
    names = MEASURES + WIDTHS + CHANGES
    table = []
    changes = []
    grouped = {}
    for method, v in results.items():
        assert v.shape[1:] == (2, len(names))
        a = np.isfinite(v[:, :, 0])
        paired = a.all(1)
        for level, u in [
            ("tiny", v[:, 0][a[:, 0]]),
            ("short", v[:, 1][a[:, 1]]),
            ("paired", v[paired].mean(1)),
            ("all", v.mean(1)),
        ]:
            key = dict(method=method, level=level, n=len(u))
            m = dict(zip(names, u.mean(0), strict=True))
            if level == "all":
                for k in MEASURES:
                    m[k] = np.nanmean(v[:, :, names.index(k)], 0).mean()
            for item in ["number", "year"]:
                numerator = m["numbers" if item == "number" else "year"]
                for lab, suffix in [("recall", "_ref"), ("precision", "_out")]:
                    d = m[item + suffix]
                    m[item + "_" + lab] = numerator / d if d else 0.0
            table.append(dict(**key, **m))
            grouped[method, level] = u
            if level == "all":
                print(
                    stem,
                    method,
                    *[round(m[w], 5) for w in ["rougeL", "stemL", "words", "lost", "union"]],
                    flush=True,
                )
    paired = [(k, b) for k in focus for b in baselines if k in results and b in results and k != b]
    # Joint bootstrap of cases with missing short or tiny labels. Use an identical
    # resampling distribution for all competitors and preserve each case's two views.
    if paired:
        policies = list(results)
        rng = np.random.default_rng(9071)
        for level in ["tiny", "short", "paired", "all"]:
            labels = ["rougeL", "stemL"]
            if level != "all":
                labels += ["words"]
            if level == "paired":
                labels += ["lost", "union"]
            col = [names.index(label) for label in labels]
            if level == "all":
                values = np.stack([results[k][:, :, col] for k in policies], axis=1)
                values = values[np.isfinite(values[:, 0, :, 0]).any(1)]
            else:
                values = np.stack([grouped[k, level][:, col] for k in policies], axis=1)[
                    :, :, None, :
                ]
            n = len(values)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=3000).astype("d")
            estimates = np.nanmean(values, axis=0).mean(1)
            totals = weights @ np.nan_to_num(values.reshape(n, -1))
            den = weights @ np.isfinite(values.reshape(n, -1)).astype(float)
            assert den.min() > 0.0
            simulations = (totals / den).reshape(3000, *values.shape[1:]).mean(2)
            for k, b in paired:
                i = policies.index(k)
                j = policies.index(b)
                diff = estimates[i] - estimates[j]
                lo, hi = np.quantile(simulations[:, i] - simulations[:, j], [0.025, 0.975], axis=0)
                changes.extend(
                    dict(
                        method=k,
                        baseline=b,
                        level=level,
                        metric=lab,
                        delta=diff[m],
                        lo=lo[m],
                        hi=hi[m],
                    )
                    for m, lab in enumerate(labels)
                )
    write(stem, table)
    if changes:
        write(stem + "_diff", changes)
    np.savez_compressed(HOME / f"{stem}.npz", **results)


def evaluate(split):
    tick = time.perf_counter()
    docs = books(split)
    configs = json.loads((OUT / "accounts.json").read_bytes())
    selections = []
    for ed, other in zip(editors(split, docs), frozen(split), strict=True):
        choices = plans(ed, configs)
        choices.update(other)
        for name, sections in choices.items():
            if name not in (
                "free",
                "independent",
                "free_levels",
                "same_free",
                "same_independent",
                "rank_free",
            ):
                assert set(sections[0]).issubset(sections[1])
        selections.append(choices)
    (HOME / f"paths-{split}.json").write_text(json.dumps(selections))
    print(split, "paths", len(selections), time.perf_counter() - tick, flush=True)
    data = defaultdict(list)
    for doc, choices, answers in zip(docs, selections, refs(split), strict=True):
        for k, v in measure(doc, choices, answers).items():
            data[k].append(v)
    output = {k: np.stack(v, 0) for k, v in data.items()}
    summarize(
        output,
        f"accounts_{split}",
        ["single", "hierarchy", "joint", "rank", "anchor", "rank_free"],
        [
            "front",
            "lead",
            "single",
            "hierarchy",
            "hierarchy_none",
            "hierarchy_shuffle",
            "hierarchy_marginal",
            "anchor",
            "free",
            "free_levels",
            "greedy",
            "same_greedy",
            "same_free",
            "same_hierarchy",
            "joint",
            "once",
            "rank",
            "rank_greedy",
            "rank_free",
            "joint_none",
            "joint_shuffle",
        ],
    )


def timings(split):
    cfg = json.loads((OUT / "accounts.json").read_bytes())["joint"]
    cfg = {k: v for k, v in cfg.items() if k != "kind"}
    docs = books(split)
    measurements = []
    intervals = defaultdict(list)
    for ed in editors(split, docs):
        ed.joint(**cfg, limit=1)
        values = {}
        for name in np.random.default_rng(ed.n + 702).permutation(
            ["joint", "once", "greedy", "free", "hierarchy"]
        ):
            ed.cache.clear()
            t = time.perf_counter()
            if name == "joint" or name == "once":
                x = ed.joint(**cfg, limit=int(name == "once"))
                values[name] = x
            else:
                ed.path(name, **cfg)
            intervals[name].append(time.perf_counter() - t)
        a, b = values["joint"], values["once"]
        assert abs(a[2] - a[3]) <= 1.0e-10 and b[2] - 1.0e-10 <= a[2] <= b[3] + 1.0e-10
        measurements.append(
            [
                a[4],
                a[4] == 0,
                a[4] <= 1,
                a[5] - a[2],
                a[2] - b[2],
                b[3] - b[2],
                a[6],
                a[4] > 1,
                a[4] > 1 and a[2] - b[2] > 1.0e-10,
            ]
        )
    labels = [
        "queries",
        "separate",
        "resolved_one",
        "price_nesting",
        "regret_one",
        "interval_one",
        "visited",
        "refined",
        "improved",
    ]
    v = np.array(measurements, float)
    row = dict(zip(labels, v.mean(0), strict=True))
    row["max_queries"] = v[:, 0].max()
    row["max_regret"] = v[:, 4].max()
    write(f"accounts_{split}_algorithm", [row])
    times = [
        dict(
            method=k,
            n=len(d),
            total=sum(d),
            avg_us=1.0e6 * np.mean(d),
            median_us=1.0e6 * np.median(d),
            p95_us=1.0e6 * np.quantile(d, 0.95),
        )
        for k, d in intervals.items()
    ]
    write(f"accounts_{split}_time", times)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("splits", nargs="+", choices=["dev", "test"])
    a = p.parse_args()
    for part in a.splits:
        timings(part)
        evaluate(part)
