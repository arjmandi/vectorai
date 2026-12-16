"""Grade the frozen decisions, preserving a public numerical article-level replay."""

import csv
import gzip
import io
import json
from collections import defaultdict

import numpy as np

from src.beacon import COST, outcomes, require
from src.beacon_bound import DEFAULT, search, verify
from src.beacon_field import SIZE
from src.beacon_panel import build
from src.beacon_record import PANELS, read
from src.beacon_search import MODES, STATIC, controls, plan, serve
from src.beacon_stats import (
    METRICS,
    QUALITY,
    benchmark,
    column_totals,
    probability_check,
    totals,
    transforms,
)
from src.data import OUT, RESULTS
from src.velocity_store import check_seals

from .beacon_grade import observed, original, predictions, single
from .beacon_select import frozen
from .common import write


def load():
    with (OUT / "beacon-settings.json").open() as f:
        policies = plan(json.load(f))
    jobs = []
    for tag, setting in policies:
        label = setting.family + "_" + tag
        prefix = isinstance(MODES[setting.family][1], int)
        jobs.append((label, setting, prefix))
    for setting in controls():
        fixed = setting.family in STATIC
        label = setting.family + "_" + str(setting.step) if fixed else setting.family
        prefix = (setting.family == "retrieval" and setting.step in COST) or label == "gap_prefix"
        jobs.append((label, setting, prefix))
    require(len(jobs) == len({k for k, s, p in jobs}) == 114, "Missing controls")
    return jobs


def commit(rows, model, jobs):
    """The forecast for every panel is produced before grade or paid archives are opened."""
    obs = {}
    for panel, r in rows.items():
        y = observed(panel, r)
        est = model(y)
        decisions = []
        for label, rule, prefix in jobs:
            mask = serve(rule, y, est)
            require(
                mask.shape == (len(y["question"]),)
                and mask.dtype.kind in "iu"
                and 0 <= mask.min() <= mask.max() < 256,
                "Bad decision",
            )
            decisions.append((label, mask.astype(np.uint8), prefix, rule.family in STATIC))
        obs[panel] = (y, est, decisions)
    return obs


def instruments(panel, ledger, decisions, live):
    for name, masks, prefix, fixed in decisions:
        for original_grade in (False, True) if prefix else (False,):
            tag = name + ("_live" if original_grade else "")
            selected = ledger.choose(masks, original_grade, live)
            profiles = [dict(panel=panel, method=tag, **row) for row in totals(ledger, selected)]
            counts = np.bincount(SIZE[masks], minlength=9)
            bound = column_totals(ledger, masks) if fixed and not original_grade else None
            yield tag, profiles, counts, bound


def summarize(label, panel, rows, counts):
    n = sum(x["n"] for x in rows)
    require(n == sum(counts), "Wrong action counts")
    v = transforms(rows, np.ones((1, len(rows))))
    d = {k: float(v[k][0]) for k in METRICS}
    q = min(d[k] for k in QUALITY)
    return dict(
        method=label,
        panel=panel,
        n=n,
        late_n=sum(x["n_late"] for x in rows),
        hard_n=sum(x["n_hard"] for x in rows),
        **d,
        worst=q,
        quality=int(q >= -0.01),
        joint=int(q >= -0.01 and d["reads"] <= 1),
        **{f"buy{j}": c for j, c in enumerate(counts)},
    )


def aggregate(entries, counts, panels):
    table = []
    for key, rows in entries.items():
        overall = np.zeros(9, dtype=int)
        for panel in panels:
            subset = [v for v in rows if v["panel"] == panel]
            c = counts[key, panel]
            overall += c
            table.append(summarize(key, panel, subset, c))
        table.append(summarize(key, "pooled", rows, overall))
    return table


def queue():
    targets = [k + "_target" for k in MODES]
    paired = [k + "_target_live" for k, m in MODES.items() if isinstance(m[1], int)]
    return [
        *targets,
        *paired,
        "subset_at100",
        "subset_at090",
        "subset_at050",
        "source_at100",
        "raw_at100",
        "greedy_at100",
        "direct_at100",
        "gap_retrieval",
        "gap_locator",
        "gap_prefix_live",
        "retrieval_8",
        "retrieval_1",
        "learned_1",
        "locator_1",
    ]


def save_sums(entries):
    path = RESULTS / "beacon_articles.csv.gz"
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f, io.TextIOWrapper(f) as stream:
        writer = csv.DictWriter(stream, fieldnames=next(iter(entries.values()))[0].keys())
        writer.writeheader()
        for values in entries.values():
            writer.writerows(values)
    with gzip.open(path, "rt") as f:
        rec = list(csv.DictReader(f))
    answer = defaultdict(list)
    for row in rec:
        answer[row["method"]].append(
            {k: v if k in ("panel", "method") else float(v) for k, v in row.items()}
        )
    require(dict(answer) == dict(entries), "Grade sums changed on disk")
    return answer


def main():
    check_seals(
        "BEACON-PLAN",
        "BEACON-FIT-PLAN",
        "BEACON-CAPTURE-CODE",
        "BEACON-GRADE-CODE",
        "BEACON-FIT-CODE",
        "BEACON-FIT",
        "BEACON-SELECT-CODE",
        "BEACON-SELECT",
        "BEACON-PANEL",
        "BEACON-GRADE",
        "BEACON-TEST-CODE",
    )
    using = {p: single(p) for p in PANELS}
    trial = commit(using, frozen(), load())
    print("decisions ready", len(trial), flush=True)
    with (RESULTS / "beacon_receipts.csv").open() as f:
        marks = {z["panel"]: z for z in csv.DictReader(f)}
    calibrations = []
    entries = defaultdict(list)
    costs = {}
    fixed = defaultdict(lambda: [0] * 5)
    denominators = [0] * 4
    for panel, (y, est, decisions) in trial.items():
        raw = predictions(panel, using[panel], y)
        d = read(panel, "marks", marks[panel])
        arguments = (y, raw, d["scores"], d["source"], d["article"])
        ledger = build(*arguments)
        denominators = [a + int(b) for a, b in zip(denominators, ledger.flags.sum(0), strict=True)]
        live = original(panel, outcomes(*arguments))
        calibrations.extend(
            dict(panel=panel, **v) for v in probability_check(y, raw, est, d["source"])
        )
        for key, rows, hist, price in instruments(panel, ledger, decisions, live):
            entries[key].extend(rows)
            costs[key, panel] = hist
            if price:
                fixed[key] = [a + b for a, b in zip(fixed[key], price, strict=True)]
        print(panel, len(entries), sum(len(z) for z in entries.values()), flush=True)
    require(denominators == [30000, 30000, 1244, 480], "Incorrect evaluation panels")
    proof = search(denominators, list(fixed), list(fixed.values()))
    DEFAULT.write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n")
    best, weights = verify(json.loads(DEFAULT.read_text()))
    write("beacon_fixed", [best])
    write("beacon_mixture", weights)
    write("beacon_calibration", calibrations)
    articles = save_sums(entries)
    rows = aggregate(articles, costs, PANELS)
    write("beacon_summary", rows)
    names = ("intervals", "envelope", "paired", "decision")
    for name, output in zip(names, benchmark(articles, queue()), strict=True):
        write("beacon_" + name, output)
    print("verified", len(rows), "results", len(queue()), "paired methods, fixed", best["reads"])


if __name__ == "__main__":
    main()
