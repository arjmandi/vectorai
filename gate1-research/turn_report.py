"""Audit one complete cased panel and reselect the rival on every source draw."""

import argparse
import json
from collections import Counter

import numpy as np
from qa_report import draws, gain
from surface_fit import ROOT
from turn_run import DRAWS, PRIMARY, RATES, SEED, lock, validate
from turn_static import STATIC
from turn_trial import names
from turn_wire import METHODS
from turn_write import DESIGNS, MODES

from common import save_csv, save_json

DIRECT = tuple(k for k in MODES if k not in ("field", "euler")) + ("selector",)
ALTERNATIVES = (*DIRECT, "euler")
ADJUST = len(PRIMARY) * len(RATES)
QUESTIONS = (
    "verified",
    "located",
    "exact",
    "f1",
    "raw_48",
    "raw_112",
    "raw_224",
    "preserved",
    "lost",
    "gained",
)
PANELS = (
    ("direct", DIRECT),
    ("conservative", ALTERNATIVES),
    ("row", ("row",)),
    ("once", ("once",)),
    ("generic", STATIC),
    ("teacher", ("teacher",)),
)


def get(x, k):
    if k == "teacher":
        t = x[k]
        return dict(t, preserved=t["verified"], gained=0, lost=0)
    return x["outcomes"][x["selected"] if k == "selector" else k]


def total(w, items, key):
    return w @ np.asarray([x[key] for x in items], dtype=float)


def values(w, entries, method):
    obs = [get(x, method) for x in entries]
    teacher = total(w, [x["teacher"] for x in entries], "verified")
    n = total(w, entries, "n")
    q = total(w, entries, "questions")
    error = total(w, obs, "sse")
    state = 100 * np.sqrt(error / total(w, entries, "center"))
    uncentered = 100 * np.sqrt(error / total(w, entries, "energy"))
    labels = total(w, obs, "top1")
    docs = total(w, obs, "exact_string")
    measured = {k: total(w, obs, k) for k in QUESTIONS}
    scores = dict(
        rrse=state, raw_error=uncentered, top1=100 * labels / n, complete=100 * docs / w.sum(1)
    )
    for k, v in measured.items():
        scores[k] = 100 * v / q
    scores["survival"] = np.divide(
        100 * measured["preserved"], teacher, out=np.zeros_like(q), where=teacher > 0
    )
    scores["zoom_mean"] = (scores["raw_48"] + scores["raw_112"] + scores["raw_224"]) / 3
    summary = dict(
        method=method,
        passages=len(obs),
        pieces=int(n[0]),
        correct=int(labels[0]),
        complete=int(docs[0]),
        questions=int(q[0]),
        rrse=state[0],
        raw_error=uncentered[0],
        sse=error[0],
        **{k: (int(v[0]) if k != "f1" else v[0] / q[0]) for k, v in measured.items()},
        survival=scores["survival"][0],
        zoom_mean=scores["zoom_mean"][0],
    )

    def charges(r):
        if method == "teacher":
            return 0.0
        if method != "selector":
            return get(r, method)["write"]["write_s"]
        # All eligible measurement families share the prefix construction.
        return get(r, method)["write"]["pre_s"] + sum(
            r["outcomes"][m]["write"]["fit_s"] for m in METHODS if m not in ("field", "euler")
        )

    time = np.array([x["read_s"] for x in obs])
    timings = dict(
        method=method,
        documents=len(obs),
        write_s=sum(charges(x) for x in entries),
        read_s=float(time.sum()),
        median_s=float(np.median(time)),
        p95_s=float(np.percentile(time, 95)),
        **{
            k: sum(r.get(k, 0) for r in obs) if method != "teacher" else ""
            for k in ("wall_s", "solve_s", "lex_s", "qa_s", "calls")
        },
        peak=max(r.get("peak", 0) for r in obs) if method != "teacher" else "",
    )
    return scores, summary, timings


def discordant(entries, best):
    diffs = Counter()
    examples = {}
    for x in entries:
        rows = {k: get(x, k)["trace"] for k in ("field", "teacher", *ALTERNATIVES)}
        for j, y in enumerate(rows["field"]):
            assert all(y["qid"] == v[j]["qid"] for v in rows.values())
            f = y["verified"]
            d = rows[best][j]["verified"]
            teacher = rows["teacher"][j]["verified"]
            others = [k for k in DIRECT if rows[k][j]["verified"]]
            keys = [
                "both" if f and d else "neither" if not (f or d) else "field" if f else "direct"
            ]
            if f and not others:
                keys.append("only_field")
            if teacher and not f:
                keys.append("broke")
            if not teacher and f:
                keys.append("gained")
            for key in keys:
                diffs[key] += 1
                examples.setdefault(
                    key,
                    dict(
                        i=x["i"],
                        qid=y["qid"],
                        field=y,
                        direct=rows[best][j],
                        teacher=rows["teacher"][j],
                        other_verified=others,
                        errors=get(x, "field")["examples"],
                    ),
                )
    return dict(best=best, counts=dict(diffs), cases=examples)


def aggregate(entries, seed=SEED):
    w = draws([x["group"] for x in entries], seed)
    assert w.shape == (DRAWS + 1, len(entries))
    times = []
    summary = []
    stats = {}
    for method in ("teacher", "field", *ALTERNATIVES):
        stats[method], row, cost = values(w, entries, method)
        summary.append(row)
        times.append(cost)
    comparisons = []
    for metric in stats["field"]:
        sign = -1 if metric in ("rrse", "raw_error", "lost") else 1
        scores = {k: s[metric] for k, s in stats.items()}
        for panel, rivals in PANELS:
            main = metric in PRIMARY and panel == "direct"
            t = gain(scores, "field", rivals, sign, ADJUST if main else 1)
            if not main:
                t.update(sim_lo="", sim_hi="", passes="")
            comparisons.append(dict(metric=metric, panel=panel, primary=int(main), **t))
    main = [r for r in comparisons if r["primary"]]
    assert len(main) == len(PRIMARY)
    verified = next(r["rival"] for r in main if r["metric"] == "verified")
    selections = {}
    for k in METHODS:
        cfg = Counter(get(x, k)["write"]["index"] for x in entries)
        selections[k] = [int(cfg[j]) for j in range(len(DESIGNS) * 2)]
    report = dict(
        passages=len(entries),
        groups=len(set(x["group"] for x in entries)),
        draws=DRAWS,
        seed=seed,
        paid_bytes=sum(r["cap"] for r in entries),
        source_bytes=sum(r["source_bytes"] for r in entries),
        header_bytes=32 * len(entries),
        region_bytes=sum(get(r, "field")["write"]["rate"]["regions"] for r in entries),
        sign_bits=sum(get(r, "field")["write"]["rate"]["signs"] for r in entries),
        at_least_source=sum(x["cap"] >= x["source_bytes"] for x in entries),
        elapsed_s=sum(x["elapsed_s"] for x in entries),
        encoding_s=sum(x["encoded_s"] for x in entries),
        writer_peak=max(x["writer_peak"] for x in entries),
        selector=dict(Counter(x["selected"] for x in entries)),
        selection=selections,
        packets=len(entries) * len(MODES),
        passed=sum(int(r["passes"]) for r in main),
        discordance=discordant(entries, verified),
    )
    return summary, times, comparisons, report


def collect(b, check_packets=True):
    sites = json.loads((ROOT / "drop-split.json").read_text())["held"]["rows"]
    pin = lock()
    records = []
    for i, raw in enumerate(sites):
        path, folder = names("held", i, b)
        if not path.is_file():
            raise ValueError(f"Incomplete panel at {i}")
        row = json.loads(path.read_text())
        validate(row, i, b, raw, pin, folder if check_packets else None)
        records.append(row)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("bits", type=int, choices=RATES)
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    entries = collect(args.bits, not args.archived)
    stats, times, comp, report = aggregate(entries)
    stem = f"turn-held-{args.bits}"
    for name, t in (("summary", stats), ("costs", times), ("comparisons", comp)):
        save_csv(ROOT / f"{stem}-{name}.csv", t)
    save_json(ROOT / f"{stem}-audit.json", report)
    for r in comp:
        if r["primary"]:
            print(r, flush=True)
    print("verified", stem, report["packets"], report["passed"], flush=True)


if __name__ == "__main__":
    main()
