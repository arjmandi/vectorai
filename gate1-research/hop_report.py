"""Paired source-component analysis of all short held MuSiQue-Ans contexts."""

import argparse
import json
from collections import Counter

import numpy as np
from hop_choice import ARMS, DIRECT, RATES, RIVALS
from hop_split import SPLIT
from hop_trial import paths, verify_item
from qa_report import draws, gain
from surface_fit import ROOT

from common import save_csv, save_json

PRIMARY = (
    "rrse",
    "correct",
    "original",
    "steps",
    "chain",
    "all_supports",
    "whole_chain",
    "step_48",
    "step_112",
    "step_224",
    "zoom_mean",
)
DRAWS = 10000
SEED = 160377
FAMILY = len(RATES) * len(PRIMARY)
METHODS = (*ARMS, "selector", "teacher", "wording")
FIELDS = (
    "correct",
    "pieces",
    "n_steps",
    "possible",
    "original",
    "last",
    "chain",
    "steps",
    "supports",
    "all_supports",
    "whole_chain",
    "step_48",
    "step_112",
    "step_224",
    "original_48",
    "original_112",
    "original_224",
    "sse",
)


def get(item, key):
    if key in ("teacher", "wording"):
        return item[key]
    return item["outcomes"][item["selected"] if key == "selector" else key]


def detail(item, key):
    x = get(item, key)
    src = item["source"]
    first = x["trace"][0]
    return dict(
        method=key,
        i=src["i"],
        group=src["group"],
        center=item["center"],
        energy=item["energy"],
        answer_f1=first["token_f1"],
        normalized=first["normalized"],
        orig_paragraph=first["in_paragraph"],
        exact=first["exact"],
        step_f1=sum(r["token_f1"] for r in x["trace"][1:]),
        **{k: x[k] for k in FIELDS},
    )


def summarize(data, w):
    totals = {
        k: w @ np.array([a[k] for a in data], float)
        for k in data[0]
        if k not in ("i", "group", "method")
    }
    stats = dict(
        rrse=100 * np.sqrt(totals["sse"] / totals["center"]),
        raw_error=100 * np.sqrt(totals["sse"] / totals["energy"]),
    )
    for key in (
        "answer_f1",
        "normalized",
        "orig_paragraph",
        "exact",
        "original",
        "chain",
        "last",
        "all_supports",
        "whole_chain",
        "original_48",
        "original_112",
        "original_224",
    ):
        stats[key] = 100 * totals[key] / w.sum(1)
    for key in ("step_f1", "steps", "supports", "step_48", "step_112", "step_224"):
        stats[key] = 100 * totals[key] / totals["n_steps"]
    stats["correct"] = 100 * totals["correct"] / totals["pieces"]
    stats["zoom_mean"] = sum(stats["step_" + k] for k in ("48", "112", "224")) / 3
    summary = dict(method=data[0]["method"], sources=len(data))
    for k, v in totals.items():
        if k in ("answer_f1", "step_f1"):
            summary[k] = float(stats[k][0])
        else:
            summary[k] = float(v[0]) if k in ("sse", "center", "energy") else int(v[0])
    for k in ("rrse", "raw_error", "zoom_mean"):
        summary[k] = float(stats[k][0])
    return stats, summary


def cost(entries, key):
    chosen = [get(r, key) for r in entries]
    ledger = Counter(header=0, regions=0, signs=0, body=0, rounding=0, padding=0)
    for v in chosen:
        rate = v["write"]["rate"]
        for k in ledger:
            ledger[k] += rate.get(k, 0)
    nbytes = sum(r["cap"] for r in entries)
    if (
        8 * (nbytes - sum(ledger[k] for k in ("header", "regions", "body", "padding")))
        != ledger["rounding"] + ledger["signs"]
    ):
        raise ValueError("Invalid byte accounting")
    attempts = [
        [get(r, k)["write"] for k in (DIRECT if key == "selector" else [key])] for r in entries
    ]
    totals = dict(
        method=key,
        bytes=nbytes,
        **ledger,
        state_fill_bits=sum(v["write"]["rate"].get("fill_bits", 0) for v in chosen),
        write_s=sum(
            max(x["pre_s"] for x in trials) + sum(x["fit_s"] for x in trials) for trials in attempts
        ),
        independent_s=sum(x["write_s"] for trials in attempts for x in trials),
        peak=max(x["peak"] for x in chosen),
        p95_s=float(np.quantile([x["read_s"] for x in chosen], 0.95)),
        **{
            k: sum(x[k] for x in chosen)
            for k in ("read_s", "solve_s", "lex_s", "qa_s", "wall_s", "calls")
        },
    )
    return totals


def analyze(entries, rate):
    groups = [a["source"]["group"] for a in entries]
    w = draws(groups, SEED + RATES.index(rate))
    if w.shape != (DRAWS + 1, len(entries)):
        raise ValueError("Wrong pairing")
    scores = {}
    table = []
    detail_rows = []
    for key in METHODS:
        rows = [detail(x, key) for x in entries]
        detail_rows.extend(rows)
        scores[key], record = summarize(rows, w)
        table.append(record)
    checks = []
    for metric in PRIMARY:
        z = {k: v[metric] for k, v in scores.items()}
        sign = -1 if metric == "rrse" else 1
        checks.append(dict(metric=metric, **gain(z, "field", RIVALS, sign, FAMILY)))
    audit = dict(
        rate=rate,
        items=len(entries),
        groups=len(set(groups)),
        packets=len(entries) * len(ARMS),
        draws=DRAWS,
        seed=SEED + RATES.index(rate),
        family=FAMILY,
        passed=sum(c["passes"] for c in checks),
        steps=sum(a["source"]["steps"] for a in entries),
        bytes=sum(a["cap"] for a in entries),
        raw_bytes=sum(a["source"]["bytes"] for a in entries),
        pieces=sum(a["source"]["n"] for a in entries),
        selector=dict(Counter(a["selected"] for a in entries)),
        settings={
            key: dict(Counter(get(z, key)["write"]["setting"] for z in entries)) for key in ARMS
        },
        all_writes_including_encoder_s=sum(a["all_writes_s"] for a in entries),
        encode_s=sum(a["encoder_s"] for a in entries),
        writer_peak=max(a["writer_peak"] for a in entries),
        teacher_s=sum(a["teacher"]["read_s"] for a in entries),
        total_s=sum(a["total_s"] for a in entries),
    )
    return dict(
        summary=table,
        comparisons=checks,
        costs=[cost(entries, k) for k in (*ARMS, "selector")],
        sources=detail_rows,
    ), audit


def collect(rate, archived=False, dev=False):
    from hop_run import lock

    pin = "development" if dev else lock(archived=archived)
    split = "dev" if dev else "held"
    spec = json.loads(SPLIT.read_text())[split]
    if dev:
        spec = spec[:1]
    out = []
    for source in spec:
        path, folder = paths(split, rate, source["i"])
        row = json.loads(path.read_text())
        verify_item(row, source, split, rate, pin, None if archived else folder)
        out.append(row)
    if not dev and (len(out) != 36 or len({x["source"]["group"] for x in out}) != 19):
        raise ValueError("Missing groups")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rate", choices=RATES)
    parser.add_argument("--archived", action="store_true")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    entries = collect(args.rate, args.archived, args.dev)
    table, audit = analyze(entries, args.rate)
    stem = "hop-" + ("dev" if args.dev else "held") + "-" + args.rate
    for name, rows in table.items():
        save_csv(ROOT / f"{stem}-{name}.csv", rows)
    save_json(ROOT / f"{stem}-audit.json", audit)
    print("verified", audit["items"], audit["groups"], audit["packets"], flush=True)


if __name__ == "__main__":
    main()
