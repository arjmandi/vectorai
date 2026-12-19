"""Post-panel rate transitions, with the direct maximum recalculated at each rate."""

import argparse
import json
from collections import Counter

import numpy as np
from qa_report import draws
from surface_fit import ROOT

from common import save_csv, save_json

SEED = 510723
ALLOWED = {
    "held": ((12, 13), (13, 16), (12, 16)),
    "test": ((1280, 2048),),
    "transfer": ((1280, 2048),),
}


def panel(kind, rate, packets):
    name = f"turn-held-{rate}" if kind == "held" else f"qa-{kind}-{rate}"
    audit = json.loads((ROOT / (name + "-audit.json")).read_text())
    if kind == "held":
        from turn_report import DIRECT, collect

        data = collect(rate, packets)
        rival = DIRECT
    else:
        from qa_report import RIVALS, collect

        data = collect(kind, rate, packets)
        rival = RIVALS
    if len(data) != audit["passages"]:
        raise ValueError("Rate panel incomplete")
    return data, rival


def get(doc, key):
    return doc["outcomes"][doc["selected"] if key == "selector" else key]


def transition(i, x, y, key, examples):
    a, b = get(x, key), get(y, key)
    if x["cap"] >= y["cap"]:
        raise ValueError("Comparison needs two ordered rates")
    for k in ("i", "lock", "group", "uid", "target", "questions", "energy"):
        if x[k] != y[k]:
            raise ValueError(f"Different source, state or questions at {i} on {k}")
    if x["teacher"]["trace"] != y["teacher"]["trace"]:
        raise ValueError(f"Unmatched full-state readout at {i}")
    traces = x["teacher"]["trace"]
    less = b["sse"] < a["sse"]
    more = b["top1"] > a["top1"]
    table = Counter(
        records=1,
        q=len(traces),
        low=a["verified"],
        high=b["verified"],
        lower_sse=int(less),
        higher_sse=int(b["sse"] > a["sse"]),
        more_pieces=int(more),
        fewer_pieces=int(b["top1"] < a["top1"]),
        low_pieces=a["top1"],
        high_pieces=b["top1"],
        pieces=b["tokens"],
        bytes_low=x["cap"],
        bytes_high=y["cap"],
    )
    for k in (
        "both",
        "neither",
        "gain",
        "loss",
        "gain_teacher",
        "loss_teacher",
        "gain_extra",
        "loss_extra",
        "loss_less_sse",
        "loss_more_pieces",
        "loss_improved_both",
        "gain_improved_both",
        "loss_moved",
        "gain_moved",
        "perfect_read_disagreement",
        "teacher",
    ):
        table[k] = 0
    for j, (s, t, f) in enumerate(zip(a["trace"], b["trace"], traces, strict=True)):
        if s["qid"] != t["qid"] or f["qid"] != s["qid"]:
            raise ValueError("Different question")
        old, new, full = [bool(r["verified"]) for r in (s, t, f)]
        table["teacher"] += int(full)
        if b["top1"] == b["tokens"] and new != full:
            table["perfect_read_disagreement"] += 1
        if old == new:
            table["both" if old else "neither"] += 1
            continue
        category = "gain" if new else "loss"
        flag = "teacher" if full else "extra"
        table[category] += 1
        table[f"{category}_{flag}"] += 1
        table[category + "_improved_both"] += int(less and more)
        table[category + "_moved"] += int(s["range"] != t["range"])
        if not new:
            table["loss_more_pieces"] += int(more)
            table["loss_less_sse"] += int(less)
        if key in ("selector", "field"):
            examples.setdefault(
                (key, category, flag, less and more),
                dict(
                    i=i,
                    j=j,
                    method=key,
                    low=s,
                    high=t,
                    teacher=f,
                    low_errors=a["tokens"] - a["top1"],
                    high_errors=b["tokens"] - b["top1"],
                    low_sse=a["sse"],
                    high_sse=b["sse"],
                    improved=bool(less and more),
                    change=category,
                    full=full,
                ),
            )
    if (
        table["low"] != table["both"] + table["loss"]
        or table["high"] != table["both"] + table["gain"]
        or table["q"] != a["nq"]
        or a["nq"] != b["nq"]
    ):
        raise ValueError("Inconsistent transition")
    return table


def limits(x, adjust):
    a = 0.025 / adjust
    lo, hi, L, U = np.quantile(x[1:], [0.025, 0.975, a, 1 - a])
    return dict(
        points=float(x[0]), lo=float(lo), hi=float(hi), joint_lo=float(L), joint_hi=float(U)
    )


def compare(low, high, direct):
    w = draws([x["group"] for x in low], SEED)
    methods = ("field", *direct)
    examples = {}
    rows = []
    scores = {}
    for k in methods:
        vv = [
            transition(i, x, y, k, examples) for i, (x, y) in enumerate(zip(low, high, strict=True))
        ]
        pooled = Counter()
        for vec in vv:
            pooled.update(vec)

        def value(name, vv=vv):
            return w @ np.array([s[name] for s in vv], float)

        den = value("q")
        scores[k] = [100 * value(v) / den for v in ("low", "high")]
        change = scores[k][1] - scores[k][0]
        rows.append(dict(method=k, **pooled, **limits(change, len(methods) + 2)))
    best = [np.max([scores[k][i] for k in direct], 0) for i in (0, 1)]
    margin = [scores["field"][j] - best[j] for j in (0, 1)]
    return dict(
        rows=rows,
        diagnostic=dict(
            seed=SEED,
            draws=len(w) - 1,
            family=len(methods) + 2,
            groups=len(set(x["group"] for x in low)),
            sources=len(low),
            best=[max(direct, key=lambda k, j=i: scores[k][j][0]) for i in (0, 1)],
            margin=[float(x[0]) for x in margin],
            direct_change=limits(best[1] - best[0], len(methods) + 2),
            margin_change=limits(margin[1] - margin[0], len(methods) + 2),
            examples=list(examples.values()),
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=ALLOWED)
    parser.add_argument("low", type=int)
    parser.add_argument("high", type=int)
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    if (args.low, args.high) not in ALLOWED[args.panel]:
        raise ValueError("Unknown combination")
    (lo, a), (hi, b) = [panel(args.panel, v, not args.archived) for v in (args.low, args.high)]
    if a != b:
        raise ValueError("Direct competitors changed")
    result = compare(lo, hi, a)
    stem = f"rates-{args.panel}-{args.low}-{args.high}"
    save_csv(ROOT / (stem + ".csv"), result["rows"])
    save_json(ROOT / (stem + ".json"), result["diagnostic"])
    print(stem, len(lo), len(a), result["diagnostic"]["margin_change"], flush=True)


if __name__ == "__main__":
    main()
