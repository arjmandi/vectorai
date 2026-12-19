"""Aggregate completed development alternatives and track changes under matched reoptimization."""

import json

import numpy as np
from confidence_panel import MODES
from qa_report import draws, gain
from surface_fit import ROOT

from common import save_csv, save_json

KEYS = ("rrse", "verified", "preserved", "raw_48", "raw_112", "raw_224", "top1")


def collect(study="confidence"):
    manifest = json.loads((ROOT / "drop-split.json").read_text())["dev"]["rows"]
    result = []
    for i, source in enumerate(manifest):
        path = ROOT / f"{study}-dev" / f"{i:02}.json"
        entry = json.loads(path.read_text())
        assert (entry["uid"], entry["n"], entry["group"]) == (
            source["uid"],
            source["n"],
            source["group"],
        )
        for r in entry["records"].values():
            for objective, choice in r["selection"].items():
                assert choice == min(
                    range(len(r["options"])), key=lambda j: r["options"][j]["losses"][objective]
                )
                row = r["outcomes"][str(choice)]
                assert len(row["trace"]) == row["nq"] == source["queries"]
                assert sum(q["verified"] for q in row["trace"]) == row["verified"]
        result.append(entry)
    return result


def aggregate(rows):
    goals = list(rows[0]["records"]["field"]["selection"])
    w = draws([x["group"] for x in rows], 895432)
    energy = w @ np.array([x["energy"] for x in rows])
    summary = []
    stats = {}
    for mode in MODES:
        records = [r["records"][mode] for r in rows]
        for loss in goals:
            key = f"{mode}-{loss}"
            picks = [r["selection"][loss] for r in records]
            results = [r["outcomes"][str(i)] for i, r in zip(picks, records, strict=True)]

            def tot(k, results=results):
                return w @ np.asarray([r[k] for r in results])

            scores = dict(
                rrse=100 * np.sqrt(tot("sse") / energy), top1=100 * tot("top1") / tot("tokens")
            )
            for k in ("verified", "preserved", "raw_48", "raw_112", "raw_224"):
                scores[k] = 100 * tot(k) / tot("nq")
            stats[key] = scores
            summary.append(
                dict(
                    mode=mode,
                    loss=loss,
                    documents=len(rows),
                    changed=sum(
                        t != r["selection"]["original"] for t, r in zip(picks, records, strict=True)
                    ),
                    rrse=scores["rrse"][0],
                    **{
                        k: int(tot(k)[0])
                        for k in (
                            "tokens",
                            "top1",
                            "nq",
                            "verified",
                            "preserved",
                            "gained",
                            "lost",
                            "raw_48",
                            "raw_112",
                            "raw_224",
                        )
                    },
                )
            )
    contrasts = []
    for loss in goals:
        for key in KEYS:
            names = {k: v[key] for k, v in stats.items()}
            sign = -1 if key == "rrse" else 1
            for label, opponents in [
                ("same_loss", [f"{m}-{loss}" for m in MODES if m != "field"]),
                ("best_all", [k for k in names if not k.startswith("field-")]),
                ("old_field", ["field-original"]),
            ]:
                result = gain(names, f"field-{loss}", opponents, sign, len(goals) * len(KEYS) * 3)
                contrasts.append(dict(loss=loss, metric=key, comparison=label, **result))
    return summary, contrasts


def main(study="confidence"):
    rows = collect(study)
    summary, contrasts = aggregate(rows)
    save_csv(ROOT / f"{study}-development.csv", summary)
    save_csv(ROOT / f"{study}-comparisons.csv", contrasts)
    identical = {}
    for loss in rows[0]["records"]["field"]["selection"]:
        diff = 0
        for row in rows:

            def trace(mode, rec=row["records"], obj=loss):
                r = rec[mode]
                return r["outcomes"][str(r["selection"][obj])]["trace"]

            diff += sum(a != b for a, b in zip(trace("field"), trace("fast"), strict=True))
        identical[loss] = diff
    record = dict(
        unequal_question_traces_fast=identical,
        questions=sum(x["teacher"]["nq"] for x in rows),
        verified=sum(x["teacher"]["verified"] for x in rows),
        caps=sum(x["cap"] for x in rows),
        elapsed_s=sum(x["elapsed_s"] for x in rows),
        fits=sum(len(r["options"]) for x in rows for r in x["records"].values()),
        packets=sum(len(r["outcomes"]) for x in rows for r in x["records"].values()),
    )
    save_json(ROOT / f"{study}-summary.json", record)
    print(record)


if __name__ == "__main__":
    main()
