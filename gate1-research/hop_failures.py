"""Audit missing support vs readout after a complete MuSiQue-Ans rate."""

import argparse
import csv
import json
from collections import Counter

from hop_choice import RATES, RIVALS
from hop_grade import prompts
from hop_prompts import REF
from hop_report import METHODS, collect, get
from hop_split import SPLIT, take
from surface_fit import ROOT, checked

from common import digest, save_csv, save_json

REASONS = (
    "verified",
    "unavailable",
    "missing_evidence",
    "exact_words",
    "exact_paragraph",
    "evidence_only",
)


def label(guess, exact_words):
    if guess["verified"]:
        return "verified"
    if not guess["possible"]:
        return "unavailable"
    if not guess["evidence"]:
        return "missing_evidence"
    if exact_words:
        return "exact_words"
    return "exact_paragraph" if guess["whole"] else "evidence_only"


def stage(item, m, qs, k):
    src = item["source"]
    out = get(item, m)
    x = out["trace"][k]
    parents = [int(n) for n in REF.findall(qs[k])] if k else []
    if not all(0 < j < k for j in parents):
        raise ValueError("Noncausal dependency")
    wrong_parent = any(not out["trace"][j]["verified"] for j in parents)
    exact = out["correct"] == out["pieces"]
    teacher = get(item, "teacher")["trace"][k]
    raw = get(item, "wording")["trace"][k]
    eq = x["a"] == raw["a"] and x["b"] == raw["b"]
    if exact and (not eq or x["verified"] != raw["verified"]):
        raise ValueError("Same words changed the answer")
    agree = any(get(item, r)["trace"][k]["verified"] for r in RIVALS)
    return dict(
        i=src["i"],
        group=src["group"],
        method=m,
        k=k,
        task="step" if k else "original",
        label=label(x, exact),
        end=int(k == out["n_steps"]),
        dependent=int(bool(parents)),
        parent_missed=int(wrong_parent),
        exact_words=int(exact),
        exact_state=int(out["sse"] == 0 and m != "wording"),
        whole=x["whole"],
        evidence=x["evidence"],
        in_support=x["in_paragraph"],
        exact=x["exact"],
        located=x["located"],
        verified=x["verified"],
        teacher=teacher["verified"],
        raw=raw["verified"],
        raw_location=int(eq),
        rival_union=int(agree),
    )


def groups(rows):
    if not rows:
        raise ValueError("No rows")
    methods = sorted(set(r["method"] for r in rows))
    for mode in methods:
        for task in ("original", "step"):
            bucket = [r for r in rows if r["method"] == mode and r["task"] == task]
            if not bucket:
                raise ValueError("Missing task")
            freq = Counter(r["label"] for r in bucket)
            if set(freq) - set(REASONS):
                raise ValueError("Invalid classification")
            hit = sum(r["verified"] for r in bucket)
            if hit != freq["verified"]:
                raise ValueError("Success classification mismatch")
            yield dict(
                method=mode,
                task=task,
                n=len(bucket),
                **{k: freq[k] for k in REASONS},
                wrong_exact_state=sum(r["exact_state"] * (1 - r["verified"]) for r in bucket),
                raw_lost=sum(r["raw"] * (1 - r["verified"]) for r in bucket),
                raw_gained=sum((1 - r["raw"]) * r["verified"] for r in bucket),
                exclusive=sum((1 - r["rival_union"]) * r["verified"] for r in bucket),
                parent_missed=sum(r["parent_missed"] for r in bucket),
                failed_with_parent_miss=sum(
                    r["parent_missed"] * (1 - r["verified"]) for r in bucket
                ),
                failed_in_wrong_paragraph=sum(
                    (1 - r["in_support"]) * (1 - r["verified"]) for r in bucket
                ),
                correct_words_wrong_place=sum(r["exact"] * (1 - r["located"]) for r in bucket),
            )


def example(item, k, qs, rival):
    models = tuple(dict.fromkeys(("field", rival, "selector", "teacher", "wording")))
    return dict(
        i=item["source"]["i"],
        k=k,
        query=qs[k][:160],
        original=qs[0][:160],
        target=get(item, "wording")["trace"][k]["truth"],
        answers={
            m: [
                dict(
                    text=t["predicted"],
                    interval=[t["a"], t["b"]],
                    support=t["support"],
                    evidence=t["evidence"],
                    verified=t["verified"],
                )
                for t in get(item, m)["trace"]
            ]
            for m in models
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rate", choices=RATES)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    stem = f"hop-{scope}-{args.rate}"
    src = ROOT / f"{stem}-audit.json"
    audit = json.loads(src.read_text())
    if audit["packets"] != (16 if args.dev else 576):
        raise ValueError("Complete the rate first")
    items = collect(args.rate, args.archived, args.dev)
    with (ROOT / f"{stem}-comparisons.csv").open(newline="") as f:
        best = {r["metric"]: r["rival"] for r in csv.DictReader(f)}
    docs = {
        spec["i"]: prompts(raw)
        for spec, raw, _ in take(checked(), json.loads(SPLIT.read_text()), scope)
    }
    records = []
    examples = {}
    chain = Counter()
    for item in items:
        qs = docs[item["source"]["i"]]
        for m in METHODS:
            for k in range(len(qs)):
                rec = stage(item, m, qs, k)
                records.append(rec)
                if m != "field":
                    continue
                other = best["steps" if k else "original"]
                direct = get(item, other)["trace"][k]["verified"]
                field = rec["verified"]
                reasons = [rec["label"]]
                if field != direct:
                    reasons.append("field" if field else "rival")
                if field != rec["raw"]:
                    reasons.append("gained" if field else "lost")
                if field and not rec["rival_union"]:
                    reasons.append("exclusive")
                for reason in reasons:
                    key = rec["task"] + "_" + reason
                    if key not in examples:
                        examples[key] = example(item, k, qs, other)
        field = get(item, "field")
        chain["verified"] += field["chain"]
        chain["exclusive"] += int(field["chain"] and not any(get(item, m)["chain"] for m in RIVALS))
        if not field["chain"]:
            key = (
                "missing_support"
                if not field["all_supports"]
                else "exact_words"
                if field["correct"] == field["pieces"]
                else "intact_paragraphs"
                if field["whole_chain"]
                else "neighborhoods"
            )
            chain[key] += 1
    summary = list(groups(records))
    with (ROOT / f"{stem}-summary.csv").open(newline="") as f:
        totals = {r["method"]: r for r in csv.DictReader(f)}
    for g in summary:
        t = totals[g["method"]]
        metric = "original" if g["task"] == "original" else "steps"
        if g["verified"] != int(t[metric]) or g["n"] != int(
            t["sources" if metric == "original" else "n_steps"]
        ):
            raise ValueError("Changed counts")
    save_csv(ROOT / f"{stem}-events.csv", records)
    save_csv(ROOT / f"{stem}-partition.csv", summary)
    save_json(
        ROOT / f"{stem}-failures.json",
        dict(source=digest(src), chain=dict(chain), best=best, examples=examples),
    )
    print("verified", len(items), len(records), len(summary))


if __name__ == "__main__":
    main()
