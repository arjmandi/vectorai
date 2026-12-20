"""Grader-only intervention on the full-wording reference, after a complete cap.

For each structured step replace previous answer strings with correct strings.
No deployed method is allowed to read this information. A correct prefix gives
identical prompts, so a first verification failure cannot move.
"""

import argparse
import json
import resource
from time import perf_counter as clock

import numpy as np
from hop_extended import enlarged
from hop_grade import prompts, support
from hop_prompts import REF, expand, respond
from hop_report import collect
from hop_split import SPLIT, take
from qa_report import DRAWS, draws
from surface_fit import MODEL, ROOT, checked
from surface_public import load, spans

from common import digest, save_csv, save_json

SEED = 505137


def fail(trace):
    return next((j for j, x in enumerate(trace[1:], 1) if not x["verified"]), None)


def compare(original, changed):
    if len(original) != len(changed) or original[0] != changed[0]:
        raise ValueError("Original question changed")
    k = fail(original)
    if k != fail(changed) or original[: k + 1 if k else None] != changed[: k + 1 if k else None]:
        raise ValueError("Changed the first error")
    return k


def trial(tok, head, source, doc, raw, item):
    t = clock()
    qs = prompts(doc)
    truth = support(tok, raw, doc)
    actual = respond(tok, raw, qs, head)
    replay = enlarged(tok, raw, raw, actual, truth)
    if replay["trace"] != item["wording"]["trace"]:
        raise ValueError("Full wording QA trace changed")
    elapsed = clock() - t
    answers = [step["answer"].strip() for step in doc["question_decomposition"]]
    estimated = []
    tested = []
    detail = []
    t = clock()
    for j, q in enumerate(qs):
        asked = expand(q, estimated) if j else q
        oracle = expand(q, answers[: j - 1]) if j else q
        a, b = map(int, actual[j])
        x, y = map(int, head(tok, raw, [oracle])[0])
        if asked == oracle and (a, b) != (x, y):
            raise ValueError("Identical prompts yielded different spans")
        if j:
            estimated.append(
                tok.decode(raw[a:b].tolist(), skip_special_tokens=False).strip() if a >= 0 else ""
            )
        tested.append((x, y))
        detail.append(
            dict(
                k=j,
                dependent=int(j > 0 and bool(REF.findall(q))),
                changed_prompt=int(asked != oracle),
                changed_span=int((a, b) != (x, y)),
                actual=asked[:140],
                given=oracle[:140],
            )
        )
    forced = enlarged(tok, raw, raw, np.asarray(tested), truth)
    first = compare(replay["trace"], forced["trace"])
    for r, a, b in zip(detail, replay["trace"], forced["trace"], strict=True):
        r.update(
            verified=a["verified"],
            forced=b["verified"],
            expected=a["truth"],
            predicted=a["predicted"],
            replacement=b["predicted"],
        )
    return dict(
        i=source["i"],
        group=source["group"],
        first=first,
        steps=len(qs) - 1,
        detail=detail,
        replay_s=elapsed,
        forced_s=clock() - t,
    )


def summarize(rows, dev):
    tasks = []
    for row in rows:
        a = row["detail"][1:]
        tasks.append(
            dict(
                i=row["i"],
                group=row["group"],
                chain=int(row["first"] is None),
                steps=len(a),
                last=a[-1]["verified"],
                last_forced=a[-1]["forced"],
                verified=sum(x["verified"] for x in a),
                forced=sum(x["forced"] for x in a),
                gained=sum(x["forced"] and not x["verified"] for x in a),
                lost=sum(x["verified"] and not x["forced"] for x in a),
                dependent=sum(x["dependent"] for x in a),
                changed=sum(x["changed_prompt"] for x in a),
                moved=sum(x["changed_span"] for x in a),
                corrected=sum(x["changed_prompt"] * (x["forced"] - x["verified"]) for x in a),
            )
        )
    totals = {k: sum(r[k] for r in tasks) for k in tasks[0] if k not in ("i", "group")}
    if totals["corrected"] != totals["forced"] - totals["verified"]:
        raise ValueError("Impossible transition")
    intervals = []
    if not dev:
        w = draws([x["group"] for x in tasks], SEED)

        def col(key):
            return w @ np.asarray([x[key] for x in tasks], float)

        for k, change, n in (
            ("steps", col("forced") - col("verified"), col("steps")),
            ("last", col("last_forced") - col("last"), w.sum(1)),
        ):
            delta = 100 * change / n
            lo, hi, L, U = np.quantile(delta[1:], [0.025, 0.975, 0.0125, 0.9875])
            intervals.append(dict(metric=k, gain=delta[0], lo=lo, hi=hi, sim_lo=L, sim_hi=U))
    return tasks, totals, intervals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    scope = "dev" if args.dev else "held"
    base = f"hop-{scope}-fixed"
    path = ROOT / f"{base}-audit.json"
    if json.loads(path.read_text())["packets"] != (16 if args.dev else 576):
        raise ValueError("Finish the registered fixed rate")
    previous = collect("fixed", args.archived, args.dev)
    start = clock()
    tok = checked()
    model = load(MODEL)
    docs = {s["i"]: (s, d, x) for s, d, x in take(tok, json.loads(SPLIT.read_text()), scope)}
    records = []

    def head(*args):
        return spans(model, *args)

    for it in previous:
        spec, doc, ids = docs[it["source"]["i"]]
        records.append(trial(tok, head, spec, doc, ids, it))
        print(len(records), len(previous), round(clock() - start, 1), flush=True)
    table, totals, intervals = summarize(records, args.dev)
    save_csv(ROOT / f"{base}-cascade.csv", table)
    save_json(
        ROOT / f"{base}-cascade.json",
        dict(
            source=digest(path),
            totals=totals,
            intervals=intervals,
            elapsed=clock() - start,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            seed=SEED,
            draws=0 if args.dev else DRAWS,
            records=records,
        ),
    )


if __name__ == "__main__":
    main()
