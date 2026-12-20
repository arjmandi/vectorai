"""Only after a complete locked rate. Partition response errors and locate witnesses."""

import argparse
import json
from collections import Counter

from drop_data import align
from qa_metrics import canonical
from relation_blocks import collection
from relation_report import ELIGIBLE, aggregate, collect, policy
from relation_trial import MODES
from surface_fit import ROOT, checked
from surface_grade import decoded

from common import save_csv, save_json


def possibility(tok, doc, q):
    allowed = [canonical(x) for x in q["answers"]]
    return [
        (i, j)
        for i, j in q["spans"]
        if 0 < j - i <= 32 and canonical(decoded(tok, doc.ids[i:j])) in allowed
    ]


def pattern(q):
    if q["verified"]:
        return "verified"
    if q["exact"] and q["located"]:
        return "wording"
    if q["exact"]:
        return "elsewhere"
    if q["located"]:
        return "changed"
    return "neither"


def review(rows, audit, tok, corpus):
    methods = ("teacher", *MODES, "policy")
    winner = audit["discordance"]["best"]
    totals = {
        k: Counter(
            verified=0,
            wording=0,
            elsewhere=0,
            changed=0,
            neither=0,
            missed_reference=0,
            displaced=0,
            same_interval=0,
            new_hit=0,
        )
        for k in methods
    }
    flags = Counter()
    examples = {}
    groups = []
    for row, text in zip(rows, corpus, strict=True):
        doc = align(tok, text)
        if row["uid"] != doc.uid or row["questions"] != len(doc.question_rows):
            raise ValueError("Wrong question set")
        out = {**row["outcomes"], "teacher": row["teacher"]}
        counts = Counter()
        for j, q in enumerate(doc.question_rows):
            traces = {k: out[k]["trace"][j] for k in methods}
            if {r["qid"] for r in traces.values()} != {q["qid"]}:
                raise ValueError("Trace order changed")
            ok = possibility(tok, doc, q)
            t = traces["teacher"]
            if not ok and any(x["verified"] for x in traces.values()):
                raise ValueError("Impossible success")
            counts["available"] += int(bool(ok))
            counts["questions"] += 1
            counts["no_interval"] += int(not q["spans"])
            counts["many_intervals"] += int(len(ok) > 1)
            for k, x in traces.items():
                c = totals[k]
                c[pattern(x)] += 1
                if x["verified"] and tuple(x["range"]) not in ok:
                    raise ValueError("Unreachable answer")
                if t["verified"] and not x["verified"]:
                    c["missed_reference"] += 1
                    c["same_interval" if x["range"] == t["range"] else "displaced"] += 1
                c["new_hit"] += int(x["verified"] and not t["verified"])
            f, d = traces["field"], traces[winner]
            exclusive = bool(f["verified"] and not any(traces[k]["verified"] for k in ELIGIBLE))
            categories = [
                ("field_only", f["verified"] and not d["verified"]),
                ("exclusive", exclusive),
                ("direct_only", d["verified"] and not f["verified"]),
                ("both", d["verified"] and f["verified"]),
                ("neither", not d["verified"] and not f["verified"]),
                (
                    "reference_lost_same",
                    t["verified"] and not f["verified"] and f["range"] == t["range"],
                ),
                (
                    "reference_lost_shift",
                    t["verified"] and not f["verified"] and f["range"] != t["range"],
                ),
                ("reference_gain", f["verified"] and not t["verified"]),
                ("impossible", not ok),
            ]
            for name, test in categories:
                if not test:
                    continue
                counts[name] += 1
                if name in examples:
                    continue

                def record(x, doc=doc):
                    a, b = x["range"]
                    return dict(**x, source_at_guess=decoded(tok, doc.ids[a:b])[:72])

                examples[name] = dict(
                    i=row["i"],
                    j=j,
                    qid=q["qid"],
                    prompt=q["question"][:128],
                    answers=q["answers"][:2],
                    intervals=ok[:3],
                    field=record(f),
                    rival=record(d),
                    teacher=record(t),
                    direct_method=row["selected"] if winner == "policy" else winner,
                )
        flags.update(counts)
        groups.append(
            dict(
                i=row["i"],
                **{
                    k: counts[k]
                    for k in (
                        "questions",
                        "available",
                        "field_only",
                        "direct_only",
                        "both",
                        "neither",
                        "exclusive",
                        "reference_gain",
                        "reference_lost_shift",
                        "reference_lost_same",
                    )
                },
            )
        )
    for c in totals.values():
        if (
            sum(c[x] for x in ("verified", "wording", "elsewhere", "changed", "neither"))
            != flags["questions"]
            or c["missed_reference"] != c["displaced"] + c["same_interval"]
        ):
            raise ValueError("Bad partition")
    return (
        dict(cap=audit["cap"], winner=winner, flags=dict(flags), examples=examples),
        [dict(method=k, **c) for k, c in totals.items()],
        groups,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cap", type=int, choices=(1792, 2048))
    parser.add_argument("--archived", action="store_true")
    args = parser.parse_args()
    rows = collect(args.cap, args.archived)
    audit = aggregate(rows, args.cap)[-1]
    stem = f"relation-held-{args.cap}-"
    saved = json.loads((ROOT / (stem + "audit.json")).read_text())
    if audit["discordance"] != saved["discordance"] or audit["passed"] != saved["passed"]:
        raise ValueError("Changed audit")
    tok = checked()
    corpus = collection(tok)[0]["held"]
    doc, table, groups = review([policy(r) for r in rows], audit, tok, corpus)
    save_json(ROOT / (stem + "evidence.json"), doc)
    save_csv(ROOT / (stem + "partition.csv"), table)
    save_csv(ROOT / (stem + "sources.csv"), groups)
    print(doc["flags"])


if __name__ == "__main__":
    main()
