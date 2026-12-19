"""Annotation-only upper bounds on the published span protocol. No output optimization."""

import argparse
import json
from collections import Counter
from time import perf_counter as clock

import numpy as np
from qa_metrics import WIDTHS, canonical, interval, word_flags
from surface_fit import ROOT
from surface_grade import decoded

from common import save_json


def feasible(doc, q, tok, limit=32):
    allowed = [canonical(x) for x in q["answers"]]
    return [
        (i, j)
        for i, j in q["spans"]
        if 0 < j - i <= limit and canonical(decoded(tok, doc.ids[i:j])) in allowed
    ]


def zoom_possible(doc, q, tok, flags, offsets):
    starts = np.flatnonzero(flags[doc.ids])
    results = []
    for a, b in feasible(doc, q, tok):
        levels = []
        for k in WIDTHS:
            loc = interval(starts, len(doc.ids), a, k)
            if loc is None or not loc[0] <= a < b <= loc[1]:
                levels.append((0, 0))
            else:
                i, j = loc
                raw = doc.text[offsets[i][0] : offsets[j - 1][1]]
                levels.append((1, int(raw == decoded(tok, doc.ids[i:j]))))
        results.append(levels)
    return np.max(results, axis=0) if results else np.zeros((3, 2), int)


def compute(panel, docs, tok, seq, uncased):
    out = []
    flags = word_flags(tok) if uncased else None
    samples = {}
    for i, (doc, x) in enumerate(zip(docs, seq, strict=True)):
        counts = Counter()
        assert doc.uid == x["uid"]
        offsets = tok.encode(doc.text, add_special_tokens=False).offsets
        for j, q in enumerate(doc.question_rows):
            possible = feasible(doc, q, tok)
            counts["n"] += 1
            if possible:
                counts["attainable"] += 1
                if uncased:
                    for m, (norm, raw) in zip(
                        WIDTHS, zoom_possible(doc, q, tok, flags, offsets), strict=True
                    ):
                        counts[f"normalized_{m}"] += int(norm)
                        counts[f"literal_{m}"] += int(raw)
                continue
            assert not x["teacher"]["trace"][j]["verified"]
            assert all(not arm["trace"][j]["verified"] for arm in x["outcomes"].values())
            reason = (
                "missing"
                if not q["spans"]
                else "length"
                if all(b - a > 32 for a, b in q["spans"])
                else "wording"
            )
            counts[reason] += 1
            if reason not in samples:
                samples[reason] = dict(
                    i=i,
                    qid=q["qid"],
                    required=q["answers"][0][:45],
                    decoded=[decoded(tok, doc.ids[a:b])[:45] for a, b in q["spans"][:2]],
                )
        out.append(dict(i=i, counts=dict(counts)))
    totals = Counter()
    for r in out:
        totals.update(r["counts"])
    return dict(panel=panel, examples=samples, rows=out, counts=dict(totals))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("test", "transfer", "held"))
    parser.add_argument("rate", type=int)
    args = parser.parse_args()
    start = clock()
    k = args.panel
    qa = k != "held"
    stem = f"qa-{k}-{args.rate}" if qa else f"turn-held-{args.rate}"
    result = json.loads((ROOT / (stem + "-audit.json")).read_text())
    if qa:
        from qa_data import checked_model, cohorts
        from qa_report import collect

        tok = checked_model()
        docs = cohorts(tok, True)[k]
        seq = collect(k, args.rate, False)
    else:
        from drop_data import align, split
        from surface_fit import checked
        from turn_report import collect

        tok = checked()
        docs = [align(tok, x) for x in split(tok)[0]["held"]]
        seq = collect(args.rate, False)
    assert len(seq) == result["passages"]
    out = compute(k, docs, tok, seq, qa)
    out.update(elapsed_s=clock() - start, source=stem)
    save_json(ROOT / (stem + "-bounds.json"), out)
    print(out["counts"], flush=True)


if __name__ == "__main__":
    main()
