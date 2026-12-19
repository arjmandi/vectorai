"""Grader-only replays on the completed 2,048-byte textbook panel.

A single year separates a compression-induced success from the teacher.
Record the response to each single-piece year of the 2000s, then compare
the uncompressed head with the supplied true words on the full panel.
"""

import json
import resource
from collections import Counter
from time import perf_counter as clock

from qa_data import ROOT, checked_model, cohorts
from qa_encode import qa_model
from qa_head import Reader
from qa_metrics import metrics
from qa_report import collect

from common import save_json


def answers(reader, doc, prompts, words):
    coords = reader.coordinates(reader.vec[words], prompts)
    return metrics(doc, reader.tok, words, coords, True)[1]


def probe(reader, doc, rec, sample):
    assert sample["i"] == 5 and sample["j"] == 0
    j, site = sample["j"], sample["field"]["near"]
    assert doc.question_rows[j]["qid"] == sample["qid"]
    assert sample["field"]["errors"] == sample["one"]["errors"] == 1
    assert rec["teacher"]["top1"] == len(doc.ids)
    assert doc.ids[site] == reader.tok.token_to_id("2004")
    prompts = [q["question"] for q in doc.question_rows]
    rows = []
    for year in range(2000, 2010):
        words = doc.ids.copy()
        piece = reader.tok.token_to_id(str(year))
        if piece is None:
            rows.append(dict(year=year, representable=False))
            continue
        words[site] = piece
        traces = answers(reader, doc, prompts, words)
        trace = traces[j]
        if year in (2004, 2002):
            methods = ["teacher"] if year == 2004 else ["field", "one"]
            for method in methods:
                arm = rec["teacher"] if method == "teacher" else rec["outcomes"][method]
                for x, y in zip(arm["trace"], traces, strict=True):
                    assert {k: x[k] for k in y} == y
        rows.append(
            dict(
                year=year,
                representable=True,
                trace=trace,
                correct=sum(t["verified"] for t in traces),
            )
        )
    return dict(
        i=sample["i"],
        qid=sample["qid"],
        position=site,
        original="2004",
        observed="2002",
        years=rows,
    )


def main():
    start = clock()
    stem = "qa-test-2048"
    report = json.loads((ROOT / (stem + "-audit.json")).read_text())
    sample = json.loads((ROOT / (stem + "-examples.json")).read_text())["cases"]["teacher_gained"]
    seq = collect("test", 2048, False)
    tok = checked_model()
    docs = cohorts(tok, True)["test"]
    assert len(docs) == len(seq) == report["passages"]
    reader = Reader(qa_model(), None, tok)
    result = probe(reader, docs[5], seq[5], sample)
    print(
        "year", [(t["year"], t.get("trace", {}).get("range")) for t in result["years"]], flush=True
    )
    total = Counter()
    changes = []
    for i, (doc, record) in enumerate(zip(docs, seq, strict=True)):
        assert doc.uid == record["uid"]
        ref = record["teacher"]
        raw = ref["trace"]
        if ref["top1"] != len(doc.ids):
            prompts = [q["question"] for q in doc.question_rows]
            raw = answers(reader, doc, prompts, doc.ids)
            total["new_reads"] += 1
        for a, b in zip(ref["trace"], raw, strict=True):
            assert a["qid"] == b["qid"]
            total.update(
                n=1,
                teacher=a["verified"],
                exact_input=b["verified"],
                changed_positions=int(a["range"] != b["range"]),
            )
            if a["verified"] != b["verified"]:
                changes.append(dict(i=i, teacher=a, exact_input=b))
    assert total["n"] == report["questions"]
    out = dict(
        year_probe=result,
        total=dict(total),
        changes=changes,
        seconds=clock() - start,
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    save_json(ROOT / (stem + "-year.json"), out)
    print(dict(total), flush=True)


if __name__ == "__main__":
    main()
