"""Short development examples where the date moves or exact answers still fail."""

import json

from counter_data import split
from counter_screen import RATES
from drop_data import align
from surface_fit import ROOT, checked
from surface_grade import decoded

from common import save_json


def exact(doc, tok, j, trace):
    q = doc.question_rows[j]
    assert q["qid"] == trace["qid"]
    a, b = q["spans"][0]
    i, k = trace["range"]
    return dict(
        correct=decoded(tok, doc.ids[a:b]),
        expected=[a, b],
        returned=decoded(tok, doc.ids[i:k])[:60],
        interval=[i, k],
    )


def main():
    tok = checked()
    pair = split(tok)[0]["dev"][0]
    docs = [align(tok, raw) for raw in pair]
    receipts = [json.loads((ROOT / f"counter-pilot-{cap}.json").read_text()) for cap in RATES]
    out = {}
    for j, q in enumerate(docs[0].question_rows):
        sample = dict(qid=q["qid"], question=q["question"][:110])
        for doc, side in zip(docs, ("before", "after"), strict=True):
            reference = receipts[-1]["sides"][side]["teacher"]
            assert reference["tokens"] == reference["top1"]
            sample[side] = exact(doc, tok, j, reference["trace"][j])
        hits = {}
        for t in receipts:
            rows = list(t["sides"].values())
            for mode in ("teacher", "field", "single"):
                tr = [
                    (r["teacher"] if mode == "teacher" else r["outcomes"][mode])["trace"][j]
                    for r in rows
                ]
                assert all(a["qid"] == q["qid"] for a in tr)
                hits[f"{t['cap']}-{mode}"] = [a["verified"] for a in tr]
        sample["verified"] = hits
        label = "success" if all(hits["896-teacher"]) else "failure"
        out.setdefault(label, sample)
    save_json(ROOT / "counter-pilot-examples.json", out)
    print(out, flush=True)


if __name__ == "__main__":
    main()
