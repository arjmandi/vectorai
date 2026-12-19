"""Re-read disagreement packets after (and only after) a complete frozen audit."""

import argparse
import json
from time import perf_counter as clock

import numpy as np
from surface_fit import ROOT
from surface_grade import decoded

from common import save_json, verify


def find_examples(seq, best, direct):
    def item(r, m):
        return r["outcomes"][r["selected"] if m == "selector" else m]

    cases = {}
    for i, r in enumerate(seq):
        v = item(r, "field")
        other = item(r, best)
        for j, (f, d, t) in enumerate(
            zip(v["trace"], other["trace"], r["teacher"]["trace"], strict=True)
        ):
            assert t["qid"] == f["qid"] == d["qid"]
            a, b, c = f["verified"], d["verified"], t["verified"]
            success = [m for m in direct if item(r, m)["trace"][j]["verified"]]
            for label, flag in (
                ("only_field", a and not success),
                ("field", a and not b),
                ("direct", b and not a),
                ("teacher_lost", c and not a),
                ("teacher_gained", a and not c),
                ("all_failed", not a and not b and not c),
                ("same", a and b),
            ):
                if flag:
                    cases.setdefault(label, (i, j, success))
    return cases


def configuration(panel, amount):
    stem = f"qa-{panel}-{amount}" if panel != "held" else f"turn-held-{amount}"
    verified = json.loads((ROOT / (stem + "-audit.json")).read_text())
    if panel == "held":
        from drop_data import align, split
        from surface_fit import checked
        from turn_isolate import worker
        from turn_report import DIRECT, collect
        from turn_trial import names

        seq = collect(amount)
        tok = checked()
        docs = [align(tok, d) for d in split(tok)[0]["held"]]
        methods = DIRECT
    else:
        from qa_data import checked_model, cohorts
        from qa_isolate import worker
        from qa_report import RIVALS, collect
        from qa_run import names

        seq = collect(panel, amount)
        tok = checked_model()
        docs = cohorts(tok, True)[panel]
        methods = RIVALS
    assert len(seq) == len(docs) == verified["passages"]
    for d, r in zip(docs, seq, strict=True):
        assert d.uid == r["uid"]
    best = verified["discordance"].get("best", verified["discordance"].get("rival"))
    return stem, seq, docs, best, tok, names, methods, worker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=("test", "transfer", "held"))
    parser.add_argument("amount", type=int)
    args = parser.parse_args()
    start = clock()
    stem, seq, docs, best, tok, names, methods, worker = configuration(args.panel, args.amount)
    cases = find_examples(seq, best, methods)
    rows = {}
    with worker() as client:
        for i in sorted(set(x[0] for x in cases.values())):
            rec = seq[i]
            doc = docs[i]
            _, folder = names(args.panel, i, args.amount)
            prompts = [q["question"] for q in doc.question_rows]
            examples = {}
            for label, (idx, j, success) in cases.items():
                if i != idx:
                    continue
                q = doc.question_rows[j]
                assert q["qid"] == rec["teacher"]["trace"][j]["qid"]
                examples[label] = dict(
                    i=i,
                    j=j,
                    cap=rec["cap"],
                    qid=q["qid"],
                    question=q["question"][:110],
                    expected=q["answers"][0][:65],
                    positions=q["spans"][:4],
                    teacher=rec["teacher"]["trace"][j],
                    other_success=success,
                )
            for k in ("field", best):
                mode = rec["selected"] if k == "selector" else k
                item = rec["outcomes"][mode]
                w = verify(folder / mode, item["sha256"]).read_bytes()
                out = client.ask(w, prompts)
                y = out["ids"]
                diff = np.flatnonzero(doc.ids != y)
                assert len(y) - len(diff) == item["top1"]
                for sample in examples.values():
                    j = sample["j"]
                    trace = item["trace"][j]
                    a, b = trace["range"]
                    assert [int(t) for t in out["positions"][j]] == [a, b]
                    left, right = sample["positions"][0] if sample["positions"] else (a, b)
                    row = dict(
                        arm=mode,
                        sha256=item["sha256"],
                        trace=trace,
                        errors=len(diff),
                        response=decoded(tok, y[a:b])[:65],
                        at_reference=decoded(tok, y[left:right])[:65],
                        true_lexical=decoded(tok, doc.ids[left:right])[:65],
                    )
                    if len(diff):
                        n = int(diff[np.argmin(abs(diff - left))])
                        row.update(
                            near=n,
                            original=decoded(tok, doc.ids[n : n + 1])[:24],
                            replacement=decoded(tok, y[n : n + 1])[:24],
                        )
                    sample[k] = row
            rows.update(examples)
            print(stem, i, list(examples), flush=True)
    save_json(
        ROOT / (stem + "-examples.json"), dict(best=best, cases=rows, elapsed_s=clock() - start)
    )


if __name__ == "__main__":
    main()
