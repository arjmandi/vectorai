"""One additional reference. No held inputs, no saved states and no answer-conditioned fit."""

import hashlib
import json
import resource
from time import perf_counter as clock

from polarity_wire import marker
from relation_assets import shared
from scope_bind import answers
from scope_grade import evaluate
from scope_questions import questions
from scope_sources import prepare
from state_head import revise
from surface_fit import ROOT
from surface_public import context, embeddings, spans

from common import save_json


def main():
    start = clock()
    m, tok, p, d, *_ = shared()
    m.requires_grad_(False)
    docs, meta = prepare(tok)
    bank = marker(tok)
    records = json.loads((ROOT / "contrast-teacher.json").read_text())
    rows = []
    for j, row in enumerate(records["rows"], 1):
        i, v = row["i"], row["version"]
        info = meta["dev"][i]
        raw = docs["dev"][i][v]
        h = context(m, embeddings(m)[raw])
        if hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
            raise ValueError("Wrong target")
        ids, stats = revise(h, m, p, d)
        doc = questions(tok, raw, info, v)
        if row["uid"] != doc.uid:
            raise ValueError("Wrong document")
        prompts = [q["question"] for q in doc.question_rows]
        out = dict(
            y=h,
            ids=ids,
            first=ids,
            positions=answers(tok, ids, prompts),
            model=spans(m, tok, ids, prompts),
        )
        score = evaluate(doc, tok, h, out, info, bank)
        if score["lexical_digest"] == row["wording"]["lexical_digest"] and score != row["wording"]:
            raise ValueError("Inconsistent wording reference")
        rows.append(
            dict(
                i=i,
                version=v,
                uid=row["uid"],
                target=row["target"],
                revised=score,
                projection=stats,
            )
        )
        print(
            j,
            len(records["rows"]),
            i,
            v,
            stats["changed"],
            score["correct"],
            round(clock() - start, 1),
            flush=True,
        )
    stats = dict(
        **{k: sum(r["revised"][k] for r in rows) for k in records["stats"]["teacher"]},
        revised_s=sum(r["projection"]["seconds"] for r in rows),
        changed=sum(r["projection"]["changed"] for r in rows),
        residual_zero=sum(r["projection"]["resulting_sse"] == 0 for r in rows),
    )
    save_json(
        ROOT / "state-teacher.json",
        dict(
            stats=stats,
            rows=rows,
            peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            elapsed=clock() - start,
        ),
    )
    print(stats)


if __name__ == "__main__":
    main()
