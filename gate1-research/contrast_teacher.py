"""Uncompressed CPU reference on the same seen quartets. Never a deployable arm."""

import hashlib
import json
import resource
from time import perf_counter as clock

import numpy as np
from front_read import SHEET
from polarity_wire import marker
from relation_assets import shared
from scope_bind import answers
from scope_grade import evaluate
from scope_questions import questions
from scope_sources import prepare
from surface_fit import ROOT
from surface_map import project
from surface_public import context, embeddings, nearest, spans

from common import save_json


def main():
    start = clock()
    m, tok, p, d, *_ = shared()
    m.requires_grad_(False)
    docs, meta = prepare(tok)
    bank = marker(tok)
    cases = [row for row in json.loads(SHEET.read_text())["rows"] if row["cap"] == 448]
    rows = []
    for j, row in enumerate(cases, 1):
        i, v = row["i"], row["version"]
        info = meta["dev"][i]
        raw = docs["dev"][i][v]
        h = context(m, embeddings(m)[raw])
        doc = questions(tok, raw, info, v)
        if row["uid"] != doc.uid or hashlib.sha256(h.tobytes()).hexdigest() != row["target"]:
            raise ValueError("Wrong document")
        prompts = [q["question"] for q in doc.question_rows]
        t = clock()
        u, _, _ = project(h, m, p, d)
        ids = nearest(u, d)
        out = dict(
            y=h,
            ids=ids,
            first=ids,
            positions=answers(tok, ids, prompts),
            model=spans(m, tok, ids, prompts),
        )
        cost = clock() - t
        teacher = evaluate(doc, tok, h, out, info, bank)
        same = bool(np.array_equal(ids, raw))
        if not same:
            out = dict(
                y=h,
                ids=raw,
                first=raw,
                positions=answers(tok, raw, prompts),
                model=spans(m, tok, raw, prompts),
            )
        full = teacher if same else evaluate(doc, tok, h, out, info, bank)
        if full["binding_verified"] != 2 or full["correct"] != 320:
            raise ValueError("Question error")
        rows.append(
            dict(
                i=i,
                version=v,
                uid=row["uid"],
                target=row["target"],
                teacher=teacher,
                wording=full,
                exact_projection=same,
                teacher_s=cost,
            )
        )
        print(j, len(cases), round(clock() - start, 1), flush=True)
    stats = {}
    for key in ("teacher", "wording"):
        stats[key] = {
            k: sum(r[key][k] for r in rows)
            for k in (
                "correct",
                "n",
                "support",
                "binding_verified",
                "binding_48",
                "binding_112",
                "binding_224",
                "neural_verified",
            )
        }
    save_json(
        ROOT / "contrast-teacher.json",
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
