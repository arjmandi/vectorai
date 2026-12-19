"""Development ceiling. Original word inputs are restricted to the oracle diagnostics."""

from collections import Counter
from time import perf_counter as clock

import numpy as np
from qa_data import ROOT, checked_model, cohorts, freeze
from qa_encode import encode, frame, qa_model
from qa_head import Reader, inverse
from qa_metrics import metrics

from common import save_json


def sample(mode, reader, x, doc, questions):
    if mode == "literal":
        return doc.ids, reader.coordinates(reader.vec[doc.ids], questions)
    u = inverse(x, reader.bank)
    labels = reader.labels(u)
    if mode == "soft":
        return labels, reader.coordinates(u, questions)
    if mode == "hard":
        return labels, reader.coordinates(reader.vec[labels], questions)
    if mode == "mixed":
        return labels, reader.coordinates((u + reader.vec[labels]) / 2, questions)
    raise ValueError(mode)


def main():
    tok = checked_model()
    split = cohorts(tok, True)
    h = freeze(split)
    reader = Reader(qa_model(), frame(), tok)
    start = clock()
    results = []
    totals = {k: Counter() for k in ("literal", "soft", "hard", "mixed")}
    for trial, doc in enumerate(split["dev"]):
        x = encode(reader.model, doc.ids)
        exact = reader.vec[doc.ids]
        loss = float(np.linalg.norm(inverse(x, reader.bank) - exact) / np.linalg.norm(exact))
        d = dict(uid=doc.uid, source=doc.group, inverse_rrse=loss, results={})
        qs = [q["question"] for q in doc.question_rows]
        for k, r in totals.items():
            t = clock()
            ids, loc = sample(k, reader, x, doc, qs)
            row, trace = metrics(doc, tok, ids, loc, True)
            r.update(row)
            d["results"][k] = dict(**row, trace=trace, read_s=clock() - t)
            if trial == 0:
                q = doc.question_rows[0]
                a, b = loc[0]
                print(
                    k,
                    round(loss, 4),
                    row,
                    q["question"],
                    q["answers"][:1],
                    tok.decode(ids[a:b].tolist()),
                    (int(a), int(b)),
                    q["spans"][:2],
                    flush=True,
                )
        results.append(d)
        print(
            trial, round(clock() - start, 2), [r["verified"] for r in totals.values()], flush=True
        )
    save_json(ROOT / "qa-teacher.json", dict(split=h, totals=totals, documents=results))
    print(totals)


if __name__ == "__main__":
    main()
