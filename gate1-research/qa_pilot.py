"""First measurement on development questions. The first example stays fixed."""

from time import perf_counter as clock

import numpy as np
from qa_data import ROOT, checked_model, cohorts
from qa_encode import embeddings, encode, frame, qa_model
from qa_fit import expand, read
from qa_flow import Equation, context
from qa_head import Reader
from qa_metrics import metrics
from qa_wire import relabel, write

from common import save_json


def objects():
    tok = checked_model()
    m = qa_model()
    f = frame()
    reader = Reader(m, f, tok)
    p = expand({**f, **read()}, embeddings(m))
    return m, reader, p, tok


def main():
    m, reader, p, tok = objects()
    doc = cohorts(tok, True)["dev"][0]
    h = encode(m, doc.ids)
    a = context(m, reader.vec[doc.ids])
    print("operator check", np.max(np.abs(a - h)), flush=True)
    t = clock()
    blob, c = write(h, p)
    print(c, round(clock() - t, 3), flush=True)
    qs = [q["question"] for q in doc.question_rows]
    out = {}
    for method in ("local", "one", "half", "repeat", "ode", "depth", "unigram"):
        begin = clock()
        field = Equation(relabel(blob, method), p, m)
        end = field.endpoint()
        yh = field.lift(end)
        elapsed = clock() - begin
        guess = p["groups"][field.g, end.argmax(1)]
        labels, coord = reader.answer(yh, qs)
        row, trace = metrics(doc, tok, labels, coord, True)
        rrse = float(np.linalg.norm(h - yh) / np.linalg.norm(h))
        n = int((guess == doc.ids).sum())
        print(
            method,
            round(rrse, 6),
            n,
            row["top1"],
            row["verified"],
            row["exact"],
            round(elapsed, 3),
            flush=True,
        )
        out[method] = dict(
            **row,
            rrse=rrse,
            raw=n,
            trace=trace,
            seconds=elapsed,
            operator_calls=field.rhs_calls + 1,
        )
    save_json(ROOT / "qa-pilot.json", dict(uid=doc.uid, cost=c, outcomes=out))


if __name__ == "__main__":
    main()
