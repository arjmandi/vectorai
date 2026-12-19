"""Readout ceiling, context accuracy, and the original source diagnostic."""

from time import perf_counter as clock

import numpy as np
from pier_story import document
from qa_metrics import metrics
from surface_fit import ROOT, objects
from surface_map import conditional, project
from surface_public import context, correct, directions, embeddings, nearest, spans

from common import save_json


def main():
    m, tok, p, d = objects()
    v = embeddings(m)
    result = {}
    for i, label in enumerate(("before", "after")):
        doc = document(tok, i)
        h = context(m, v[doc.ids])
        t = clock()
        x, a, errors = project(h, m, p, d)
        elapsed = clock() - t
        y = nearest(x, d)
        u = nearest(correct(h, p, m, d), d)
        z = nearest(directions(h, p), d)
        check = conditional(m, v[doc.ids], v[doc.ids, None, :])[:, 0]
        relative = float(np.linalg.norm(check - h) / np.linalg.norm(h))
        assert relative < 1.0e-5
        pred = spans(m, tok, y, [row["question"] for row in doc.question_rows])
        info, trace = metrics(doc, tok, y, pred, True)
        full_coords = spans(m, tok, doc.ids, [row["question"] for row in doc.question_rows])
        teacher = metrics(doc, tok, doc.ids, full_coords, True)[0]
        row = result[label] = dict(
            rows=len(y),
            projected=info,
            teacher=teacher,
            trace=trace,
            base=int((z == doc.ids).sum()),
            corrected=int((u == doc.ids).sum()),
            trial_relative=relative,
            listed=int((a == doc.ids[:, None]).any(1).sum()),
            project_s=elapsed,
            wrong=[],
        )
        print(label, len(y), relative, row["listed"], info, teacher, flush=True)
        for j in np.flatnonzero((y != doc.ids) | (z != doc.ids) | (u != doc.ids)):

            def spelling(t):
                return tok.decode([int(t)], skip_special_tokens=False)

            r = dict(
                j=int(j),
                actual=spelling(doc.ids[j]),
                base=spelling(z[j]),
                corrected=spelling(u[j]),
                projected=spelling(y[j]),
                trials=list(map(spelling, a[j])),
                loss=errors[j].tolist(),
            )
            row["wrong"].append(r)
            print(j, *(r[k] for k in ("actual", "base", "corrected", "projected")), flush=True)
    save_json(ROOT / "surface-check.json", result)


if __name__ == "__main__":
    main()
