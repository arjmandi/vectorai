"""First conditional response check. Includes an inaccessible correct-neighbor reference."""

from time import perf_counter as clock

import numpy as np
from qa_conditional import Candidate, conditional, observed
from qa_data import ROOT, cohorts
from qa_encode import encode
from qa_head import inverse
from qa_pilot import objects
from qa_wire import write

from common import save_json


def main():
    m, reader, p, tok = objects()
    doc = cohorts(tok, True)["dev"][0]
    h = encode(m, doc.ids)
    a = reader.vec[doc.ids]
    blob, c = write(h, p)
    start = clock()
    check = conditional(m.bert, a, a[:, None, :])[:, 0, :]
    diff = float(np.max(np.abs(h - check)))
    print("operator check", diff, flush=True)
    assert diff < 1.0e-4
    stats = {}
    i = np.arange(len(h))
    f = Candidate(blob, p, m)
    print("shortlist", int((doc.ids[:, None] == f.ids).any(1).sum()), flush=True)

    def score(name, x):
        y = f.lift(x)
        pred = reader.labels(inverse(y, p))
        right = doc.ids == f.ids[i, x.argmax(1)]
        stats[name] = dict(
            raw=int(right.sum()),
            top1=int((pred == doc.ids).sum()),
            rrse=float(np.linalg.norm(h - y) / np.linalg.norm(h)),
            elapsed=clock() - start,
        )
        print(name, *stats[name].values(), flush=True)

    score("initial", f.x0)
    perfect = observed(conditional(m.bert, a, f.bank), f.g, p)
    score("ideal", f.decode_response(perfect))
    score("one", f.direct(1))
    score("repeat", f.direct(4, 0.5))
    score("depth", f.direct(16, 0.125))
    score("ode", f.integrate())
    score("fixed", f.direct(4))
    save_json(ROOT / "qa-trial.json", dict(uid=doc.uid, cost=c, operator_error=diff, results=stats))


if __name__ == "__main__":
    main()
