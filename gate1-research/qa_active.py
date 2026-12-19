"""Dev allocation experiment. Keep measurements and profile cost fixed across readers."""

from time import perf_counter as clock

import numpy as np
from qa_conditional import Candidate
from qa_data import ROOT, cohorts
from qa_encode import encode as target
from qa_head import inverse
from qa_pilot import objects
from qa_rate import combine, encode, parse
from qa_wire import measure, observe, vote

from common import save_json


def dev():
    model, reader, p, tok = objects()
    p = combine(p)
    start = clock()
    out = []
    for i, doc in enumerate(cohorts(tok)["dev"]):
        y = target(model, doc.ids)
        x = observe(y, p)
        g = vote(x, p)
        positive = measure(x, g, p) >= 0
        results = {}
        for profile in ("uniform", "active", "broad"):
            t = clock()
            wire, cost = encode(g, positive, p, profile)
            elapsed = clock() - t
            _, _, labels, b = parse(wire, p)
            assert np.array_equal(g, labels)
            assert ((b != 0).sum() == cost["signs"]) and ((b == 0) | ((b > 0) == positive)).all()
            t = clock()
            f = Candidate(wire, p, model)
            local = f.x0
            one = f.direct(1)
            part = results[profile] = dict(cost=cost, fit_s=elapsed, time_s=clock() - t)
            for name, state in [("local", local), ("once", one)]:
                z = f.lift(state)
                ids = reader.labels(inverse(z, p))
                part[name] = dict(
                    top1=int((doc.ids == ids).sum()),
                    raw=int((doc.ids == f.ids[np.arange(len(y)), state.argmax(1)]).sum()),
                    sse=float(np.sum((y - z).astype(float) ** 2)),
                    energy=float(np.sum(y.astype(float) ** 2)),
                )
            print(
                i,
                profile,
                len(g),
                cost["regions"],
                cost["signs"],
                cost["min_signs"],
                cost["max_signs"],
                part["local"]["top1"],
                part["once"]["top1"],
                round(elapsed, 3),
                round(clock() - start, 1),
                flush=True,
            )
        out.append(dict(uid=doc.uid, n=len(g), results=results))
        save_json(ROOT / "qa-active.json", out)


if __name__ == "__main__":
    dev()
