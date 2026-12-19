"""Dev comparison of matched conditional updates at two budgets. No held outcomes."""

import resource
from collections import Counter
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

RATES = (2048, 1536)
LOG = ROOT / "qa-compare.json"


def record(f):
    a = f.x0
    yield "local", a
    t = f.message(a)
    yield "once", t
    yield "frozen", t + np.exp(-2) * (a - t)
    st = t
    for _ in range(3):
        st = f.message(st)
    yield "fixed", st
    yield "ode", f.integrate(steps=2, horizon=2.0)
    yield "depth", f.direct(8, 0.25)


def pilot():
    model, reader, p, tok = objects()
    p = combine(p)
    start = clock()
    out = []
    for i, doc in enumerate(cohorts(tok)["dev"]):
        y = target(model, doc.ids)
        x = observe(y, p)
        g = vote(x, p)
        positive = measure(x, g, p) >= 0
        for cap in RATES:
            t = clock()
            wire, cost = encode(g, positive, p, "active", cap=cap)
            f = Candidate(wire, p, model)
            _, _, labels, b = parse(wire, p)
            assert np.array_equal(g, labels)
            signatures = {}
            for j in range(len(y)):
                key = int(g[j]), b[j].tobytes()
                signatures.setdefault(key, Counter())[int(doc.ids[j])] += 1
            ub = sum(max(c.values()) for c in signatures.values())
            info = dict(
                uid=doc.uid,
                group=doc.group,
                n=len(g),
                cap=cap,
                cost=cost,
                local_limit=ub,
                conflicts=sum(len(c) > 1 for c in signatures.values()),
                local_unique=len(signatures),
                shortlist=int((doc.ids[:, None] == f.ids).any(1).sum()),
                results={},
            )
            for name, state in record(f):
                z = f.lift(state)
                ids = reader.labels(inverse(z, p))
                correct = doc.ids == ids
                guess = f.ids[np.arange(len(y)), state.argmax(1)]
                hard = f.hard_lift(state)
                info["results"][name] = dict(
                    top1=int(correct.sum()),
                    raw=int((guess == doc.ids).sum()),
                    sse=float(np.sum((y - z).astype(float) ** 2)),
                    energy=float(np.sum(y.astype(float) ** 2)),
                    hard_sse=float(np.sum((y - hard).astype(float) ** 2)),
                    errors=np.flatnonzero(~correct).tolist(),
                )
            info.update(
                elapsed=clock() - t, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            )
            print(
                i,
                cap,
                len(g),
                ub,
                info["shortlist"],
                *[r["top1"] for r in info["results"].values()],
                round(clock() - start, 1),
                flush=True,
            )
            out.append(info)
            save_json(LOG, out)


if __name__ == "__main__":
    pilot()
